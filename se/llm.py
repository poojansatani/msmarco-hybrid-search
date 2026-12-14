"""Stage 6: LLM query expansion (query2doc style), batched and cached.

Short queries ("lobster roll", "car cost") miss passages that use other words.
We ask an LLM to *write a passage that would answer the query*. Even if its
facts are a bit off, it uses the vocabulary a real answer would use
("automobile", "price", "MSRP"), and we search with query + that passage.

How the expanded text is used:
  BM25  : query repeated 5 times + passage   (repeating keeps the original
          words important, since the passage is much longer than the query)
  SPLADE/BGE : query + passage

Speed tricks:
  * 4-bit weights (bitsandbytes NF4) so Qwen3-4B fits in a 4 GB GPU.
  * Batched generation: 8 queries go through the model together, left-padded.
  * Cache: every (model, adapter, prompt, query) answer is stored in
    cache/expansions.json, so a query is never generated twice.

Usage:
    python -m se.llm                     # base Qwen3-4B
    python -m se.llm --adapter lora/qwen3-4b-q2d   # after se.lora training
"""
import argparse
import hashlib
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from se.common import CACHE, load_queries

MODEL = 'Qwen/Qwen3-4B'
PROMPT_VERSION = 'q2d-v1'
CACHE_FILE = os.path.join(CACHE, 'expansions.json')


def build_prompt(query):
    return ('Write a short passage, like one from a web page, that answers the '
            f'search query below. Do not repeat the query.\n\nQuery: {query}\nPassage:')


def load_model(adapter=None):
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 dtype=torch.float16, device_map='cuda')
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


def chat_text(tok, query):
    msgs = [{'role': 'user', 'content': build_prompt(query)}]
    # enable_thinking=False: Qwen3 otherwise writes a long <think> block first.
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


class Expander:
    def __init__(self, adapter=None, batch_size=8, max_new_tokens=128, rep_penalty=None):
        self.adapter = adapter
        self.rep_penalty = rep_penalty
        self.tag = f'{MODEL}|{adapter or "base"}|{PROMPT_VERSION}|{max_new_tokens}'
        if rep_penalty:
            # Fine-tuned on short passages, greedy decoding can loop on one
            # sentence. A repetition penalty lowers the score of tokens that
            # were already generated.
            self.tag += f'|rp{rep_penalty}'
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}
        self.tok = self.model = None
        self.gen_seconds = 0.0
        self.generated = 0

    def key(self, query):
        return hashlib.sha1(f'{self.tag}|{query}'.encode()).hexdigest()

    @torch.inference_mode()
    def _generate(self, queries):
        if self.model is None:
            self.tok, self.model = load_model(self.adapter)
        enc = self.tok([chat_text(self.tok, q) for q in queries], return_tensors='pt',
                       padding=True).to('cuda')
        extra = {'repetition_penalty': self.rep_penalty} if self.rep_penalty else {}
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id, **extra)
        new = out[:, enc['input_ids'].shape[1]:]
        return [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]

    def expand(self, queries):
        """{qid: query} -> {qid: generated passage}. Only uncached queries hit the GPU."""
        todo = [(qid, q) for qid, q in queries.items() if self.key(q) not in self.cache]
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            t0 = time.perf_counter()
            texts = self._generate([q for _, q in batch])
            self.gen_seconds += time.perf_counter() - t0
            self.generated += len(batch)
            for (_, q), t in zip(batch, texts):
                self.cache[self.key(q)] = t
            self.save()
            print(f'  generated {min(i + self.batch_size, len(todo))}/{len(todo)}', flush=True)
        return {qid: self.cache[self.key(q)] for qid, q in queries.items()}

    def save(self):
        tmp = CACHE_FILE + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.cache, f)
        os.replace(tmp, CACHE_FILE)


def expanded_queries(queries, passages, system):
    if system == 'bm25':
        return {qid: ' '.join([q] * 5) + ' ' + passages[qid] for qid, q in queries.items()}
    return {qid: q + ' ' + passages[qid] for qid, q in queries.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--rep-penalty', type=float, default=None)
    args = ap.parse_args()
    ex = Expander(args.adapter, batch_size=args.batch_size, rep_penalty=args.rep_penalty)
    for name in ('dl19', 'dl20'):
        qs = load_queries(name)
        out = ex.expand(qs)
        q0 = next(iter(qs))
        print(f'{name}: {qs[q0]!r} ->\n   {out[q0][:300]!r}')
    if ex.generated:
        print(f'generation: {1000 * ex.gen_seconds / ex.generated:.0f} ms/query '
              f'(batch {args.batch_size}), {ex.generated} new, rest from cache')
    else:
        print('all expansions came from the cache')


if __name__ == '__main__':
    main()
