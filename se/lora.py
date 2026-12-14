"""Stage 7: fine-tune Qwen3-4B for query expansion with QLoRA.

The base model writes fluent but generic passages. We want it to write the
kind of passage that MS MARCO marks as relevant. So we show it examples:
    input : the expansion prompt for a real MS MARCO query
    target: a passage that human judges marked relevant for that query

LoRA: instead of changing the 4 billion weights, we freeze them and add small
"adapter" matrices next to the attention and MLP layers. A weight update
W + dW is written as W + B @ A, where A is (r x 2560) and B is (2560 x r)
with r = 16, so we train ~0.8% of the parameters.

QLoRA: the frozen base weights are stored in 4 bits (NF4) and only the
adapters are in 16 bits. With gradient checkpointing (recompute activations
in the backward pass instead of storing them) this fits in a 4 GB GPU.

Training data: MS MARCO dev queries (not the DL19/DL20 test queries, which we
must never train on) with their relevant passages.

Usage:
    python -m se.lora --examples 1500
"""
import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from pyserini.search.lucene import LuceneSearcher
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from se.common import BM25_INDEX, ROOT, load_qrels, load_queries
from se.llm import MODEL, chat_text

OUT = os.path.join(ROOT, 'lora', 'qwen3-4b-q2d')


def training_pairs(n, seed=0):
    topics = load_queries('msmarco-dev', judged_only=False)
    qrels = load_qrels('msmarco-dev')
    test_qids = set(load_queries('dl19')) | set(load_queries('dl20'))
    store = LuceneSearcher(BM25_INDEX)
    qids = sorted(q for q in topics if q not in test_qids and q in qrels)
    random.Random(seed).shuffle(qids)
    pairs = []
    for q in qids[:n]:
        docid = next(d for d, g in qrels[q].items() if int(g) > 0)
        text = json.loads(store.doc(str(docid)).raw())['contents']
        pairs.append((topics[q], text))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', type=int, default=1500)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--max-len', type=int, default=320)
    args = ap.parse_args()

    pairs = training_pairs(args.examples)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 dtype=torch.float16, device_map='cuda')
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj']))
    model.print_trainable_parameters()

    def encode(query, passage):
        prompt = tok(chat_text(tok, query), add_special_tokens=False)['input_ids']
        answer = tok(passage + tok.eos_token, add_special_tokens=False)['input_ids']
        ids = (prompt + answer)[:args.max_len]
        # -100 = "do not learn from this token": the loss only covers the answer.
        labels = ([-100] * len(prompt) + answer)[:args.max_len]
        return torch.tensor([ids]), torch.tensor([labels])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(pairs) / args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))

    model.train()
    t0, running = time.time(), []
    for i, (q, p) in enumerate(pairs, 1):
        ids, labels = encode(q, p)
        loss = model(input_ids=ids.cuda(), labels=labels.cuda()).loss
        (loss / args.accum).backward()
        running.append(loss.item())
        if i % args.accum == 0 or i == len(pairs):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if i % 100 == 0 or i == len(pairs):
            print(f'  {i}/{len(pairs)}  loss {sum(running[-100:]) / len(running[-100:]):.3f}  '
                  f'{time.time() - t0:.0f}s  peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB',
                  flush=True)

    os.makedirs(OUT, exist_ok=True)
    model.save_pretrained(OUT)
    with open(os.path.join(OUT, 'train_log.json'), 'w') as f:
        json.dump({'examples': len(pairs), 'losses': running, 'args': vars(args),
                   'seconds': time.time() - t0}, f)
    print('saved adapter to', OUT)


if __name__ == '__main__':
    main()
