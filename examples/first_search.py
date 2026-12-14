import json
from pyserini.search.lucene import LuceneSearcher

searcher = LuceneSearcher('indexes/lucene-inverted.msmarco-v1-passage.20221004.252b5e')
print("Total passages:", searcher.num_docs)

query = "what is a lobster roll"
hits = searcher.search(query, k=5)

for i, hit in enumerate(hits, 1):
    text = json.loads(searcher.doc(hit.docid).raw())['contents']
    print(f"\n#{i}  docid={hit.docid}  score={hit.score:.3f}")
    print("   ", text[:200])
