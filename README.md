# Can a retriever find the right story from its headline?

In a RAG system the retriever sets the ceiling. Whatever it fails to return, the generator cannot use, however good the model is. This project measures that ceiling on **8,302 Reuters news stories**, using each headline as a query and the story it belongs to as the one correct answer, and compares five retrievers on **what they find, how fast they answer and how much index they need**.

No answers are generated here. The question is the one that comes first: is the right document even in the context?

## Findings

**1. The lexical baseline wins, and the hybrids do not help.** BM25 finds the right story in the top 5 for **72%** of headlines. The dense baseline (LSA over TF-IDF, 300 dimensions) manages 47% with an index seven times larger. Fusing BM25 with either of the weaker retrievers makes things *worse* than BM25 alone (70% and 68%), because reciprocal rank fusion gives a weak list the same vote as a strong one.

**2. A fifth of the corpus is unreachable, and no retriever tuning fixes it.** Sorting the queries by how much of the story is numbers splits them cleanly: for prose stories recall@5 is **0.93**, for stories that are more than 30% numbers it is **0.07**. These are earnings tables: the headline names the company, the body is a column of figures that never repeats the name. They are 406 of the 2,000 queries. Of the 482 headlines never found at all, the median story is 38% numbers, against 5% for the rest. Excluding them, recall@5 is **0.89**. The fix belongs at indexing time, by attaching the company and the ticker as metadata, not in the ranker.

**3. You can tell in advance when retrieval has probably failed.** Measuring how many headline words appear anywhere in the story predicts the outcome almost perfectly: below 20% overlap recall@5 is **0.003**, above 70% it is **0.97**. A cheap check on the query and the returned text is enough to route a request to a human, or to say nothing rather than answer from the wrong document.

**4. What each extra document costs.** Going from 5 to 10 documents in the context raises recall from 0.72 to 0.76 and doubles what you pay for, from 813 to 1,669 words.

![recall](figures/recall.png)

![cost](figures/quality_vs_cost.png)

![failures](figures/failures.png)

## Results

2,000 headlines against 8,302 stories. Latency is the median over 300 queries answered one at a time; the index size is the pickled size of the fitted object.

| Retriever | recall@1 | recall@5 | recall@10 | MRR@10 | Median latency | Index |
| --- | --- | --- | --- | --- | --- | --- |
| **BM25** | **0.55** | **0.72** | **0.76** | **0.63** | 31 ms | 8 MB |
| Hybrid (BM25 + TF-IDF) | 0.50 | 0.70 | 0.75 | 0.59 | 38 ms | 14 MB |
| Hybrid (BM25 + LSA) | 0.40 | 0.68 | 0.75 | 0.52 | 40 ms | 65 MB |
| TF-IDF cosine | 0.44 | 0.67 | 0.72 | 0.54 | 7 ms | 6 MB |
| LSA (SVD 300) | 0.25 | 0.47 | 0.56 | 0.34 | 9 ms | 57 MB |

Context cost, using BM25:

| Documents in the context | recall | Mean words sent to the model |
| --- | --- | --- |
| 1 | 0.55 | 150 |
| 3 | 0.68 | 476 |
| 5 | 0.72 | 813 |
| 10 | 0.76 | 1,669 |

## Method

- **Task.** Each headline is a query and the body it came from is the only relevant document. No human labelling is needed and no answer key is invented.
- **Retrievers.** BM25 (`rank_bm25`), TF-IDF cosine, LSA (TruncatedSVD, 300 dimensions, cosine) and reciprocal rank fusion of BM25 with each of the other two, all in scikit-learn and NumPy.
- **Metrics.** recall@k for k in 1, 3, 5, 10 and MRR@10; median and 95th-percentile latency; index build time and pickled index size.
- **Failure analysis.** Each query is described by the share of its words that appear in the story, the share of the story that is numbers, and the headline length.
- The random seed is fixed. One run takes a few minutes on two cores.

## Run it

```bash
pip install -r requirements.txt
python build_corpus.py     # downloads Reuters-21578 through NLTK
python analysis.py
```

Results are written to `output/` and the charts to `figures/`.

## Limits

- **LSA is a stand-in for a real embedding model.** This ran in an environment without access to model weights, so the dense retriever is classical. A sentence transformer would very likely beat it, and might beat BM25 on paraphrased queries. Until that is measured, the right reading of finding 1 is narrow: *this* dense baseline loses to BM25 on *this* task.
- **Headlines are not user queries.** A headline shares vocabulary and style with its story in a way a real question does not, so the absolute numbers are optimistic for lexical matching and pessimistic for semantic matching.
- **No generation, no reranking, no chunking study.** Only the first stage is measured. Splitting long stories into passages and adding a cross-encoder reranker are the obvious next steps.
- **The corpus is newswire from 1987**, short documents in dated language. Professional documents are longer and more structured.
- **Latency is in-process and single-threaded**, with no network and no vector database, so the numbers compare the methods against each other, not against a production system.

Author: Miguel Requena Micó
