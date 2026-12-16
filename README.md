# retrieval-eval-ab-testing

Tells you whether a change to a RAG system's retrieval helps, hurts, or can't be told apart from luck, and turns the
pull request red when it hurts.

```
$ uv run python evaluate.py gate
gate: dense-rerank recall - baseline = -5.3 points [95% CI -7.6, -3.1], entirely below 0
```

That is the CI check on [PR #1](https://github.com/maaninou01/retrieval-eval-ab-testing/pull/1), which computes the
reranker's order but never applies it. Nothing crashes, the tests pass, and the check goes red.

## Why it matters

A retrieval change is usually judged on one average score, and that average moves by chance. On a legal benchmark,
many questions ask about the same document, so they succeed or fail together: counting them as independent makes a
result look up to 2 times more certain than it is. This pipeline measures every change against luck, and says
"can't tell" when it can't.

It runs on the LegalBench-RAG mini set: 776 questions over 72 legal documents, each with the exact answer text. The
verdicts come out clear, including the negative ones: the reranker helps (+5.3 points), adding BM25 hurts (-1.8 on
dense-rerank), and HyDE is inconclusive on 72 documents.

The retrieval itself is basic on purpose: standard, untuned parts (BM25, Titan embeddings, Cohere reranker, HyDE)
that can be switched on and off. They are the object under test. The work is in the measurement.

## Usage

**1. Describe the setups and the pairs to compare** in `setups.toml`. Two compared setups must differ by exactly one
switch; the code refuses any other pair.

```toml
[setups.dense]
chunk_size = 500
dense = true

[setups.dense-rerank]
chunk_size = 500
dense = true
rerank = true

[comparisons]
round2 = [["dense", "dense-rerank"]]
```

**2. Score a setup** (with no name, every setup).

```
$ uv run python evaluate.py run dense-rerank
dense-rerank: 22581 chunks, 776 questions
recall@5000 = 35.7% [95% CI 30.6%, 40.4%], MRR = 0.252
```

**3. Compare.** `uv run python evaluate.py report` prints every setup and every pair (excerpt):

| comparison | recall difference, points [95% CI] | Holm p |
|---|---|---|
| dense-hyde - dense | +2.6 [-1.4, +6.6] | 0.2092 |
| dense-rerank - dense | +5.3 [+3.1, +7.6] | < 0.0008 |
| hybrid-rerank - dense-rerank | -1.8 [-3.1, -0.6] | 0.0102 |

**4. Gate the pull request.** On every pull request, [`gate.yml`](.github/workflows/gate.yml) runs
`evaluate.py gate` against the recommended setup in `baseline.json`, as shown at the top.

All the tables and the pre-registered rules are in [RESULTS.md](RESULTS.md).

## Install

```
uv sync
uv run python data.py      # download, check the SHA-256, rebuild the mini set
uv run pytest -q
```

`report` and `gate` work from the committed results and need no AWS access. `run` calls AWS Bedrock and saves every
model answer in `cache/`, so a second run is free; scoring every setup from scratch costs about $5.

## Design decisions

- **Every setup gets the same amount of text.** Each setup returns one page of results (5,000 characters). The
  score is the share of the expert-marked answer that lands on that page. With a fixed page size, a setup can't score
  higher just by returning bigger pieces of text.
- **Error bars that account for shared documents.** To measure how much of a result is luck, the tool redraws whole
  documents at random, 10,000 times (a bootstrap), and watches how much the score moves. Redrawing single questions
  instead would make the results look up to 2 times more certain than they are.
- **The questions were fixed before the answers.** Which setups to compare, and how to judge them, was written down
  before each run, so the comparisons weren't picked after seeing the scores. The rules are in
  [RESULTS.md](RESULTS.md#pre-registration).
- **One change at a time.** Each setup is a list of on/off switches, and two compared setups differ by exactly one,
  so any difference in score comes from that switch.
- **More comparisons, stricter bar.** The more comparisons you make, the more likely one looks good by chance. A
  standard correction (Holm) raises the bar to account for that.
- **"Can't tell" is an allowed answer.** When the error bar includes zero, the report says the result is
  inconclusive instead of naming a winner.
- **The CI check only blocks what it can prove.** GitHub turns the check red only when the change is clearly worse,
  even allowing for luck. With 72 documents it can see drops of a few points, not of 1 point.
- **GitHub never needs AWS access.** The models run on AWS, so scores are computed locally and committed with the
  code. Each results file records which version of the code produced it; if the code has changed since, the check
  goes red until the scores are recomputed.
- **Re-runs give the same numbers.** The dataset is checked against a fixed hash, the 776 questions are frozen in a
  file, and every model answer is saved, so a re-run on the same machine makes no model calls.

## Limits of the evaluation, and next steps

- **Too few documents to see small changes.** With 72 documents, luck alone can move the score by a few points, so
  only bigger gains or losses show up clearly. Seeing a 1-point change would take hundreds to thousands of
  documents. Next: run on the full benchmark (714 documents).
- **GitHub checks the scores but doesn't produce them.** The scores are computed on my machine, because the models
  run on AWS. Each results file records which version of the code it came from, so a forgotten re-run is caught,
  but a hand-edited score would not be. Next: let GitHub run the evaluation itself, with AWS access limited to the
  model calls.
- **The CI check protects only the recommended setup (1 of 8).** A change that makes another setup worse still
  passes. Next: check every setup on each pull request.
- **It checks the search, not the answer.** It measures whether the right passage was found, not whether the
  answer written from it is correct. Next: grade the final answers on a small sample checked by hand.
- **One kind of text.** All the documents are English legal texts, so the verdicts may not hold elsewhere. Next:
  repeat on a second field, such as medical or technical documents.
