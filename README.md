# DXB Guide: Dubai Tourism RAG

An Ollama-first retrieval-augmented generation system that turns an officially sourced
Dubai travel corpus into grounded, cited answers. Retrieval is measurable and inspectable,
providers are swappable, and the complete default path runs locally.

## What makes it useful

- Semantic retrieval with real `nomic-embed-text` vectors is the default, chosen by
  benchmark. SQLite FTS5 keyword search, hybrid fusion and LLM reranking stay available as
  configurable modes.
- NumPy-vectorized similarity search caches normalized vectors instead of parsing every
  embedding on every request.
- Answers carry numbered citations linked to official tourism sources; invalid citation
  IDs are removed and sentence-level coverage is reported.
- Conversation follow-ups are contextualized without an extra model call by default;
  optional LLM query rewriting remains configurable.
- Prompt-injection boundaries treat retrieved text as data, not instructions.
- Ollama, OpenAI, and OpenAI-compatible endpoints share the same provider interfaces.
- Index metadata prevents querying vectors with the wrong embedding model.
- Request IDs and retrieval/generation timings expose runtime behavior.
- A versioned 110-question benchmark compares lexical, semantic, hybrid and reranked
  retrieval (Recall@1/3/5, MRR, nDCG@5, latency) and measures abstention on 18
  unanswerable questions.
- The index is local SQLite, so no vector database account is required.

## Measured retrieval quality

Benchmark v2, measured on 2026-12-06 with `nomic-embed-text` embeddings and `qwen3.5:4b`
through local Ollama, on the included 35-chunk, 16-topic corpus. Raw results, including
every question's rank under every mode and every generated answer, are in
[`data/evaluation/baseline_v2.json`](data/evaluation/baseline_v2.json).

| Retrieval mode | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Mean latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical only (SQLite FTS5, BM25) | 0.627 | 0.845 | 0.909 | 0.750 | 0.761 | 1.4 ms | 1.7 ms |
| **Semantic only (`nomic-embed-text`, default)** | 0.845 | **0.991** | **0.991** | 0.913 | 0.913 | 27.9 ms | 40.2 ms |
| Plain RRF (ablation: fusion without source bonuses) | 0.791 | 0.936 | 0.982 | 0.874 | 0.884 | 25.5 ms | 31.9 ms |
| Hybrid, source-aware fusion (default before v2) | 0.709 | 0.927 | 0.964 | 0.822 | 0.836 | 27.7 ms | 35.4 ms |
| Hybrid + `qwen3.5:4b` rerank (opt-in) | **0.927** | 0.982 | **0.991** | **0.956** | **0.946** | 7,543 ms | 9,197 ms |

All 110 answerable questions are scored in every row, rerank included. Recall@k counts a
question as answered when any file that contains the answer is among the top k distinct
source files. All five modes retrieve both required files for all six cross-document
questions within the top 5, except lexical-only (4 of 6).

**What this shows.** The hybrid mode, which was the default before this benchmark, is
*worse* than semantic search alone (Recall@1 0.709 vs 0.845). Most of the loss comes from the source-aware score bonuses. The
lexical bonus (`0.01 × BM25 / best BM25`) is almost five times the entire reciprocal-rank gap
between rank 1 and rank 10. Because it is normalised to the best lexical hit, it rewards
chunks that only matched filler words such as "Dubai", "get" or "where". For example, "Can I
get a beer in Dubai, and where?" ranks the nightlife guide first semantically and tenth in
hybrid. Without the bonuses, plain RRF recovers about 60% of the gap (0.791). It still trails
semantic search because the FTS5 query ORs every word, which is noisy on paraphrased
questions. The bonuses arrived in the same commit as the v1 set, whose questions reuse corpus
wording. There lexical-only and hybrid both score 1.000, and semantic-only
scores 0.938. LLM reranking gives the best ranking (Recall@1 0.927) but adds about 7.5 s per
query on this machine (Intel Xeon W-2150B Mac, Ollama on its AMD GPU, shared with another
loaded model). The fusion has deliberately not been retuned on this test set. Doing so would
overfit the benchmark that judges it. A fair fix needs a separate development set.

**Decision.** The default is now semantic retrieval. Choosing between existing modes is a
far smaller fit to this test set than tuning fusion weights on it, and semantic search was
also the clear winner on the hardest slice (paraphrased questions). Hybrid and plain RRF stay
available through `RAG_RETRIEVAL_MODE`. The rerank row above was measured on hybrid
candidates; reranking semantic candidates has not been benchmarked yet.

Recall@1 by question type:

| Question type (count) | Lexical | Semantic (default) | Plain RRF | Hybrid | Hybrid + rerank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paraphrase, avoids corpus wording (75) | 0.587 | 0.840 | 0.747 | 0.653 | 0.933 |
| Direct lookup (12) | 0.917 | 0.917 | 0.917 | 1.000 | 1.000 |
| Answer in a less obvious file (11) | 0.364 | 0.727 | 0.727 | 0.455 | 0.727 |
| Multi-detail, one file (6) | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 |
| Cross-document, two files needed (6) | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 |

### Test set

`data/evaluation/retrieval_v2.jsonl` holds 110 answerable questions written from the
corpus. There are 75 paraphrases that avoid the corpus vocabulary ("Do the train stations
have elevators?" for a passage about Metro lifts), 12 direct lookups, and 11 questions whose
answer sits in a less obvious file (nol cards on the Palm Monorail are covered in the Palm
guide, not the transport guide). There are also 6 multi-detail questions and 6 cross-document
questions that need two files. Each question lists every file that contains its answer;
24 questions have more than one acceptable file. `data/evaluation/unanswerable_v2.jsonl`
holds 18 questions the corpus cannot answer. Six are near misses on covered topics (ticket
prices, the height of Burj Khalifa), eight are Dubai topics outside the corpus (golf,
indoor skiing, hospitals), and four are not about Dubai. Both sets were written and frozen
before any v2 results were run. The original 16-question set
(`data/evaluation/retrieval.jsonl`) is kept as a v1 smoke test. Every mode scores between
0.938 and 1.000 Recall@1 on it, so it cannot tell the modes apart.

### Abstention on unanswerable questions

These numbers were measured with the hybrid retriever, the default at the time.

- **Grounded answer path (`qwen3.5:4b`).** The model said the context did not cover the
  question for 18 of 18 unanswerable questions. It also declined or hedged on 3 of 55
  answerable questions (5.5%). On reading those three: one was a real answer that the keyword
  classifier mislabelled, and two were hedged because retrieval had missed the best file.
  At least one correct refusal still invented a supporting claim: it said the corpus mentions the
  Museum of the Future, and it does not. Abstention is detected with a keyword heuristic.
  All 73 raw answers are stored in the baseline for audit.
- **Retrieval-score threshold.** The best semantic similarity separates answerable from
  unanswerable questions poorly: median 0.629 versus 0.612. A threshold of 0.525 was
  calibrated on half of the answerable questions only (5th percentile) and never on the
  unanswerable set. It refuses just 2 of 18 unanswerable questions (11%) and 5.5% of the
  held-out answerable ones. Combined with the LLM, it catches no extra unanswerable questions
  and doubles false refusals to 10.9%. The threshold is therefore available as
  `RAG_ABSTAIN_THRESHOLD` but **off by default**. Abstention in this system comes from the
  grounded prompt, not from retrieval scores.

### Limitations

- The corpus is small and covers one domain: 16 short summaries and 35 chunks. A
  random ranking would put a given file in the top 5 about a third of the time, so Recall@1
  and MRR are the informative columns.
- The questions and relevance labels were written for this project from the corpus, with
  AI assistance. They were not collected from real users or checked by an independent second
  annotator. With 110 questions, one question moves
  Recall@1 by about 0.009.
- The answers and rerank scores come from a local 4B model at temperature 0 to 0.2 and
  were measured in one run. Latencies come from one shared desktop GPU and are useful for
  comparing modes, not as production numbers.
- The 18-question unanswerable set and a keyword classifier support only a coarse
  abstention estimate.

Reproduce (requires Ollama with both models; about 22 minutes on the machine above, mostly
rerank and answer generation):

```bash
dubai-rag ingest
dubai-rag-eval --suite --rerank --abstention --answer-sample 55 \
  --output data/evaluation/baseline_v2.json
dubai-rag-eval --mode semantic                          # one mode on the v1 smoke set
dubai-rag-eval --mode hybrid --dataset data/evaluation/retrieval_v2.jsonl
```

`RAG_RETRIEVAL_MODE` (`semantic`, `hybrid`, `lexical` or `rrf`) selects the mode for the API
and CLI. The default is `semantic`.

## Architecture

```text
Markdown corpus
    -> paragraph-aware chunking
    -> FTS5 index + Nomic embeddings + provenance metadata

Question
    -> zero-call conversation-aware query
    -> semantic search (default; lexical, hybrid or plain RRF fusion selectable)
    -> source diversity
    -> optional Qwen reranking (off by default)
    -> grounded Qwen answer
    -> citation validation + source cards + timings
```

## Run locally with Qwen

Prerequisites: Python 3.11+ and Ollama.

```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
python -m dubai_rag.cli ingest
uvicorn dubai_rag.api:app --reload
```

Open `http://127.0.0.1:8000`. You can also query from the terminal:

```bash
python -m dubai_rag.cli ask "Plan a culture-focused day in Old Dubai"
```

The default is real local semantic retrieval with `nomic-embed-text`. A feature-hash
fallback remains available for offline tests or constrained environments:

```bash
RAG_EMBEDDING_PROVIDER=hash
RAG_EMBEDDING_MODEL=hash-384
python -m dubai_rag.cli ingest
```

Rebuild the index whenever the corpus or embedding model changes.

`qwen3.5:4b` is the default answer model for responsive local use; `qwen3.5:9b` remains a
drop-in quality option through `RAG_LLM_MODEL`. LLM reranking is disabled by default because
it roughly doubles model work on local hardware. Set `RAG_ENABLE_RERANK=true` when the
quality/latency tradeoff is appropriate.

## Use a paid or hosted API

Any endpoint implementing OpenAI's chat and embedding routes can be configured:

```bash
RAG_LLM_PROVIDER=openai
RAG_LLM_MODEL=gpt-4.1-mini
RAG_LLM_BASE_URL=https://api.openai.com
RAG_LLM_API_KEY=...
RAG_EMBEDDING_PROVIDER=openai
RAG_EMBEDDING_MODEL=text-embedding-3-small
RAG_EMBEDDING_BASE_URL=https://api.openai.com
RAG_EMBEDDING_API_KEY=...
```

Then run ingestion again so stored and query vectors use the same model.

## API

`POST /api/chat`

```json
{
  "question": "What is the easiest way to see the Creek and souks?",
  "history": []
}
```

The response includes `answer`, `sources`, the retrieval `query`, citation diagnostics and
per-stage timings.
`GET /api/health` reports index and provider status without invoking the LLM.

## Tests

```bash
ruff check .
pytest
```

The 38-test suite covers chunking, retrieval and retrieval modes, source metadata, citation
validation, evaluation metrics, dataset integrity, threshold abstention and prompt
boundaries. CI uses the deterministic hash fallback and does
not require Ollama.

## Source provenance

The repository contains 16 curated topic summaries linked to official Dubai tourism
pages. Each new summary records `source_type` and retrieval date. To attempt timestamped,
gitignored audit snapshots and produce a per-source sync report:

```bash
dubai-rag sync-sources
```

Some official sites reject automated clients; those responses are recorded as failures
instead of aborting the sync. Successful snapshots are intentionally not ingested without
review because tourism pages contain navigation, campaign and volatile booking text that
should not silently enter a trusted corpus.

## Data policy

The bundled corpus emphasizes stable planning knowledge and deliberately avoids hard-coded
prices and opening hours. It is still a compact demonstration corpus, not a complete Dubai
travel authority. Travelers should verify changing schedules, entry rules and venue
policies at the linked source.
