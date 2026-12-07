# Review-Grounded Product Q&A

[![CI](https://github.com/sanjayk305/review-grounded-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjayk305/review-grounded-qa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Can a small, locally run language model answer "is this good for a small kitchen?" using only what real buyers wrote, and say so when the reviews don't cover it?**

This system answers shopper questions about one specific product from its customer reviews alone. Every answer cites the review IDs it relied on, quotes them verbatim, and **abstains** when the reviews hold no evidence. A purpose-built evaluation harness checks that it isn't fooling itself.

Built on [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (Home & Kitchen, ~10.7 GB raw JSONL) as part of my MSc in Data Science & AI at Queen's University Belfast.

**Stack:** Python · BM25 + dense retrieval (MiniLM / FAISS) · Reciprocal Rank Fusion · Qwen2.5-0.5B-Instruct (local) · LoRA fine-tuning (PEFT) · Streamlit · pytest · GitHub Actions

<p align="center">
  <img src="docs/demo_answer.png" width="49%" alt="A cited answer, with the supporting reviews highlighted">
  <img src="docs/demo_abstain.png" width="49%" alt="The system abstaining when reviews do not cover the question">
</p>
<p align="center"><sub>Left: a split verdict on durability, with the 5 cited reviews and highlighted evidence. Right: abstaining on a question the reviews never address.</sub></p>

---

## How it works

```mermaid
flowchart LR
    A[Raw reviews<br/>10.7 GB JSONL] -->|stream + filter| B[Product-scoped subset<br/>review id, ASIN, rating, text]
    B --> C[BM25 index]
    B --> D[Dense embeddings]
    Q[Question + product] --> C & D
    C & D --> E[Reciprocal Rank Fusion<br/>top-k reviews for that product]
    E --> F[Evidence extraction<br/>attribute, span, polarity, review id]
    F --> G{Generator}
    G -->|evidence found| H[Answer + citations + quotes]
    G -->|no evidence| I[Abstain]
    H & I --> J[Evaluation harness<br/>vs hand-labelled gold set]
```

1. **Ingestion:** `scripts/build_subset.py` streams the full dump line by line and keeps review identity (review ID, product ASIN, rating, title), so every answer can be traced back to a source.
2. **Retrieval:** hybrid BM25 + dense search scoped to one product, fused with RRF (scale-free, so neither score silently dominates).
3. **Evidence:** spans that mention the asked-about attribute are extracted with their polarity and source review ID.
4. **Generation:** a ladder of strategies, from a raw LLM up to evidence-conditioned and LoRA-tuned models, all behind one interface and scored identically.
5. **Evaluation:** metrics designed so that a bad system *fails*: overclaim rate, answerable recall, citation precision/recall, quote fidelity.

---

## Results

Scored against a hand-labelled gold set: 10 shopper questions about one product (400 reviews), 6 answerable from the reviews and 4 where the reviews hold no evidence. Labels were made by reading the reviews, never by running the system.

| Strategy | Overclaim rate ↓ | Answerable recall ↑ | Citation precision ↑ | Quote fidelity ↑ |
|---|---|---|---|---|
| `raw`: LLM, no retrieval | 1.00 | 1.00 | n/a | n/a |
| `rag`: LLM + retrieved reviews | 1.00 | 1.00 | n/a | 0.00 |
| `constrained`: strict grounding prompt | 0.00 | 0.00 | n/a | n/a |
| **`evidence`: span extraction with cited IDs** | **0.50** | **0.83** | **1.00** | **1.00** |
| `evidence_flag` + LoRA (run 4b) | 0.50 | 0.67 | 1.00 | 1.00 |

**What this shows:**
- A plain RAG prompt answered every unanswerable question confidently. Retrieval alone does not stop hallucination.
- A strict prompt swung the other way and refused everything. That's why overclaim and recall are always reported together, since neither can be gamed alone.
- Evidence-controlled generation gave the best balance, with every citation traceable to a real review.
- The LoRA-tuned model learned to reproduce the extractor's decisions (flag adherence 1.0) but didn't beat it. The `flag_copy` control exists to make that comparison honest.

The gold set is small (one product, 10 questions), so treat these numbers as directional rather than definitive. Growing it across more products is the next step. Per-question scores are in [`artifacts/`](artifacts/).

---

## Quick start

```bash
git clone https://github.com/sanjayk305/review-grounded-qa.git
cd review-grounded-qa
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[retrieval,app,dev]"                  # add ,llm for the language-model rungs

pytest                                                 # 40 tests, no data or GPU needed
```

**Get the data** (see [`data/README.md`](data/README.md)), then:

```bash
# 1. Build the product-scoped subset from the raw dump (one-off)
python scripts/build_subset.py --full data/Home_and_Kitchen.jsonl \
                               --out data/home_kitchen_products.jsonl

# 2. Run the evaluation ladder (rule-based rungs only: no GPU, no model download)
python scripts/run_eval.py --gold artifacts/eval_questions.csv --no-llm

# 3. Launch the demo
streamlit run app/streamlit_app.py
```

Everything is configured through environment variables (`REVIEWQA_*`, see [`review_qa/config.py`](review_qa/config.py)), so the same code runs on a laptop, in Colab or in CI without edits. Optional dependencies degrade gracefully: if `rank-bm25`, `sentence-transformers` or `faiss` are missing, equivalent local implementations are used.

---

## Repository layout

```
review_qa/                 the library
  config.py                environment-driven paths and hyperparameters
  data.py                  Review/Product records, JSONL loading, product grouping
  retrieval.py             BM25 + dense embeddings + RRF, scoped to one product
  evidence.py              attribute detection; evidence spans with source ids and polarity
  generation.py            the generation ladder (raw → RAG → constrained → evidence → LoRA)
  pipeline.py              ReviewQA, the single entry point
  evaluation.py            metrics and scoring
scripts/
  build_subset.py          10.7 GB dump → product-scoped subset (streaming)
  make_eval_set.py         emits the labelling sheet and reading context
  label.py                 interactive labelling tool for the gold set
  run_eval.py              runs the ladder and prints the comparison table
  make_finetune_data.py    weak-supervision data for LoRA
  finetune.py              LoRA fine-tune of Qwen2.5-0.5B
  make_dev_sample.py       small dev fixture for testing without the full dump
  show_numbers.py          prints the headline numbers from saved runs
app/streamlit_app.py       demo front end
tests/test_pipeline.py     unit + "adversarial" tests for the harness
notebooks/                 Colab notebooks used for the GPU runs
artifacts/                 gold set and per-run results (weights are not committed)
```

---

## Design decisions

An earlier prototype had four structural problems. This version is built around fixing them:


| Problem | Consequence | Fix |
|---|---|---|
| `load_docs()` kept only `obj["text"]`, discarding `parent_asin` | No products existed, so "is *this* good for small kitchens?" could not be asked about anything | `data.Review` keeps identity; `scripts/build_subset.py` rebuilds a product-scoped subset from the full dump |
| Retrieval returned bare strings | Citations were impossible — the project's core requirement | Retrieval returns `RetrievedReview` records; every `Answer` carries `cited_review_ids` |
| Ground truth, system and metric were all one regex table | "0% hallucination" was fixed before any experiment ran | Human-labelled gold set the system never sees; metrics that a bad system fails |

A fourth, smaller fix: fusion added raw BM25 (unbounded, ~5–30) to
`1/(l2_distance + 1e-6)` (up to ~1e6 for a near-duplicate). Those scales are
incomparable, so one term silently decided the ranking. Replaced with
Reciprocal Rank Fusion, which combines ranks and is scale-free.

---

## The generation ladder

The core question is whether evidence control reduces hallucination. That is only
answerable if the alternatives are measured too, so all five rungs share one
interface and are scored identically.

| Rung | Strategy | What it does |
|---|---|---|
| 1 | `raw` | LLM, no retrieval — the hallucination ceiling |
| 2 | `rag` | LLM + retrieved reviews, permissive prompt |
| 3 | `constrained` | LLM + reviews + strict grounding prompt + abstention token |
| 4 | `evidence` | Rule-based generation from extracted spans |
| 5 | `finetuned` | Rung 3 against a LoRA-tuned model |
| 6 | `evidence_flag` | Rung 3 plus the extracted spans shown *in the prompt* |
| — | `flag_copy` | Control, no LLM: abstains exactly when the digest is empty |

**Rung 4 does not use a language model to write the answer.** It detects the
attribute, extracts matching spans, aggregates their polarity and fills a
template. Its low hallucination rate is a design property, not an
experimental finding, What makes it defensible —
unlike the earlier `NATURAL_MAP` — is that it keeps the source review ids, so
every claim is traceable and checkable.

Rung 5 is the actual research question: can a tuned small model reach rung 4's
grounding without rung 4's hand-written pattern table?

Rung 6 exists because rung 5 answered a narrower question than it looked like.
Runs 1-3 supervised abstention as a *rate*: the test that decides a refusal
(did a pattern match a span?) is not recoverable from the prompt, so the model
could only learn how often to refuse, never when. Rung 6 puts the spans, their
polarity and their rank tags in the prompt and asks the model to judge them.

`flag_copy` is the control that keeps rung 6 honest. The digest is empty exactly
when the template finds no spans, so a model that merely copies the flag cannot
beat the template restricted to the same context window — and `flag_copy` *is*
that, measured rather than argued. It uses no language model, so it is
reportable in every run including CPU-only ones. Read `flag_adherence` against
it: adherence of 1.000 means the model reproduced the extractor's decision,
keyword mirages included, which is a description of behaviour and not a score.

---

## Metrics

Labels live in `artifacts/eval_questions.csv` and were decided by reading the retrieved
reviews (`scripts/label.py`), **not** by running the system.

| Metric | What it catches |
|---|---|
| `overclaim_rate` | Answers confidently when the reviews contain no evidence. The hallucination measure that matters. |
| `answerable_recall` | Answers when evidence *is* present. Stops "always abstain" from winning. |
| `citation_precision` | Of the reviews it cited, how many genuinely support the answer. |
| `citation_recall_at_k` | Of the supporting reviews it was *allowed* to cite (`min(gold, MAX_CITATIONS)`), how many it found. Normalising by the citation budget stops a large gold set from capping the score for reasons unrelated to citation quality. |
| `quote_fidelity` | Every quoted string appears verbatim in a cited review. |
| `citation_validity` | Every cited id was actually retrieved. |
| `retrieval_recall@k` | Whether the supporting reviews were retrieved at all — separates retrieval failures from generation failures. |
| `conciseness` | ≤ 2 sentences and ≤ 60 words. |
| `flag_adherence` | Evidence-conditioned rungs only: did the model abstain exactly when the digest was empty? Deliberately not a quality measure — departures are where the model judges for itself, and only overclaim and recall can say whether a departure was right. |

`overclaim_rate` and `answerable_recall` are adversarial to each other by
design: a system that abstains on everything scores 0 on the first and 0 on
the second. Neither can be gamed alone.

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Several tests exist specifically to prove the harness is not self-confirming:

- `test_overclaiming_system_is_penalised` — a system that invents answers scores `overclaim_rate = 1.0`
- `test_always_abstaining_system_is_penalised` — a mute system scores `answerable_recall = 0.0`
- `test_wrong_citations_are_penalised` — citing the wrong reviews scores `citation_precision = 0.0`
- `test_unlabelled_gold_set_is_rejected` — an unlabelled gold set raises rather than silently scoring everything
- `test_flag_adherence_is_not_a_quality_score` — a system that copies the digest perfectly still scores `overclaim_rate = 1.0` when the digest is wrong
- `test_departing_from_the_digest_is_recorded` — rejecting offered evidence is scored as a departure, not as disobedience
- `test_digest_only_shows_reviews_the_answer_could_cite` — every span shown to the model carries a resolvable rank tag

---

## Fine-tuning: supervising the decision rather than the rate

`notebooks/lora_finetune_run4_colab.ipynb` trains two adapters against rung 6 and scores both.

```bash
# 4a -- evidence made observable, teacher unchanged
python scripts/make_finetune_data.py --prompt evidence_flag --out artifacts/sft_flag.jsonl

# 4b -- teacher also refuses when the evidence carries no verdict
python scripts/make_finetune_data.py --prompt evidence_flag --neutral-as-abstain \
                            --out artifacts/sft_flag_nv.jsonl

python scripts/finetune.py --data artifacts/sft_flag.jsonl --out artifacts/lora-run4a \
                   --batch-size 2 --grad-accum 8 --max-len 1536
python scripts/run_eval.py --gold artifacts/eval_questions.csv \
                   --adapter artifacts/lora-run4a --strategies evidence_flag
```

Two things about those flags are load-bearing:

**`--max-len 1536`.** The digest makes rung 6's prompts roughly 300 tokens longer
than rung 3's, and at the previous 1024 limit the longest examples lost their
entire completion to right-truncation: every label masked, no supervised tokens,
still counted as training data. `scripts/finetune.py` now measures this and aborts if it
affects more than 5% of the set.

**`--batch-size 2 --grad-accum 8`.** Effective batch stays at 16, matching runs
1-3, so a difference between runs is a difference in the data rather than in the
optimiser.

Without `--neutral-as-abstain` the teacher abstains if and only if the digest is
empty — 188 of 188 abstentions in 4a's data — so a model can score perfectly by
copying the flag and never judging anything. The flag relabels the template's
no-verdict branch, which is where the keyword mirages live: a ladder review
saying "reach the top cabinets to clean the fan blades" is offered as evidence
about how easy the ladder is to clean. Those relabelled rows are the only
supervision in the project that says *evidence was offered and should still be
rejected*. Abstention share is held at ~35% in both, so 4a and 4b differ in
which items are refusals, not how many.

---

## Known limitations

- Attribute detection and evidence extraction are pattern-based, so recall is
  bounded by the pattern table. Three failure modes found by running against
  the real subset (each now covered by a regression test): *"I cannot inform
  anyone… in regards to being leak proof or easy to clean"* matches the
  `easy to clean` pattern because the negator sits outside the 28-character
  window; and bare dimension statements ("it is small") needed subject-anchored
  patterns to avoid matching "for a small child", which is about the user
  rather than the product; and curly apostrophes (U+2019, pervasive in Amazon
  text) silently blocked every pattern written with a straight apostrophe, so
  "It’s small" matched nothing. Text is now normalised for matching only —
  the substitution is one character for one, so offsets into the original
  review are preserved and quotes keep the reviewer's own punctuation. Rung 5
  exists to address this class of error.
- Evidence is extracted from a wider pool (`EVIDENCE_K`, default 12) than the
  LLM context (`TOP_K`, default 6), because span extraction is cheap and
  recall-limited while a 0.5B model's context is not. The labelling sheet is
  generated at `EVIDENCE_K` so gold labels cover exactly the reviews the
  system reasons over.
- Answers cite at most `MAX_CITATIONS` (default 5) reviews, in relevance
  order. Citation recall is therefore recall@5, not unbounded recall.
- Answers summarise polarity across spans; they do not reconcile genuinely
  conflicting reviews beyond reporting the split.
- `quote_fidelity` and `citation_validity` are automatic; semantic
  faithfulness still needs a human or LLM judge.
- Products are sampled across the popularity range, so results should not be
  read as representative of the whole category.

---

## Author

**Sanjay Krishnan**, MSc Data Science & AI, Queen's University Belfast ·
[LinkedIn](https://www.linkedin.com/in/sanjay-krishnan-0613b944a/) · [GitHub](https://github.com/sanjayk305)

Data: Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (2024), Amazon Reviews 2023. Released under the [MIT License](LICENSE).
