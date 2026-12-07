#!/usr/bin/env python3
"""Generate the human labelling sheet for the evaluation set.

Produces two files:

  eval_questions.csv  -- question_id, question, parent_asin, and EMPTY label
                         columns for you to fill in by hand
  eval_context.md     -- for each item, the reviews retrieved for that
                         question, with review ids, so labelling is a matter
                         of reading rather than guessing

The labels must be decided from eval_context.md, NOT by running the system.
If you label from the system's own output you rebuild the circularity the
old harness had, and every metric becomes self-confirming again.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Sequence

from review_qa import config
from review_qa.pipeline import ReviewQA

QUESTION_BANK: Sequence[str] = (
    "Is this good for a small kitchen?",
    "Is it easy to clean?",
    "Does it feel durable?",
    "Is it sturdy or does it wobble?",
    "Is the material good quality?",
    "Is it worth the price?",
    "Is it comfortable to use?",
    "Is it noisy when running?",
    "Does it match the description?",
    "Does it take up a lot of counter space?",
)

FIELDS = ["question_id", "question", "parent_asin", "product_title",
          "answerable", "expected_verdict", "supporting_review_ids", "notes"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", type=Path, default=config.SUBSET_PATH)
    ap.add_argument("--n-products", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=config.EVIDENCE_K,
                help="must match config.EVIDENCE_K so you label exactly the "
                     "reviews the system reasons over")
    ap.add_argument("--out-csv", type=Path, default=config.ARTIFACT_DIR / "eval_questions.csv")
    ap.add_argument("--out-md", type=Path, default=config.ARTIFACT_DIR / "eval_context.md")
    args = ap.parse_args()

    qa = ReviewQA(subset_path=args.subset)
    products = qa.list_products(min_reviews=config.MIN_REVIEWS_PER_PRODUCT)[: args.n_products]
    if not products:
        raise SystemExit("No products with enough reviews. Rebuild the subset.")

    rows: List[dict] = []
    md: List[str] = [
        "# Evaluation labelling context",
        "",
        "For each item below, read the retrieved reviews and fill the matching row",
        "in `eval_questions.csv`:",
        "",
        "- **answerable**: `yes` if these reviews genuinely address the question, else `no`.",
        "- **expected_verdict**: `positive` / `negative` / `mixed` / `na`.",
        "- **supporting_review_ids**: pipe-separated ids of the reviews that actually",
        "  support an answer (leave blank if not answerable).",
        "",
        "Do not run the system first. Label from the reviews only.",
        "",
    ]

    for p in products:
        for q in QUESTION_BANK:
            qid = f"{p.parent_asin}::{q[:24].strip().replace(' ', '_')}"
            retrieved = qa.registry.search(p.parent_asin, q, top_k=args.top_k)
            rows.append({
                "question_id": qid,
                "question": q,
                "parent_asin": p.parent_asin,
                "product_title": p.label,
                "answerable": "",
                "expected_verdict": "",
                "supporting_review_ids": "",
                "notes": "",
            })
            md.append(f"## {qid}")
            md.append(f"**Product:** {p.label}  ({p.n_reviews} reviews)")
            md.append(f"**Question:** {q}")
            md.append("")
            for r in retrieved:
                stars = f"{r.review.rating:.0f}/5" if r.review.rating else "unrated"
                md.append(f"- `{r.review_id}` ({stars}) — {r.review.snippet(320)}")
            md.append("")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    args.out_md.write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote {len(rows)} unlabelled items to {args.out_csv}")
    print(f"Wrote labelling context to {args.out_md}")
    print("\nNext: fill in answerable / expected_verdict / supporting_review_ids,")
    print("then run:  python scripts/run_eval.py --gold", args.out_csv)


if __name__ == "__main__":
    main()
