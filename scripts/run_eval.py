#!/usr/bin/env python3
"""Run the strategy ladder against the labelled gold set and print the table."""
from __future__ import annotations

import argparse
from pathlib import Path

from review_qa import config
from review_qa.evaluation import format_table, load_gold, run_evaluation
from review_qa.pipeline import ReviewQA


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--subset", type=Path, default=config.SUBSET_PATH)
    ap.add_argument("--out", type=Path, default=config.ARTIFACT_DIR / "results")
    ap.add_argument("--strategies", nargs="+",
                    default=["evidence", "flag_copy", "raw", "rag", "constrained"])
    ap.add_argument("--no-llm", action="store_true",
                    help="evaluate only the strategies that need no language "
                         "model (evidence, flag_copy)")
    ap.add_argument("--adapter", type=Path, default=None,
                    help="path to a LoRA adapter; adds the 'finetuned' rung")
    args = ap.parse_args()

    # Strategies that never call a language model, so they run on CPU and are
    # reportable in every run.
    RULE_BASED = ("evidence", "flag_copy")

    llm = None
    strategies = list(args.strategies)
    if args.no_llm:
        strategies = [s for s in strategies if s in RULE_BASED] or list(RULE_BASED)
    else:
        try:
            from review_qa.generation import QwenLLM
            llm = QwenLLM(adapter_path=str(args.adapter) if args.adapter else None)
        except Exception as exc:  # noqa: BLE001
            if args.adapter is not None:
                # Falling back here would print a table of rule-based scores under
                # the name of a fine-tuning run. That is how a crashed training job
                # becomes a plausible-looking row in a report, so refuse instead.
                raise SystemExit(
                    f"[abort] --adapter {args.adapter} was requested but the model "
                    f"could not be loaded ({exc.__class__.__name__}: {exc}). "
                    f"Refusing to report rule-based scores as a fine-tuned run."
                ) from exc
            print(f"[warn] could not load the LLM ({exc.__class__.__name__}: {exc}).")
            print("[warn] evaluating the rule-based generators only.")
            strategies = [s for s in strategies if s in RULE_BASED] or list(RULE_BASED)

    qa = ReviewQA(subset_path=args.subset, llm=llm)
    gold = load_gold(args.gold)
    print(f"Loaded {len(gold)} labelled items "
          f"({sum(g.answerable for g in gold)} answerable, "
          f"{sum(not g.answerable for g in gold)} unanswerable)\n")

    results = run_evaluation(qa, gold, strategies, out_dir=args.out)
    print(format_table(results))
    print(f"\nWrote {args.out}/summary.json and {args.out}/per_item.csv")


if __name__ == "__main__":
    main()
