#!/usr/bin/env python3
"""Interactive labelling tool for the evaluation set.

Shows one question at a time with its reviews numbered, asks a few short
questions, and writes eval_questions.csv for you. No CSV editing, no copying
review ids by hand.

    python scripts/label.py

Progress is saved after every item, so you can stop with 'q' and pick up
where you left off. Items already labelled are skipped.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from review_qa import config

FIELDS = ["question_id", "question", "parent_asin", "product_title",
          "answerable", "expected_verdict", "supporting_review_ids", "notes"]

VERDICTS = {"p": "positive", "n": "negative", "m": "mixed"}


def wrap(text: str, width: int, indent: str = "     ") -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width=width, initial_indent=indent,
                                   subsequent_indent=indent))


def parse_context(path: Path) -> Dict[str, List[Tuple[str, str, str]]]:
    """question_id -> [(review_id, rating, text), ...] exactly as labelled."""
    raw = path.read_text(encoding="utf-8")
    out: Dict[str, List[Tuple[str, str, str]]] = {}
    for block in raw.split("\n## ")[1:]:
        lines = block.strip().split("\n")
        qid = lines[0].strip()
        reviews = []
        for line in lines[1:]:
            m = re.match(r"^- `([^`]+)`\s*\(([^)]*)\)\s*[—-]\s*(.*)$", line.strip())
            if m:
                reviews.append((m.group(1), m.group(2), m.group(3)))
        out[qid] = reviews
    return out


def ask(prompt: str, valid: set) -> str:
    while True:
        v = input(prompt).strip().lower()
        if v in valid:
            return v
        print(f"   please type one of: {'/'.join(sorted(valid))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=config.ARTIFACT_DIR / "eval_questions.csv")
    ap.add_argument("--context", type=Path, default=config.ARTIFACT_DIR / "eval_context.md")
    ap.add_argument("--redo", action="store_true", help="re-label items already done")
    args = ap.parse_args()

    if not args.csv.exists() or not args.context.exists():
        raise SystemExit("Run make_eval_set.py first.")

    width = min(shutil.get_terminal_size((100, 24)).columns - 2, 110)
    rows = list(csv.DictReader(open(args.csv, newline="", encoding="utf-8")))
    context = parse_context(args.context)

    todo = [r for r in rows if args.redo or not (r.get("answerable") or "").strip()]
    done = len(rows) - len(todo)
    if not todo:
        print("Everything is already labelled. Use --redo to start over.")
        return

    print("=" * width)
    print("LABELLING".center(width))
    print("=" * width)
    print("For each question, read the reviews and decide ONE thing:")
    print("  Could a shopper answer this question from THESE reviews?")
    print()
    print("  y = yes, these reviews answer it")
    print("  n = no, they do not (this is a good answer — say no often)")
    print("  s = skip for now")
    print("  q = save and quit")
    print()
    print(f"{done} of {len(rows)} already done.")
    input("Press Enter to start… ")

    for i, row in enumerate(todo, start=1):
        qid = row["question_id"]
        reviews = context.get(qid, [])
        print("\n" + "=" * width)
        print(f"[{i}/{len(todo)}]  {row['question']}")
        print(f"Product: {row['product_title']}")
        print("=" * width)
        for n, (_rid, rating, text) in enumerate(reviews, start=1):
            print(f"\n {n:>2}. ({rating})")
            print(wrap(text, width))
        print("\n" + "-" * width)

        a = ask("Can these reviews answer the question?  [y/n/s/q] ", {"y", "n", "s", "q"})
        if a == "q":
            break
        if a == "s":
            continue
        if a == "n":
            row["answerable"] = "no"
            row["expected_verdict"] = "na"
            row["supporting_review_ids"] = ""
        else:
            row["answerable"] = "yes"
            v = ask("Overall, is the picture positive, negative or mixed?  [p/n/m] ",
                    set(VERDICTS))
            row["expected_verdict"] = VERDICTS[v]
            while True:
                picked = input("Which review numbers actually answer it? (e.g. 1 4 7) ").strip()
                nums = [int(x) for x in re.findall(r"\d+", picked)]
                bad = [n for n in nums if not (1 <= n <= len(reviews))]
                if bad:
                    print(f"   no review numbered {bad[0]}; there are {len(reviews)}")
                    continue
                if not nums:
                    print("   pick at least one, or press Ctrl+C and answer 'n' instead")
                    continue
                break
            row["supporting_review_ids"] = "|".join(reviews[n - 1][0] for n in nums)
        note = input("Note (optional, press Enter to skip): ").strip()
        row["notes"] = note

        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    labelled = sum(1 for r in rows if (r.get("answerable") or "").strip())
    yes = sum(1 for r in rows if (r.get("answerable") or "").strip().lower() == "yes")
    print("\n" + "=" * width)
    print(f"Saved. {labelled}/{len(rows)} labelled — {yes} answerable, {labelled - yes} not.")
    if labelled == len(rows):
        print("\nAll done. Now run:")
        print(f"   python scripts/run_eval.py --gold {args.csv} --no-llm")
    else:
        print("\nRun `python scripts/label.py` again to continue where you left off.")


if __name__ == "__main__":
    main()
