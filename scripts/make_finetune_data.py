#!/usr/bin/env python3
"""Build LoRA training data from the rule-based generator's own output.

This is deliberate weak supervision: the rule-based generator (rung 4) is
high-precision but low-coverage — it only fires when a hand-written pattern
matches. Training a small model on its outputs is an attempt to generalise
past the pattern table, which is exactly the limitation your report names.

Two guards make this honest rather than circular:
  * items are drawn ONLY from products outside the evaluation set, so the
    model is never trained on questions it will be measured on;
  * abstentions are kept in the training data at their natural rate, so the
    model learns when NOT to answer rather than learning to always answer.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Set

from make_eval_set import QUESTION_BANK

from review_qa import config
from review_qa.generation import (
    ABSTAIN_TOKEN,
    CONSTRAINED_PROMPT,
    EvidenceConditionedGenerator,
    EvidenceTemplateGenerator,
    _fallback_for,
    format_context,
)
from review_qa.pipeline import ReviewQA


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", type=Path, default=config.SUBSET_PATH)
    ap.add_argument("--out", type=Path, default=config.ARTIFACT_DIR / "sft_data.jsonl")
    ap.add_argument("--holdout", type=Path, default=config.ARTIFACT_DIR / "eval_questions.csv",
                    help="eval set whose products must be excluded from training")
    ap.add_argument("--max-abstain-ratio", type=float, default=0.35)
    ap.add_argument("--prompt", choices=["constrained", "evidence_flag"],
                    default="constrained",
                    help="which prompt to supervise. 'evidence_flag' shows the "
                         "extracted spans in the prompt, so the model is trained "
                         "to judge evidence it can see rather than to reproduce "
                         "an abstention rate it cannot observe.")
    ap.add_argument("--neutral-as-abstain", action="store_true",
                    help="treat the template's no-verdict branch as an abstention. "
                         "That branch reports that reviewers 'mention' an attribute "
                         "without saying anything good or bad about it, and it is "
                         "where the keyword mirages live -- a ladder review saying "
                         "'reach top cabinets to clean fan blades' is offered as "
                         "evidence about how easy the ladder is to clean. Without "
                         "this flag the teacher abstains if and only if the digest "
                         "is empty, so the model can score perfectly by copying the "
                         "flag and never has to judge the evidence it is shown.")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    held_out: Set[str] = set()
    if args.holdout.exists():
        import csv
        with open(args.holdout, newline="", encoding="utf-8") as f:
            held_out = {r["parent_asin"].strip() for r in csv.DictReader(f)}
        print(f"[holdout] excluding {len(held_out)} evaluation products from training")

    qa = ReviewQA(subset_path=args.subset)
    gen = EvidenceTemplateGenerator()
    # Prompt-only use: build_prompt never calls the model, so no LLM is needed
    # to render the training prompts.
    flag_gen = EvidenceConditionedGenerator(llm=None)
    rng = random.Random(args.seed)

    answered: List[dict] = []
    abstained_rows: List[dict] = []
    for product in qa.list_products():
        if product.parent_asin in held_out:
            continue
        for question in QUESTION_BANK:
            retrieved = qa.registry.search(product.parent_asin, question)
            if not retrieved:
                continue
            ans = gen.answer(question, retrieved)
            # Supervise the contract the prompt actually states. Training on the
            # natural-language fallback while the prompt demands a literal token
            # teaches the model to violate its own instructions, and any
            # detector keyed on the token then scores a correct abstention as an
            # answer. The token is mapped back to a readable sentence at
            # inference time by ConstrainedRAGGenerator.
            #
            # The evidence_flag prompt resolves that tension differently: it
            # *asks* for the prose refusal, so the target names the attribute
            # (which run 3 suggests carries signal the bare token does not)
            # while still matching the instruction the model was given.
            if args.prompt == "evidence_flag":
                prompt_text = flag_gen.build_prompt(question, retrieved)
                abstain_target = _fallback_for(ans.attributes)
            else:
                prompt_text = CONSTRAINED_PROMPT.format(
                    question=question, context=format_context(retrieved))
                abstain_target = ABSTAIN_TOKEN

            # A no-verdict answer is built entirely from neutral spans. Under
            # --neutral-as-abstain it is relabelled as a refusal, which is the
            # only way this supervision contains an example of "evidence was
            # offered and should still be rejected".
            no_verdict = (not ans.abstained and bool(ans.evidence)
                          and all(sp.polarity == "neutral" for sp in ans.evidence))
            abstained = ans.abstained or (args.neutral_as_abstain and no_verdict)

            target = abstain_target if abstained else ans.text
            if not abstained:
                tags = {r.review_id: f"[R{r.rank}]" for r in retrieved}
                cites = " ".join(tags[i] for i in ans.cited_review_ids if i in tags)
                target = f"{ans.text} {cites}".strip()
            record = {
                "prompt": prompt_text,
                "completion": target,
                "abstained": abstained,
                "relabelled_no_verdict": bool(abstained and not ans.abstained),
                "prompt_style": args.prompt,
                "parent_asin": product.parent_asin,
                "question": question,
            }
            (abstained_rows if abstained else answered).append(record)

    max_abstain = int(len(answered) * args.max_abstain_ratio / (1 - args.max_abstain_ratio))
    rng.shuffle(abstained_rows)
    data = answered + abstained_rows[:max_abstain]
    rng.shuffle(data)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[out] {len(data):,} examples -> {args.out} "
          f"({len(answered):,} answered, "
          f"{min(len(abstained_rows), max_abstain):,} abstentions)")


if __name__ == "__main__":
    main()
