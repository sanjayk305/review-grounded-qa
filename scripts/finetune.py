#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-0.5B-Instruct on the grounded-answer data.

    python scripts/make_finetune_data.py
    python scripts/finetune.py --data artifacts/sft_data.jsonl --out artifacts/lora-qwen
    python scripts/run_eval.py --gold artifacts/eval_questions.csv --adapter artifacts/lora-qwen

The point is to test whether a tuned small model can reach the rule-based
generator's grounding without its pattern table — i.e. whether rung 5 beats
rung 3 on overclaim_rate while beating rung 4 on answerable_recall.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from review_qa import config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=config.ARTIFACT_DIR / "sft_data.jsonl")
    ap.add_argument("--out", type=Path, default=config.ARTIFACT_DIR / "lora-qwen")
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="gradient accumulation steps. Effective batch is "
                         "batch-size * grad-accum; hold that product constant "
                         "when changing batch size, or the comparison between "
                         "runs is confounded by the optimiser rather than the data.")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[data] {len(rows):,} examples")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode(row):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False, add_generation_prompt=True)
        full = prompt + row["completion"] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False, truncation=True,
                    max_length=args.max_len)["input_ids"]
        # Mask the prompt: loss is computed on the answer only.
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids),
                "labels": labels[:len(f_ids)]}

    ds = Dataset.from_list(rows).map(encode, remove_columns=list(rows[0].keys()))

    # Guard against silent truncation. `encode` truncates the prompt+completion
    # from the right at max_len, so an example whose prompt alone reaches the
    # limit keeps none of its answer tokens -- every label is -100 and it
    # contributes nothing to the loss while still counting as training data.
    # The evidence-conditioned prompt is ~300 tokens longer than the constrained
    # one, which puts its longest examples exactly on that boundary, so this
    # has to be checked rather than assumed.
    supervised = [sum(1 for t in r if t != -100) for r in ds["labels"]]
    empty = [i for i, n in enumerate(supervised) if n == 0]
    if empty:
        share = len(empty) / len(ds)
        print(f"[data] WARNING: {len(empty)} of {len(ds):,} examples ({share:.1%}) "
              f"lost their entire completion to truncation at max_len="
              f"{args.max_len} and were dropped.")
        if share > 0.05:
            raise SystemExit(
                f"[abort] {share:.1%} of the training data carries no supervised "
                f"tokens. Raise --max-len (the longest prompt here needs about "
                f"{max(len(r) for r in ds['input_ids'])} tokens) rather than "
                f"training on it.")
        ds = ds.select([i for i in range(len(ds)) if i not in set(empty)])
    print(f"[data] {len(ds):,} usable examples, "
          f"median {sorted(supervised)[len(supervised) // 2]} supervised tokens each")

    split = ds.train_test_split(test_size=0.1, seed=config.SEED)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    # TrainingArguments' signature changes between transformers major versions
    # (v5 dropped warmup_ratio, and evaluation_strategy was renamed to
    # eval_strategy in v4.19). Rather than pin a version, pass only the
    # arguments this installation actually accepts and say what was dropped.
    wanted = {
        "output_dir": str(args.out),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        # Trainer defaults the eval batch to 8 regardless of the train batch.
        # At this sequence length that is one ~7 GB logits allocation
        # (8 x 1536 x 152k vocab), which OOMs a T4 between epochs while
        # training itself fits comfortably. Eval loss is diagnostic only here,
        # so it is not worth any memory headroom.
        "per_device_eval_batch_size": 1,
        "eval_accumulation_steps": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "warmup_ratio": 0.05,
        "logging_steps": 20,
        "eval_strategy": "epoch",
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "seed": config.SEED,
        "fp16": torch.cuda.is_available(),
        "report_to": [],
    }
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    kwargs = {k: v for k, v in wanted.items() if k in accepted}
    dropped = sorted(set(wanted) - set(kwargs))
    if dropped:
        print(f"[args] not supported by this transformers version, skipped: {dropped}")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**kwargs),
        train_dataset=split["train"], eval_dataset=split["test"],
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[out] adapter saved to {args.out}")


if __name__ == "__main__":
    main()
