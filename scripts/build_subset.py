#!/usr/bin/env python3
"""Build a product-scoped subset from the full Home_and_Kitchen dump.

Run this ONCE on the machine that holds the 10.7 GB file:

    python scripts/build_subset.py --full /path/to/Home_and_Kitchen.jsonl \
                           --meta /path/to/meta_Home_and_Kitchen.jsonl \
                           --out data/home_kitchen_products.jsonl

Why this exists: the previous 50k subset kept only the `text` field, so every
review was anonymous. Without parent_asin there is no product to ask a
question *about*, which is what the project needs.

Two streaming passes so memory stays flat regardless of file size:
  pass 1 -- count reviews per parent_asin
  pass 2 -- keep reviews for the selected products
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from review_qa import config
from review_qa.data import Review, iter_jsonl, parse_review, save_reviews


def count_products(full_path: Path, min_chars: int) -> Counter:
    counts: Counter = Counter()
    for i, obj in enumerate(iter_jsonl(full_path)):
        if i and i % 2_000_000 == 0:
            print(f"[pass 1] {i:,} reviews scanned, {len(counts):,} products seen")
        text = obj.get("text") or ""
        if len(text.strip()) < min_chars:
            continue
        parent = obj.get("parent_asin") or obj.get("asin")
        if parent:
            counts[str(parent)] += 1
    return counts


def choose_products(counts: Counter, n_products: int,
                    min_reviews: int, max_reviews: int, seed: int) -> List[str]:
    """Sample across the popularity range rather than taking only the biggest
    sellers -- a head-only sample would make retrieval look easier than it is."""
    eligible = [a for a, c in counts.items() if min_reviews <= c <= max_reviews * 4]
    if not eligible:
        raise SystemExit(
            f"No products with >= {min_reviews} reviews. Lower --min-reviews."
        )
    eligible.sort(key=lambda a: -counts[a])
    rng = random.Random(seed)
    if len(eligible) <= n_products:
        return eligible
    # stratify into thirds by review count, sample evenly from each
    third = len(eligible) // 3
    strata = [eligible[:third], eligible[third:2 * third], eligible[2 * third:]]
    per = max(1, n_products // 3)
    chosen: List[str] = []
    for s in strata:
        chosen.extend(rng.sample(s, min(per, len(s))))
    remaining = [a for a in eligible if a not in set(chosen)]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, n_products - len(chosen))])
    return chosen[:n_products]


def collect_reviews(full_path: Path, keep: set, max_per_product: int) -> List[Review]:
    per: Dict[str, List[Review]] = defaultdict(list)
    for i, obj in enumerate(iter_jsonl(full_path)):
        if i and i % 2_000_000 == 0:
            kept = sum(len(v) for v in per.values())
            print(f"[pass 2] {i:,} reviews scanned, {kept:,} kept")
        parent = obj.get("parent_asin") or obj.get("asin")
        if not parent or str(parent) not in keep:
            continue
        if len(per[str(parent)]) >= max_per_product:
            continue
        r = parse_review(obj, i)
        if r is not None:
            per[str(parent)].append(r)
    return [r for revs in per.values() for r in revs]


def load_titles(meta_path: Optional[Path], keep: set) -> Dict[str, str]:
    titles: Dict[str, str] = {}
    if not meta_path or not meta_path.exists():
        print("[meta] no metadata file; products will be labelled by ASIN")
        return titles
    for obj in iter_jsonl(meta_path):
        parent = obj.get("parent_asin") or obj.get("asin")
        if parent and str(parent) in keep:
            titles[str(parent)] = (obj.get("title") or "").strip()
    print(f"[meta] resolved {len(titles):,} product titles")
    return titles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", type=Path, default=config.FULL_REVIEWS_PATH)
    ap.add_argument("--meta", type=Path, default=config.FULL_META_PATH)
    ap.add_argument("--out", type=Path, default=config.SUBSET_PATH)
    ap.add_argument("--products-out", type=Path, default=config.PRODUCTS_PATH)
    ap.add_argument("--n-products", type=int, default=config.N_PRODUCTS)
    ap.add_argument("--min-reviews", type=int, default=config.MIN_REVIEWS_PER_PRODUCT)
    ap.add_argument("--max-reviews", type=int, default=config.MAX_REVIEWS_PER_PRODUCT)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    if not args.full.exists():
        raise SystemExit(f"Full review file not found: {args.full}")

    print(f"[pass 1] counting reviews per product in {args.full} …")
    counts = count_products(args.full, config.MIN_REVIEW_CHARS)
    print(f"[pass 1] {len(counts):,} products with usable reviews")

    chosen = choose_products(counts, args.n_products, args.min_reviews,
                             args.max_reviews, args.seed)
    keep = set(chosen)
    print(f"[select] {len(keep)} products "
          f"({min(counts[a] for a in keep)}-{max(counts[a] for a in keep)} reviews each)")

    print("[pass 2] collecting reviews …")
    reviews = collect_reviews(args.full, keep, args.max_reviews)
    n = save_reviews(reviews, args.out)
    print(f"[out] wrote {n:,} reviews to {args.out}")

    titles = load_titles(args.meta, keep)
    args.products_out.parent.mkdir(parents=True, exist_ok=True)
    args.products_out.write_text(
        json.dumps({a: titles.get(a, "") for a in sorted(keep)}, indent=2),
        encoding="utf-8")
    print(f"[out] wrote product catalogue to {args.products_out}")


if __name__ == "__main__":
    main()
