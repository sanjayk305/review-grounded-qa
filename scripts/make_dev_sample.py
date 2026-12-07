#!/usr/bin/env python3
"""Build a DEVELOPMENT FIXTURE from the old text-only 50k subset.

This exists only so the pipeline and its tests can run before the real
product-scoped subset is built. The old subset has no parent_asin, so
reviews here are clustered by topic (TF-IDF + k-means) and each cluster is
assigned a synthetic ASIN. Clusters are topically coherent, which makes
retrieval behaviour meaningful to test, but they are NOT real products.

Never report results from this fixture. Use build_subset.py for anything
that goes in the dissertation.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from review_qa import config
from review_qa.data import Review, save_reviews


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/dev_fixture.jsonl"))
    ap.add_argument("--products-out", type=Path, default=Path("data/dev_products.json"))
    ap.add_argument("--n-clusters", type=int, default=40)
    ap.add_argument("--max-reviews", type=int, default=6000)
    ap.add_argument("--per-product", type=int, default=120)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    rng = random.Random(args.seed)
    texts, ratings = [], []
    with open(args.source, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = (obj.get("text") or "").strip()
            if len(t) < 80:
                continue
            texts.append(t)
            ratings.append(obj.get("rating"))
            if len(texts) >= args.max_reviews:
                break
    print(f"[fixture] loaded {len(texts):,} reviews")

    vec = TfidfVectorizer(max_features=20000, stop_words="english", sublinear_tf=True)
    X = vec.fit_transform(texts)
    km = MiniBatchKMeans(n_clusters=args.n_clusters, random_state=args.seed,
                         n_init=5, batch_size=1024)
    labels = km.fit_predict(X)
    print(f"[fixture] clustered into {args.n_clusters} pseudo-products")

    reviews, counts = [], {}
    for i, (t, lab) in enumerate(zip(texts, labels, strict=True)):
        asin = f"DEV{int(lab):03d}"
        if counts.get(asin, 0) >= args.per_product:
            continue
        counts[asin] = counts.get(asin, 0) + 1
        r = ratings[i]
        try:
            r = float(r) if r is not None else float(rng.choice([1, 3, 4, 5, 5]))
        except (TypeError, ValueError):
            r = float(rng.choice([1, 3, 4, 5, 5]))
        first = t.split(".")[0][:70].strip()
        reviews.append(Review(
            review_id=f"{asin}-r{counts[asin]:04d}",
            parent_asin=asin,
            rating=r,
            title=first,
            text=t,
            helpful_vote=rng.randint(0, 20),
            verified_purchase=rng.random() > 0.2,
        ))

    n = save_reviews(reviews, args.out)
    terms = vec.get_feature_names_out()
    order = np.asarray(km.cluster_centers_).argsort()[:, ::-1]
    titles = {
        f"DEV{c:03d}": "Dev fixture: " + ", ".join(terms[i] for i in order[c, :4])
        for c in range(args.n_clusters)
    }
    args.products_out.parent.mkdir(parents=True, exist_ok=True)
    args.products_out.write_text(json.dumps(titles, indent=2), encoding="utf-8")
    print(f"[fixture] wrote {n:,} reviews across {len(counts)} pseudo-products -> {args.out}")


if __name__ == "__main__":
    main()
