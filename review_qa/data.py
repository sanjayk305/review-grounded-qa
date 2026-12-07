"""Review loading and product grouping.

The critical difference from the original pipeline: records keep their
identity. `load_docs()` previously did `obj.get("text")` and threw away
parent_asin, rating and everything else, which made product scoping and
citation impossible.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from review_qa import config


@dataclass(frozen=True)
class Review:
    review_id: str          # stable id, used for citations
    parent_asin: str
    rating: Optional[float]
    title: str
    text: str
    helpful_vote: int = 0
    verified_purchase: bool = False

    @property
    def full_text(self) -> str:
        """Review title + body. The title often carries the sharpest signal
        ('Too big for my small kitchen') so it is indexed alongside the body."""
        t = self.title.strip()
        b = self.text.strip()
        return f"{t}. {b}" if t and not b.startswith(t) else b or t

    def snippet(self, limit: int = 240) -> str:
        s = self.full_text.replace("\n", " ").strip()
        return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


@dataclass(frozen=True)
class Product:
    parent_asin: str
    title: str
    n_reviews: int
    mean_rating: Optional[float] = None

    @property
    def label(self) -> str:
        return self.title or self.parent_asin


def iter_jsonl(path: Path | str) -> Iterator[dict]:
    """Stream a JSONL file, skipping malformed lines.

    Unlike the original, this does not swallow every exception silently --
    it counts them so data quality is observable.
    """
    path = Path(path)
    bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
    if bad:
        print(f"[data] skipped {bad} malformed lines in {path.name}")


def _review_id(obj: dict, fallback_index: int) -> str:
    for key in ("review_id", "id"):
        if obj.get(key):
            return str(obj[key])
    user = obj.get("user_id") or "anon"
    ts = obj.get("timestamp") or fallback_index
    asin = obj.get("asin") or obj.get("parent_asin") or "unk"
    return f"{asin}-{user}-{ts}"


def parse_review(obj: dict, index: int = 0) -> Optional[Review]:
    text = (obj.get("text") or "").strip()
    if len(text) < config.MIN_REVIEW_CHARS:
        return None
    parent = obj.get("parent_asin") or obj.get("asin")
    if not parent:
        return None
    rating = obj.get("rating")
    try:
        rating = float(rating) if rating is not None else None
    except (TypeError, ValueError):
        rating = None
    return Review(
        review_id=_review_id(obj, index),
        parent_asin=str(parent),
        rating=rating,
        title=(obj.get("title") or "").strip(),
        text=text,
        helpful_vote=int(obj.get("helpful_vote") or 0),
        verified_purchase=bool(obj.get("verified_purchase", False)),
    )


def load_reviews(path: Path | str = None, limit: Optional[int] = None) -> List[Review]:
    path = Path(path or config.SUBSET_PATH)
    out: List[Review] = []
    for i, obj in enumerate(iter_jsonl(path)):
        r = parse_review(obj, i)
        if r is not None:
            out.append(r)
        if limit and len(out) >= limit:
            break
    return out


def group_by_product(reviews: Iterable[Review]) -> Dict[str, List[Review]]:
    grouped: Dict[str, List[Review]] = defaultdict(list)
    for r in reviews:
        grouped[r.parent_asin].append(r)
    return dict(grouped)


def load_products(path: Path | str = None,
                  grouped: Optional[Dict[str, List[Review]]] = None) -> Dict[str, Product]:
    """Product catalogue. Falls back to deriving one from the reviews
    themselves when no metadata file is available."""
    path = Path(path or config.PRODUCTS_PATH)
    titles: Dict[str, str] = {}
    if path.exists():
        titles = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    if grouped is None:
        return {a: Product(a, t, 0) for a, t in titles.items()}
    products: Dict[str, Product] = {}
    for asin, revs in grouped.items():
        ratings = [r.rating for r in revs if r.rating is not None]
        products[asin] = Product(
            parent_asin=asin,
            title=titles.get(asin, ""),
            n_reviews=len(revs),
            mean_rating=round(sum(ratings) / len(ratings), 2) if ratings else None,
        )
    return products


def save_reviews(reviews: Iterable[Review], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in reviews:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            n += 1
    return n
