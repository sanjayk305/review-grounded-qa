"""End-to-end wiring: reviews -> product-scoped retrieval -> answer + citations."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from review_qa import config
from review_qa.data import Product, Review, group_by_product, load_products, load_reviews
from review_qa.generation import LLM, Answer, Generator, build_generators
from review_qa.retrieval import Encoder, RetrievedReview, RetrieverRegistry


@dataclass
class QAResult:
    question: str
    parent_asin: str
    answer: Answer
    retrieved: List[RetrievedReview] = field(default_factory=list)

    @property
    def cited(self) -> List[RetrievedReview]:
        ids = set(self.answer.cited_review_ids)
        return [r for r in self.retrieved if r.review_id in ids]


class ReviewQA:
    def __init__(self,
                 subset_path: Optional[Path | str] = None,
                 reviews: Optional[Sequence[Review]] = None,
                 encoder: Optional[Encoder] = None,
                 llm: Optional[LLM] = None,
                 cfg: config.RetrievalConfig = config.DEFAULT_RETRIEVAL):
        self.reviews = list(reviews) if reviews is not None else load_reviews(subset_path)
        if not self.reviews:
            raise ValueError(
                "No reviews loaded. Run scripts/build_subset.py first, or set REVIEWQA_SUBSET."
            )
        self.grouped = group_by_product(self.reviews)
        self.products: Dict[str, Product] = load_products(grouped=self.grouped)
        self.registry = RetrieverRegistry(self.grouped, encoder=encoder, cfg=cfg)
        self.generators: Dict[str, Generator] = build_generators(llm)
        self.default_strategy = "constrained" if llm is not None else "evidence"

    # -- introspection -------------------------------------------------------
    def list_products(self, min_reviews: int = 1) -> List[Product]:
        return sorted(
            (p for p in self.products.values() if p.n_reviews >= min_reviews),
            key=lambda p: -p.n_reviews,
        )

    def reviews_for(self, parent_asin: str) -> List[Review]:
        return self.grouped.get(parent_asin, [])

    # -- the actual task -----------------------------------------------------
    def ask(self, question: str, parent_asin: str,
            strategy: Optional[str] = None,
            top_k: Optional[int] = None) -> QAResult:
        strategy = strategy or self.default_strategy
        if strategy not in self.generators:
            raise KeyError(
                f"Unknown strategy {strategy!r}. Available: {sorted(self.generators)}. "
                "LLM-backed strategies require passing llm= to ReviewQA."
            )
        # Retrieve a wider pool than the LLM context: the evidence generator
        # scans all of it, LLM generators truncate to their own context_k.
        pool = top_k or max(self.registry.cfg.top_k, self.registry.cfg.evidence_k)
        retrieved = self.registry.search(parent_asin, question, top_k=pool)
        answer = self.generators[strategy].answer(question, retrieved)
        return QAResult(question=question, parent_asin=parent_asin,
                        answer=answer, retrieved=list(retrieved))
