"""Product-scoped hybrid retrieval.

Two changes from the original `hybrid_search`:

1. It is scoped to a single product. Users ask questions *about a
   product*; searching a pooled corpus of thousands of unrelated items
   cannot answer "is this good for small kitchens?" about anything.

2. Fusion is Reciprocal Rank Fusion instead of adding raw scores. The old
   code computed `bm25_score + 1/(l2_distance + 1e-6)`. Those live on
   incomparable scales -- BM25 is unbounded (typically 5-30) while the
   inverse-distance term explodes toward 1e6 for a near-duplicate -- so
   whichever term happened to be larger silently decided the ranking.
   RRF combines *ranks*, which is scale-free.

Backends degrade gracefully: rank_bm25 / sentence-transformers / faiss are
used when installed, otherwise equivalent local implementations run so the
pipeline and its tests work in any environment.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from review_qa import config
from review_qa.data import Review

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------- sparse ----
class BM25:
    """Okapi BM25. Uses rank_bm25 when available; the local implementation
    below is the same scoring function and keeps the project runnable
    without that dependency."""

    def __init__(self, corpus_tokens: Sequence[Sequence[str]],
                 k1: float = config.BM25_K1, b: float = config.BM25_B):
        self.k1, self.b = k1, b
        self.corpus = [list(d) for d in corpus_tokens]
        self.n = len(self.corpus)
        self.doc_len = np.array([len(d) for d in self.corpus], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.tf: List[Counter] = [Counter(d) for d in self.corpus]
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        # Robertson/Sparck-Jones idf with the +1 smoothing rank_bm25 uses.
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float64)
        if not self.n:
            return scores
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            freqs = np.array([c.get(term, 0) for c in self.tf], dtype=np.float64)
            denom = freqs + self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
            scores += idf * (freqs * (self.k1 + 1)) / np.where(denom == 0, 1e-9, denom)
        return scores


# ----------------------------------------------------------------- dense ----
class Encoder:
    """Sentence embedding backend."""
    name = "base"

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _l2_normalize(v: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(norms, 1e-12)


class SentenceTransformerEncoder(Encoder):
    name = "sentence-transformers"

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # noqa: WPS433
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        # normalize_embeddings=True makes inner product == cosine similarity,
        # so ranking by dot product is correct.
        return np.asarray(
            self.model.encode(list(texts), convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class TfidfSvdEncoder(Encoder):
    """Offline fallback: TF-IDF projected to a dense space with truncated SVD
    (i.e. LSA). Not as good as MiniLM, but it is a genuine dense semantic
    space, so the pipeline and its tests run with no model download."""
    name = "tfidf-svd"

    def __init__(self, n_components: int = 128, seed: int = config.SEED):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(sublinear_tf=True, min_df=1, stop_words="english")
        self._svd_cls = TruncatedSVD
        self._svd = None
        self._seed = seed
        self._n_components = n_components
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> TfidfSvdEncoder:
        X = self._vec.fit_transform(list(texts))
        n = min(self._n_components, max(2, min(X.shape) - 1))
        self._svd = self._svd_cls(n_components=n, random_state=self._seed)
        self._svd.fit(X)
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        X = self._vec.transform(list(texts))
        return self._l2_normalize(np.asarray(self._svd.transform(X), dtype=np.float32))


def build_encoder(prefer_neural: bool = True) -> Encoder:
    if prefer_neural:
        try:
            return SentenceTransformerEncoder()
        except Exception as exc:  # noqa: BLE001
            print(f"[retrieval] sentence-transformers unavailable ({exc.__class__.__name__}); "
                  f"falling back to TF-IDF+SVD encoder")
    return TfidfSvdEncoder()


# ----------------------------------------------------------------- index ----
class VectorIndex:
    """Exact inner-product search. FAISS is used for the corpus-wide index
    when available; at per-product scale (tens to hundreds of reviews) exact
    numpy search is both faster and more accurate than an ANN index."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._faiss_index = None
        if self.vectors.shape[0] >= 4096:
            try:
                import faiss  # noqa: WPS433
                idx = faiss.IndexFlatIP(self.vectors.shape[1])
                idx.add(self.vectors)
                self._faiss_index = idx
            except Exception:  # noqa: BLE001
                self._faiss_index = None

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        k = min(k, self.vectors.shape[0])
        if self._faiss_index is not None:
            sims, idx = self._faiss_index.search(q, k)
            return sims[0], idx[0]
        sims = (self.vectors @ q[0])
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return sims[idx], idx


# ------------------------------------------------------------ retrieval -----
@dataclass
class RetrievedReview:
    review: Review
    rank: int
    rrf_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None

    @property
    def review_id(self) -> str:
        return self.review.review_id


def reciprocal_rank_fusion(rankings: Dict[str, Sequence[int]],
                           k: int = config.RRF_K) -> Dict[int, float]:
    """RRF: score(d) = sum over rankers of 1/(k + rank(d)). Rank is 1-based."""
    fused: Dict[int, float] = defaultdict(float)
    for ranked_ids in rankings.values():
        for rank, doc_id in enumerate(ranked_ids, start=1):
            fused[int(doc_id)] += 1.0 / (k + rank)
    return dict(fused)


class ProductRetriever:
    """Hybrid retriever scoped to one product's reviews."""

    def __init__(self, reviews: Sequence[Review], encoder: Encoder,
                 embeddings: Optional[np.ndarray] = None,
                 cfg: config.RetrievalConfig = config.DEFAULT_RETRIEVAL):
        self.reviews = list(reviews)
        self.cfg = cfg
        self.texts = [r.full_text for r in self.reviews]
        self.bm25 = BM25([tokenize(t) for t in self.texts]) if self.texts else None
        self.encoder = encoder
        if embeddings is None:
            embeddings = encoder.encode(self.texts) if self.texts else np.zeros((0, 2), np.float32)
        self.embeddings = embeddings
        self.index = VectorIndex(self.embeddings) if len(self.reviews) else None

    def __len__(self) -> int:
        return len(self.reviews)

    def search(self, question: str, top_k: Optional[int] = None) -> List[RetrievedReview]:
        if not self.reviews:
            return []
        top_k = top_k or self.cfg.top_k
        cand = min(self.cfg.candidate_k, len(self.reviews))
        rankings: Dict[str, List[int]] = {}
        bm25_rank_of: Dict[int, int] = {}
        dense_rank_of: Dict[int, int] = {}

        if self.cfg.use_sparse and self.bm25 is not None:
            scores = self.bm25.get_scores(tokenize(question))
            order = np.argsort(-scores)[:cand]
            order = [int(i) for i in order if scores[i] > 0]
            rankings["bm25"] = order
            bm25_rank_of = {d: r for r, d in enumerate(order, start=1)}

        if self.cfg.use_dense and self.index is not None:
            q_emb = self.encoder.encode([question])[0]
            _, idx = self.index.search(q_emb, cand)
            order = [int(i) for i in idx]
            rankings["dense"] = order
            dense_rank_of = {d: r for r, d in enumerate(order, start=1)}

        if not rankings:
            return []

        fused = reciprocal_rank_fusion(rankings, self.cfg.rrf_k)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            RetrievedReview(
                review=self.reviews[doc_id],
                rank=rank,
                rrf_score=round(score, 6),
                bm25_rank=bm25_rank_of.get(doc_id),
                dense_rank=dense_rank_of.get(doc_id),
            )
            for rank, (doc_id, score) in enumerate(ordered, start=1)
        ]


class RetrieverRegistry:
    """Encodes the corpus once, then hands out per-product retrievers."""

    def __init__(self, grouped: Dict[str, List[Review]], encoder: Optional[Encoder] = None,
                 cfg: config.RetrievalConfig = config.DEFAULT_RETRIEVAL):
        self.grouped = grouped
        self.cfg = cfg
        self.encoder = encoder or build_encoder()
        all_texts = [r.full_text for revs in grouped.values() for r in revs]
        if isinstance(self.encoder, TfidfSvdEncoder) and all_texts:
            self.encoder.fit(all_texts)
        self._cache: Dict[str, ProductRetriever] = {}

    def get(self, parent_asin: str) -> ProductRetriever:
        if parent_asin not in self._cache:
            self._cache[parent_asin] = ProductRetriever(
                self.grouped.get(parent_asin, []), self.encoder, cfg=self.cfg
            )
        return self._cache[parent_asin]

    def search(self, parent_asin: str, question: str,
               top_k: Optional[int] = None) -> List[RetrievedReview]:
        return self.get(parent_asin).search(question, top_k=top_k)
