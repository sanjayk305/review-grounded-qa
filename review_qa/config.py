"""Central configuration. Paths are environment-driven so the same code runs
on Colab, on a laptop, or in CI without edits."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- data -------------------------------------------------------------------
# Full Amazon Reviews 2023 Home_and_Kitchen dump (~10.7 GB). Only needed once,
# by build_subset.py.
FULL_REVIEWS_PATH = _env_path("REVIEWQA_FULL_REVIEWS", str(PROJECT_ROOT / "data" / "Home_and_Kitchen.jsonl"))
# Optional product metadata (meta_Home_and_Kitchen.jsonl) for real product titles.
FULL_META_PATH = _env_path("REVIEWQA_FULL_META", str(PROJECT_ROOT / "data" / "meta_Home_and_Kitchen.jsonl"))
# Product-scoped subset produced by build_subset.py -- this is what the app uses.
SUBSET_PATH = _env_path("REVIEWQA_SUBSET", str(PROJECT_ROOT / "data" / "home_kitchen_products.jsonl"))
PRODUCTS_PATH = _env_path("REVIEWQA_PRODUCTS", str(PROJECT_ROOT / "data" / "products.json"))

ARTIFACT_DIR = _env_path("REVIEWQA_ARTIFACTS", str(PROJECT_ROOT / "artifacts"))

# --- subset construction ----------------------------------------------------
MIN_REVIEWS_PER_PRODUCT = int(os.environ.get("REVIEWQA_MIN_REVIEWS", 50))
MAX_REVIEWS_PER_PRODUCT = int(os.environ.get("REVIEWQA_MAX_REVIEWS", 400))
N_PRODUCTS = int(os.environ.get("REVIEWQA_N_PRODUCTS", 60))
MIN_REVIEW_CHARS = 40

# --- retrieval --------------------------------------------------------------
EMBED_MODEL = os.environ.get("REVIEWQA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(os.environ.get("REVIEWQA_TOP_K", 6))
# Evidence is extracted from a wider pool than is shown to the LLM: span
# extraction is cheap and precision-limited, so a larger pool raises
# recall, while the LLM context stays small enough for a 0.5B model.
EVIDENCE_K = int(os.environ.get("REVIEWQA_EVIDENCE_K", 12))
CANDIDATE_K = int(os.environ.get("REVIEWQA_CANDIDATE_K", 30))
RRF_K = int(os.environ.get("REVIEWQA_RRF_K", 60))
# Answers cite at most this many reviews, in relevance order. A shopper
# cannot check fourteen citations, and an uncapped list makes citation
# precision measure verbosity rather than correctness.
MAX_CITATIONS = int(os.environ.get("REVIEWQA_MAX_CITATIONS", 5))
BM25_K1 = 1.5
BM25_B = 0.75

# --- generation -------------------------------------------------------------
LLM_MODEL = os.environ.get("REVIEWQA_LLM", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_NEW_TOKENS = int(os.environ.get("REVIEWQA_MAX_NEW_TOKENS", 96))
SEED = int(os.environ.get("REVIEWQA_SEED", 20250822))


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = TOP_K
    evidence_k: int = EVIDENCE_K
    candidate_k: int = CANDIDATE_K
    rrf_k: int = RRF_K
    use_dense: bool = True
    use_sparse: bool = True


DEFAULT_RETRIEVAL = RetrievalConfig()
