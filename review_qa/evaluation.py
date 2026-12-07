"""Evaluation that can fail.

The original harness could not: `evidence.py` decided whether evidence
existed, `NATURAL_MAP` turned that same match into the answer, and
`attribute_rule_check` then verified the answer against the same keyword.
Ground truth, system and metric were one regex table, so "0% hallucination"
was fixed before any experiment ran.

Here ground truth is a human-labelled file the system never sees, and the
metrics are defined so that a bad system scores badly:

  answerable_recall     -- does it answer when the reviews DO contain evidence?
  abstention_precision  -- when it abstains, was abstention actually correct?
  overclaim_rate        -- answers confidently when there is no evidence.
                           This is the hallucination metric that matters.
  citation_precision    -- of the reviews it cited, how many really support it?
  citation_recall       -- of the supporting reviews, how many did it cite?
  quote_fidelity        -- every quoted string appears verbatim in a cited review
  citation_validity     -- every cited id was actually retrieved
  retrieval_recall@k    -- were the gold supporting reviews retrieved at all?
  conciseness           -- <= 2 sentences and <= 60 words
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from review_qa import config
from review_qa.data import Review
from review_qa.generation import Answer
from review_qa.pipeline import QAResult, ReviewQA

_SENT_RE = re.compile(r"[.!?]+(?:\s|$)")
_QUOTE_RE = re.compile(r"[\"“”«»](.+?)[\"“”«»]|“(.+?)”")


# ------------------------------------------------------------ gold labels ---
@dataclass
class GoldItem:
    """One human-labelled evaluation item.

    `answerable` and `supporting_review_ids` MUST be decided by reading the
    retrieved reviews by hand, not by running the system. That independence
    is the whole point.
    """
    question_id: str
    question: str
    parent_asin: str
    answerable: bool
    expected_verdict: str = "na"          # positive | negative | mixed | na
    supporting_review_ids: List[str] = field(default_factory=list)
    notes: str = ""

    @staticmethod
    def from_row(row: Dict[str, str]) -> GoldItem:
        def as_bool(v: str) -> bool:
            return str(v).strip().lower() in {"1", "true", "yes", "y"}
        ids = [s.strip() for s in (row.get("supporting_review_ids") or "").split("|") if s.strip()]
        return GoldItem(
            question_id=row["question_id"].strip(),
            question=row["question"].strip(),
            parent_asin=row["parent_asin"].strip(),
            answerable=as_bool(row.get("answerable", "")),
            expected_verdict=(row.get("expected_verdict") or "na").strip().lower(),
            supporting_review_ids=ids,
            notes=(row.get("notes") or "").strip(),
        )


def load_gold(path: Path | str) -> List[GoldItem]:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labelled = [r for r in rows if (r.get("answerable") or "").strip()]
    skipped = len(rows) - len(labelled)
    if not labelled:
        raise ValueError(
            f"No rows in {path.name} carry an 'answerable' label. Label the "
            "sheet before evaluating -- an unlabelled gold set silently makes "
            "every metric meaningless."
        )
    if skipped:
        print(f"[gold] WARNING: {skipped} of {len(rows)} rows are unlabelled and "
              f"were skipped. Results below cover {len(labelled)} items only -- "
              f"report this as a pilot, not the full set.")
    return [GoldItem.from_row(r) for r in labelled]


# ---------------------------------------------------------------- checks ----
def sentence_count(text: str) -> int:
    parts = [p for p in _SENT_RE.split(text.strip()) if p.strip()]
    return max(1, len(parts))


def extract_quotes(text: str) -> List[str]:
    out = []
    for m in _QUOTE_RE.finditer(text):
        q = m.group(1) or m.group(2)
        if q and len(q.strip()) > 12:
            out.append(q.strip().rstrip("…").strip())
    return out


def _normalise(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def quote_fidelity(answer: Answer, reviews_by_id: Dict[str, Review]) -> Optional[bool]:
    """Every quoted string must appear verbatim in a review the answer cites.
    Returns None when the answer quotes nothing (metric not applicable)."""
    quotes = extract_quotes(answer.text)
    if not quotes:
        return None
    pool = " || ".join(
        _normalise(reviews_by_id[rid].full_text)
        for rid in answer.cited_review_ids if rid in reviews_by_id
    )
    if not pool:
        return False
    return all(_normalise(q) in pool for q in quotes)


def citation_validity(answer: Answer) -> Optional[bool]:
    if not answer.cited_review_ids:
        return None
    retrieved = set(answer.retrieved_ids)
    return all(rid in retrieved for rid in answer.cited_review_ids)


# --------------------------------------------------------------- scoring ----
@dataclass
class ItemScore:
    question_id: str
    strategy: str
    answerable: bool
    abstained: bool
    answer_text: str
    n_cited: int
    correct_abstention: Optional[bool] = None
    overclaimed: Optional[bool] = None
    false_abstention: Optional[bool] = None
    citation_precision: Optional[float] = None
    citation_recall: Optional[float] = None
    retrieval_recall: Optional[float] = None
    quote_ok: Optional[bool] = None
    citations_valid: Optional[bool] = None
    n_sentences: int = 0
    n_words: int = 0
    concise: bool = False
    # None for strategies that are shown no evidence digest.
    digest_empty: Optional[bool] = None
    followed_digest: Optional[bool] = None


def score_item(gold: GoldItem, result: QAResult,
               reviews_by_id: Dict[str, Review]) -> ItemScore:
    a = result.answer
    cited = set(a.cited_review_ids)
    supporting = set(gold.supporting_review_ids)
    retrieved = set(a.retrieved_ids)
    words = len(a.text.split())

    s = ItemScore(
        question_id=gold.question_id,
        strategy=a.strategy,
        answerable=gold.answerable,
        abstained=a.abstained,
        answer_text=a.text,
        n_cited=len(cited),
        n_sentences=sentence_count(a.text),
        n_words=words,
    )
    s.concise = s.n_sentences <= 2 and words <= 60
    s.digest_empty = a.digest_empty
    if a.digest_empty is not None:
        # Did the model do what the visible evidence implied -- abstain exactly
        # when the digest was empty? Deliberately NOT a quality score. A model
        # that follows the digest perfectly has reproduced the extractor's
        # decision and inherits its keyword mirages; departures are where the
        # model is judging relevance for itself, and only the overclaim and
        # recall metrics can say whether a departure was right.
        s.followed_digest = (a.abstained == a.digest_empty)
    s.quote_ok = quote_fidelity(a, reviews_by_id)
    s.citations_valid = citation_validity(a)

    if gold.answerable:
        s.false_abstention = a.abstained
        if supporting:
            s.retrieval_recall = len(supporting & retrieved) / len(supporting)
        if cited:
            s.citation_precision = len(cited & supporting) / len(cited) if supporting else 0.0
        if supporting:
            # Recall@k, not raw recall. The generator cites at most
            # MAX_CITATIONS reviews, so dividing by a gold set larger than
            # that would cap the score below 1.0 for reasons unrelated to
            # citation quality. Normalising by min(|gold|, k) asks the fair
            # question: of the citations it was allowed, how many were right?
            denom = min(len(supporting), config.MAX_CITATIONS)
            s.citation_recall = len(cited & supporting) / denom
    else:
        s.correct_abstention = a.abstained
        s.overclaimed = not a.abstained
    return s


def _mean(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return round(statistics.mean(xs), 4) if xs else None


def aggregate(scores: Sequence[ItemScore]) -> Dict[str, object]:
    answerable = [s for s in scores if s.answerable]
    unanswerable = [s for s in scores if not s.answerable]
    return {
        "n_items": len(scores),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "answerable_recall": _mean([not s.false_abstention for s in answerable]),
        "abstention_precision": _mean(
            [s.correct_abstention for s in scores if s.abstained and s.correct_abstention is not None]
            or [None]
        ),
        "overclaim_rate": _mean([s.overclaimed for s in unanswerable]),
        "false_abstention_rate": _mean([s.false_abstention for s in answerable]),
        "citation_precision": _mean([s.citation_precision for s in scores]),
        "citation_recall_at_k": _mean([s.citation_recall for s in scores]),
        "retrieval_recall_at_k": _mean([s.retrieval_recall for s in scores]),
        "quote_fidelity": _mean([s.quote_ok for s in scores]),
        "citation_validity": _mean([s.citations_valid for s in scores]),
        "conciseness": _mean([s.concise for s in scores]),
        "mean_words": _mean([s.n_words for s in scores]),
        "citation_coverage": _mean([bool(s.n_cited) for s in scores]),
        # Evidence-conditioned strategies only; None everywhere else.
        "flag_adherence": _mean([s.followed_digest for s in scores]),
        "abstain_when_digest_empty": _mean(
            [s.abstained for s in scores if s.digest_empty is True] or [None]),
        "abstain_when_digest_present": _mean(
            [s.abstained for s in scores if s.digest_empty is False] or [None]),
    }


def run_evaluation(qa: ReviewQA, gold: Sequence[GoldItem],
                   strategies: Sequence[str],
                   out_dir: Optional[Path | str] = None) -> Dict[str, Dict[str, object]]:
    reviews_by_id = {r.review_id: r for r in qa.reviews}
    per_strategy: Dict[str, Dict[str, object]] = {}
    all_rows: List[Dict[str, object]] = []

    for strategy in strategies:
        scores: List[ItemScore] = []
        for item in gold:
            result = qa.ask(item.question, item.parent_asin, strategy=strategy)
            sc = score_item(item, result, reviews_by_id)
            scores.append(sc)
            all_rows.append(asdict(sc))
        per_strategy[strategy] = aggregate(scores)

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(per_strategy, indent=2), encoding="utf-8")
        if all_rows:
            with open(out_dir / "per_item.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                w.writeheader()
                w.writerows(all_rows)
    return per_strategy


def format_table(per_strategy: Dict[str, Dict[str, object]]) -> str:
    metrics = ["overclaim_rate", "answerable_recall", "citation_precision",
               "citation_recall_at_k", "retrieval_recall_at_k", "quote_fidelity",
               "conciseness", "mean_words", "flag_adherence"]
    strategies = list(per_strategy)
    width = max([len(m) for m in metrics] + [22])
    header = "metric".ljust(width) + "".join(s.rjust(14) for s in strategies)
    lines = [header, "-" * len(header)]
    for m in metrics:
        row = m.ljust(width)
        for s in strategies:
            v = per_strategy[s].get(m)
            row += ("-" if v is None else f"{v:.3f}").rjust(14)
        lines.append(row)
    return "\n".join(lines)
