"""Attribute detection and evidence extraction.

Evidence is what makes an answer citable: every span carries the id of the
review it came from, plus the character offsets so the UI can highlight it.

The original `evidence.py` returned a bare regex pattern string with no link
back to a source review, which is why the answers could not be cited.

Polarity matters too. "not easy to clean" and "easy to clean" both matched
the same pattern before, so an answer could assert the opposite of what a
reviewer said while still being counted as grounded.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from review_qa.data import Review

Polarity = str  # "positive" | "negative" | "neutral"

NEGATORS = re.compile(
    r"\b(not|n't|never|hardly|barely|isn't|wasn't|doesn't|didn't|won't|no)\b"
)


@dataclass(frozen=True)
class AttributePattern:
    regex: str
    polarity: Polarity = "neutral"


@dataclass(frozen=True)
class Attribute:
    key: str
    display: str
    question_cues: Tuple[str, ...]
    patterns: Tuple[AttributePattern, ...]

    @property
    def fallback(self) -> str:
        return f"The reviews don't say enough about {self.display} to answer that."


def _p(rx: str, pol: Polarity = "neutral") -> AttributePattern:
    return AttributePattern(rx, pol)


ATTRIBUTES: Tuple[Attribute, ...] = (
    Attribute(
        key="size",
        display="size",
        question_cues=("size", "big", "small", "large", "compact", "fit", "dimensions",
                       "small kitchen", "counter space", "space", "bulky", "footprint"),
        patterns=(
            _p(r"\btoo (?:big|large|bulky)\b", "negative"),
            _p(r"\btakes? up (?:a lot of |too much )?(?:counter |cupboard )?space\b", "negative"),
            _p(r"\bdoesn't fit\b", "negative"),
            _p(r"\bbulky\b", "negative"),
            _p(r"\btoo small\b", "negative"),
            _p(r"\b(?:perfect|great|good|right) size\b", "positive"),
            _p(r"\bcompact\b", "positive"),
            _p(r"\bfits? (?:perfectly|nicely|well|easily)\b", "positive"),
            _p(r"\bsmall kitchen\b", "neutral"),
            # Bare dimension statements. Anchored to a subject pronoun so that
            # "for a small child" (about the user) does not match while
            # "it is small" (about the product) does.
            # Pronoun subject: "it is small", "it's a bit too big", "they're huge"
            _p(r"\b(?:it|this|that|they)(?:'s|'re| is| was| are| were| seems?|"
               r" seemed| feels?| felt)\s+(?:a |an )?"
               r"(?:very |really |quite |too |a bit |a little |kinda |kind of |"
               r"pretty |so |super |extremely )*"
               r"(?:small|big|large|tiny|huge|compact|bulky)\b", "neutral"),
            # Noun subject: "this hamper is small", "the unit is bulky"
            _p(r"\b(?:this|that|the)\s+\w+\s+(?:is|was|seems|feels)\s+(?:a |an )?"
               r"(?:very |really |quite |too |a bit |a little |pretty |so |super )*"
               r"(?:small|big|large|tiny|huge|compact|bulky)\b", "neutral"),
            _p(r"\b(?:smaller|bigger|larger) than (?:i |we |the )?"
               r"(?:thought|expected|average|it (?:looks|looked|appears))\b", "neutral"),
            _p(r"\bruns (?:small|large|big)\b", "neutral"),
            _p(r"\bcounter ?(?:top)? space\b", "neutral"),
            _p(r"\bspace[- ]saving\b", "positive"),
            _p(r"\bsize\b", "neutral"),
        ),
    ),
    Attribute(
        key="durability",
        display="durability",
        question_cues=("durable", "durability", "last", "break", "broke", "sturdy", "flimsy"),
        patterns=(
            _p(r"\bdurable\b", "positive"),
            _p(r"\bwell[- ]made\b", "positive"),
            _p(r"\bheld up\b", "positive"),
            _p(r"\blast(?:s|ed|ing)? (?:for )?(?:a )?(?:long|years|months)\b", "positive"),
            _p(r"\bbroke\b", "negative"),
            _p(r"\bbroken\b", "negative"),
            _p(r"\bcracked\b", "negative"),
            _p(r"\bfell apart\b", "negative"),
            _p(r"\bflimsy\b", "negative"),
            _p(r"\bstopped working\b", "negative"),
        ),
    ),
    Attribute(
        key="cleaning",
        display="how easy it is to clean",
        question_cues=("clean", "cleaning", "wash", "dishwasher", "stain"),
        patterns=(
            _p(r"\beasy to clean\b", "positive"),
            _p(r"\bdishwasher[- ]safe\b", "positive"),
            _p(r"\bwipes? (?:off|clean|down)\b", "positive"),
            _p(r"\bhard to clean\b", "negative"),
            _p(r"\bdifficult to clean\b", "negative"),
            _p(r"\bstains?\b", "negative"),
            _p(r"\bclean(?:s|ing|ed)?\b", "neutral"),
        ),
    ),
    Attribute(
        key="material",
        display="material quality",
        question_cues=("material", "quality", "plastic", "metal", "steel", "wood", "cheap"),
        patterns=(
            _p(r"\bsolid\b", "positive"),
            _p(r"\bheavy[- ]duty\b", "positive"),
            _p(r"\bstainless steel\b", "neutral"),
            _p(r"\bhigh quality\b", "positive"),
            _p(r"\bcheap(?:ly)?(?: made| plastic)?\b", "negative"),
            _p(r"\bthin\b", "negative"),
            _p(r"\bflimsy plastic\b", "negative"),
            _p(r"\bmaterial\b", "neutral"),
        ),
    ),
    Attribute(
        key="stability",
        display="stability",
        question_cues=("stable", "stability", "wobble", "tip", "steady", "slip"),
        patterns=(
            _p(r"\bsturdy\b", "positive"),
            _p(r"\bstable\b", "positive"),
            _p(r"\bdoesn't (?:wobble|slide|move|tip)\b", "positive"),
            _p(r"\bwobbl(?:e|es|y|ing)\b", "negative"),
            _p(r"\btips? over\b", "negative"),
            _p(r"\bslides? around\b", "negative"),
        ),
    ),
    Attribute(
        key="value",
        display="value for money",
        question_cues=("worth", "price", "value", "cheap", "expensive", "money"),
        patterns=(
            _p(r"\bworth (?:the|every) (?:price|penny|cent)\b", "positive"),
            _p(r"\bgood (?:value|price|deal)\b", "positive"),
            _p(r"\bgreat (?:value|price|deal)\b", "positive"),
            _p(r"\bfor the price\b", "neutral"),
            _p(r"\boverpriced\b", "negative"),
            _p(r"\bnot worth\b", "negative"),
            _p(r"\btoo expensive\b", "negative"),
        ),
    ),
    Attribute(
        key="ease_of_use",
        display="ease of use",
        question_cues=("easy to use", "comfortable", "comfort", "handle", "grip", "simple"),
        patterns=(
            _p(r"\beasy to use\b", "positive"),
            _p(r"\bcomfortable\b", "positive"),
            _p(r"\bcomfy\b", "positive"),
            _p(r"\bhard to use\b", "negative"),
            _p(r"\bawkward\b", "negative"),
            _p(r"\buncomfortable\b", "negative"),
        ),
    ),
    Attribute(
        key="noise",
        display="how loud it is",
        question_cues=("loud", "noise", "noisy", "quiet"),
        patterns=(
            _p(r"\bquiet\b", "positive"),
            _p(r"\bnot (?:too )?loud\b", "positive"),
            _p(r"\bloud\b", "negative"),
            _p(r"\bnoisy\b", "negative"),
        ),
    ),
    Attribute(
        key="accuracy",
        display="whether it matches the description",
        question_cues=("described", "description", "picture", "advertised", "expected"),
        patterns=(
            _p(r"\bas (?:described|advertised|pictured)\b", "positive"),
            _p(r"\bmatches the (?:description|picture)\b", "positive"),
            _p(r"\bnot as (?:described|advertised|pictured)\b", "negative"),
            _p(r"\bmisleading\b", "negative"),
        ),
    ),
)

BY_KEY: Dict[str, Attribute] = {a.key: a for a in ATTRIBUTES}

_COMPILED: Dict[str, Tuple[Tuple[re.Pattern, Polarity], ...]] = {
    a.key: tuple((re.compile(p.regex, re.IGNORECASE), p.polarity) for p in a.patterns)
    for a in ATTRIBUTES
}


@dataclass(frozen=True)
class EvidenceSpan:
    review_id: str
    attribute: str
    text: str            # the matched phrase
    quote: str           # the surrounding sentence, for display
    start: int
    end: int
    polarity: Polarity
    rating: Optional[float] = None


def detect_attributes(question: str, max_attributes: int = 2) -> List[str]:
    """Return the attribute keys a question is asking about.

    Multi-label on purpose: 'is this good for small kitchens?' is really a
    size question with a storage/footprint angle, and the original
    single-key keyword lookup returned None for it entirely.
    """
    q = question.lower()
    scored: List[Tuple[int, int, str]] = []
    for attr in ATTRIBUTES:
        hits = 0
        specificity = 0
        for cue in attr.question_cues:
            if re.search(rf"\b{re.escape(cue)}\b", q):
                hits += 1
                specificity = max(specificity, len(cue))
        if hits:
            scored.append((hits, specificity, attr.key))
    scored.sort(reverse=True)
    return [key for _, _, key in scored[:max_attributes]]


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("!", 0, start),
               text.rfind("?", 0, start), text.rfind("\n", 0, start))
    right_candidates = [p for p in (text.find(".", end), text.find("!", end),
                                    text.find("?", end), text.find("\n", end)) if p != -1]
    right = min(right_candidates) + 1 if right_candidates else len(text)
    return text[left + 1: right].strip()


def _apply_negation(text: str, start: int, polarity: Polarity) -> Polarity:
    """Flip polarity when the match is directly negated."""
    window = text[max(0, start - 28): start].lower()
    if NEGATORS.search(window):
        if polarity == "positive":
            return "negative"
        if polarity == "negative":
            return "positive"
    return polarity


_SMART = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})


def normalise_for_match(text: str) -> str:
    """Map curly punctuation to ASCII for pattern matching.

    Amazon review text is full of U+2019 ("It\u2019s small"), which would not
    match a pattern written with a straight apostrophe. Every replacement is
    one character for one character, so offsets into the returned string are
    valid offsets into the original.
    """
    return text.translate(_SMART)


def extract_spans(review: Review, attribute_key: str) -> List[EvidenceSpan]:
    compiled = _COMPILED.get(attribute_key, ())
    display_text = review.full_text
    text = normalise_for_match(display_text)
    spans: List[EvidenceSpan] = []
    claimed: List[Tuple[int, int]] = []
    for rx, polarity in compiled:
        for m in rx.finditer(text):
            if any(s <= m.start() < e for s, e in claimed):
                continue  # a more specific pattern already covered this span
            claimed.append((m.start(), m.end()))
            spans.append(EvidenceSpan(
                review_id=review.review_id,
                attribute=attribute_key,
                # Slice the ORIGINAL text so the stored phrase keeps the
                # review's own punctuation; offsets are shared because
                # normalisation is one character for one.
                text=display_text[m.start():m.end()],
                quote=_sentence_around(display_text, m.start(), m.end()),
                start=m.start(),
                end=m.end(),
                polarity=_apply_negation(text, m.start(), polarity),
                rating=review.rating,
            ))
    return spans


def collect_evidence(reviews: Sequence[Review], attribute_keys: Sequence[str]) -> List[EvidenceSpan]:
    out: List[EvidenceSpan] = []
    for review in reviews:
        for key in attribute_keys:
            out.extend(extract_spans(review, key))
    return out


def summarise_polarity(spans: Sequence[EvidenceSpan]) -> Dict[str, object]:
    """Aggregate the sentiment of the evidence so an answer can say
    'most reviewers' rather than quoting one person."""
    informative = [s for s in spans if s.polarity in ("positive", "negative")]
    neutral = [s for s in spans if s.polarity == "neutral"]
    counts = Counter(s.polarity for s in informative)
    pos, neg = counts.get("positive", 0), counts.get("negative", 0)
    total = pos + neg
    if total == 0:
        verdict = "unclear"
    elif pos >= 3 * max(neg, 1) or (neg == 0 and pos > 0):
        verdict = "mostly_positive"
    elif neg >= 3 * max(pos, 1) or (pos == 0 and neg > 0):
        verdict = "mostly_negative"
    else:
        verdict = "mixed"
    return {
        "verdict": verdict,
        "positive": pos,
        "negative": neg,
        "n_reviews": len({s.review_id for s in informative}),
        "spans": informative,
        "neutral_spans": neutral,
        "n_neutral_reviews": len({s.review_id for s in neutral}),
    }
