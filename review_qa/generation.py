"""Answer generation: five strategies behind one interface.

The point of the ladder is that RQ1 ("does evidence control reduce
hallucination?") becomes a measured comparison between rungs rather than a
property of the implementation. Every generator returns the same Answer
object, so the evaluation harness scores them identically.

Rungs
  1. raw          -- LLM with no retrieval at all (upper bound on hallucination)
  2. rag          -- LLM + retrieved reviews, permissive prompt
  3. constrained  -- LLM + retrieved reviews + strict grounding prompt + abstention
  4. evidence     -- rule-based generation from extracted evidence spans
  5. finetuned    -- constrained prompting against a LoRA-tuned model (Step 4 of the plan)

Rung 4 is the one the original project shipped. It is a legitimate strategy,
but it is a *rule-based grounded generator*, not the LLM behaving well, and
the report must say so.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence

from review_qa import config
from review_qa import evidence as ev
from review_qa.retrieval import RetrievedReview


@dataclass
class Answer:
    text: str
    cited_review_ids: List[str] = field(default_factory=list)
    abstained: bool = False
    strategy: str = "unknown"
    attributes: List[str] = field(default_factory=list)
    evidence: List[ev.EvidenceSpan] = field(default_factory=list)
    retrieved_ids: List[str] = field(default_factory=list)
    # True/False for strategies that are *shown* an evidence digest, None for
    # the rest. The flag-adherence metric needs to know whether the digest the
    # model saw was empty, which is not recoverable from the answer text.
    digest_empty: Optional[bool] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "cited_review_ids": list(self.cited_review_ids),
            "abstained": self.abstained,
            "strategy": self.strategy,
            "attributes": list(self.attributes),
            "n_evidence": len(self.evidence),
            "retrieved_ids": list(self.retrieved_ids),
            "digest_empty": self.digest_empty,
        }


# ------------------------------------------------------------------ LLM -----
class LLM(Protocol):
    def complete(self, prompt: str, max_new_tokens: int = config.MAX_NEW_TOKENS) -> str: ...


class QwenLLM:
    """Transformers-backed chat model. Uses the chat template rather than
    raw string concatenation -- the original code fed a bare prompt to an
    Instruct model and then recovered the answer with
    `decode(...).split("\\n")[-1]`, which silently returns the last line of
    the *echoed prompt* whenever the model emits nothing."""

    def __init__(self, model_name: str = config.LLM_MODEL, adapter_path: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        # Recorded so the front end can state exactly what is loaded. A demo
        # claiming local inference should be able to show which weights are
        # running rather than assert it.
        self.model_name = model_name
        self.adapter_path = adapter_path
        if adapter_path:
            from peft import PeftModel  # noqa: WPS433
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def complete(self, prompt: str, max_new_tokens: int = config.MAX_NEW_TOKENS) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Decode only the newly generated tokens, never the echoed prompt.
        generated = out[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


class ScriptedLLM:
    """Deterministic stand-in used by the tests and by offline runs."""

    def __init__(self, responses: Optional[Sequence[str]] = None, default: str = ""):
        self.responses = list(responses or [])
        self.default = default
        self.calls: List[str] = []

    def complete(self, prompt: str, max_new_tokens: int = config.MAX_NEW_TOKENS) -> str:
        self.calls.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return self.default


# ------------------------------------------------------------- prompting ----
def format_context(retrieved: Sequence[RetrievedReview]) -> str:
    lines = []
    for r in retrieved:
        stars = f"{r.review.rating:.0f}/5" if r.review.rating else "unrated"
        lines.append(f"[R{r.rank}] ({stars}) {r.review.snippet(400)}")
    return "\n".join(lines)


def format_evidence_digest(spans: Sequence[ev.EvidenceSpan],
                           retrieved: Sequence[RetrievedReview]) -> str:
    """Render extracted spans as prompt lines the model can cite back.

    Every line carries the rank tag of the review it came from, so a span the
    model uses is a citation the harness can resolve. Spans whose review is not
    in the context window are dropped rather than shown untagged: quoting the
    model evidence it cannot cite is exactly the unverifiable-quotation defect
    the evaluation caught in the template generator.
    """
    rank_of = {r.review_id: r.rank for r in retrieved}
    lines: List[str] = []
    for s in spans:
        rank = rank_of.get(s.review_id)
        if rank is None:
            continue
        quote = s.quote.strip()
        if len(quote) > 140:
            quote = quote[:139].rstrip() + "\u2026"
        lines.append(f"[R{rank}] ({s.polarity}) \u201c{quote}\u201d")
    return "\n".join(lines) if lines else "(none)"


CONSTRAINED_PROMPT = """You are answering a shopper's question about one product, using only real customer reviews.

Question: {question}

Reviews:
{context}

Rules:
- Use only what the reviews above state. Do not use outside knowledge.
- Cite the reviews you used by their tag, e.g. [R2].
- If the reviews do not address the question, reply exactly: NOT_ENOUGH_INFO
- Answer in at most two sentences.

Answer:"""

RAG_PROMPT = """Answer the shopper's question about this product using the customer reviews below.

Question: {question}

Reviews:
{context}

Answer:"""

RAW_PROMPT = """Answer this shopper's question about a home and kitchen product in at most two sentences.

Question: {question}

Answer:"""

EVIDENCE_CONDITIONED_PROMPT = """You are answering a shopper's question about one product, using only real customer reviews.

Question: {question}

Reviews:
{context}

Extracted evidence for {display} ({n_spans} phrase(s) across {n_reviews} review(s)):
{digest}

Rules:
- The evidence list above is what an automatic extractor found. It can be empty, and it can be wrong: a phrase sometimes matches the wording of the question while being about something else. Judge whether each item genuinely bears on the question.
- Answer only from evidence you judge genuinely relevant, and cite those reviews by their tag, e.g. [R2].
- If the list is empty, or nothing in it genuinely bears on the question, reply exactly: {fallback}
- Answer in at most two sentences.

Answer:"""

ABSTAIN_TOKEN = "NOT_ENOUGH_INFO"
_CITE_RE = re.compile(r"\[R(\d+)\]")


def _fallback_for(attributes: Sequence[str]) -> str:
    """The refusal sentence the prompt asks for and the training data supervises.

    Run 3 supervised the literal NOT_ENOUGH_INFO token because that is what the
    constrained prompt demanded, and scored worse than run 1, which supervised
    prose. The plausible reason is that the token is semantically empty while
    the prose names the attribute that triggered the refusal. This rung keeps
    the prose *and* makes it the contract, so target and instruction agree
    without discarding the signal.
    """
    if attributes and attributes[0] in ev.BY_KEY:
        return ev.BY_KEY[attributes[0]].fallback
    return "The reviews don't say enough to answer that."


def looks_like_abstention(text: str) -> bool:
    """Recognise a refusal however it is worded.

    The prompt asks for the literal token, but a fine-tuned model may have been
    supervised on the natural-language fallback instead. Detecting only the
    token scores a correctly-abstaining model as though it had answered, which
    inverts the overclaim metric. Accept both.
    """
    t = (text or "").strip().lower()
    if not t:
        return True
    if ABSTAIN_TOKEN.lower() in t:
        return True
    if t.startswith("the reviews don't say enough") or \
       t.startswith("the reviews do not say enough"):
        return True
    return any(t == a.fallback.lower() for a in ev.ATTRIBUTES)


def _resolve_citations(text: str, retrieved: Sequence[RetrievedReview]) -> List[str]:
    by_rank = {r.rank: r.review.review_id for r in retrieved}
    ids: List[str] = []
    for m in _CITE_RE.finditer(text):
        rid = by_rank.get(int(m.group(1)))
        if rid and rid not in ids:
            ids.append(rid)
    return ids


# ------------------------------------------------------------ generators ----
class Generator(Protocol):
    name: str

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer: ...


@dataclass
class RawLLMGenerator:
    llm: LLM
    name: str = "raw"
    context_k: int = config.TOP_K

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer:
        text = self.llm.complete(RAW_PROMPT.format(question=question))
        return Answer(text=text.strip(), strategy=self.name,
                      retrieved_ids=[r.review_id for r in retrieved])


@dataclass
class RAGGenerator:
    llm: LLM
    name: str = "rag"
    context_k: int = config.TOP_K

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer:
        retrieved = list(retrieved)[: self.context_k]
        text = self.llm.complete(
            RAG_PROMPT.format(question=question, context=format_context(retrieved))
        )
        return Answer(text=text.strip(), strategy=self.name,
                      cited_review_ids=_resolve_citations(text, retrieved),
                      retrieved_ids=[r.review_id for r in retrieved])


@dataclass
class ConstrainedRAGGenerator:
    llm: LLM
    name: str = "constrained"
    context_k: int = config.TOP_K

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer:
        retrieved = list(retrieved)[: self.context_k]
        attrs = ev.detect_attributes(question)
        raw = self.llm.complete(
            CONSTRAINED_PROMPT.format(question=question, context=format_context(retrieved))
        ).strip()
        retrieved_ids = [r.review_id for r in retrieved]
        if looks_like_abstention(raw):
            display = ev.BY_KEY[attrs[0]].fallback if attrs else \
                "The reviews don't say enough to answer that."
            return Answer(text=display, abstained=True, strategy=self.name,
                          attributes=attrs, retrieved_ids=retrieved_ids)
        return Answer(text=raw, strategy=self.name, attributes=attrs,
                      cited_review_ids=_resolve_citations(raw, retrieved),
                      retrieved_ids=retrieved_ids)


@dataclass
class EvidenceTemplateGenerator:
    """Rule-based grounded generation.

    Honest description for the write-up: this does not use a language model
    to produce the answer. It detects the attribute, extracts matching spans
    from the retrieved reviews, aggregates their polarity, and fills a
    template. Hallucination is near-zero by construction, which is a design
    property, not an experimental finding -- but unlike the original
    NATURAL_MAP it keeps the source review ids, so every claim is citable and
    checkable.
    """
    name: str = "evidence"
    min_reviews: int = 1
    max_citations: int = config.MAX_CITATIONS

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer:
        attrs = ev.detect_attributes(question)
        retrieved_ids = [r.review_id for r in retrieved]
        if not attrs:
            return Answer(text="I can only answer questions about specific product "
                               "attributes such as size, durability or cleaning.",
                          abstained=True, strategy=self.name, retrieved_ids=retrieved_ids)

        reviews = [r.review for r in retrieved]
        spans = ev.collect_evidence(reviews, attrs)
        summary = ev.summarise_polarity(spans)
        informative: List[ev.EvidenceSpan] = summary["spans"]  # type: ignore[assignment]

        display = ev.BY_KEY[attrs[0]].display
        neutral: List[ev.EvidenceSpan] = summary["neutral_spans"]  # type: ignore[assignment]

        if not informative or summary["n_reviews"] < self.min_reviews:
            # No clearly positive or negative evidence. If reviewers discuss the
            # attribute without a clear verdict, report that and cite them —
            # surfacing evidence is not the same as asserting a conclusion, and
            # abstaining here would discard information the shopper can use.
            if neutral:
                # Cite first, then quote only from what was cited. Quoting a
                # review the answer does not cite is unverifiable for the
                # reader, even when the quotation itself is accurate.
                cited = self._cite(neutral, retrieved)
                quote = self._best_quote(
                    [s for s in neutral if s.review_id in set(cited)], "unclear")
                n_neu = summary["n_neutral_reviews"]
                text = (f"{n_neu} review{'s' if n_neu != 1 else ''} mention "
                        f"{display} without clearly saying whether it is good or bad. "
                        f"One reviewer says: \u201c{quote}\u201d")
                return Answer(text=text, cited_review_ids=cited, strategy=self.name,
                              attributes=attrs, evidence=neutral,
                              retrieved_ids=retrieved_ids)
            return Answer(text=ev.BY_KEY[attrs[0]].fallback, abstained=True,
                          strategy=self.name, attributes=attrs,
                          evidence=list(spans), retrieved_ids=retrieved_ids)

        pos, neg = summary["positive"], summary["negative"]
        n = summary["n_reviews"]
        verdict = summary["verdict"]
        cited = self._cite(informative, retrieved)
        # Same rule as above: the quote must come from a cited review.
        quote = self._best_quote(
            [s for s in informative if s.review_id in set(cited)], verdict)

        if verdict == "mostly_positive":
            lead = f"Reviewers are positive about {display}"
        elif verdict == "mostly_negative":
            lead = f"Reviewers raise problems with {display}"
        else:
            lead = f"Reviewers are split on {display}"
        counts = f"({pos} positive, {neg} negative mention{'s' if pos + neg != 1 else ''} "
        counts += f"across {n} review{'s' if n != 1 else ''})"
        text = f"{lead} {counts}. One reviewer says: “{quote}”"

        return Answer(text=text, cited_review_ids=cited, strategy=self.name,
                      attributes=attrs, evidence=informative, retrieved_ids=retrieved_ids)

    def _cite(self, spans, retrieved) -> List[str]:
        """Cite in retrieval-relevance order, capped. Rank is the system's own
        relevance estimate, so this cites its most confident support first."""
        rank_of = {r.review_id: r.rank for r in retrieved}
        seen: List[str] = []
        for rid in sorted({s.review_id for s in spans},
                          key=lambda r: rank_of.get(r, 10 ** 6)):
            seen.append(rid)
        return seen[: self.max_citations]

    @staticmethod
    def _best_quote(spans: Sequence[ev.EvidenceSpan], verdict: str) -> str:
        target = {"mostly_positive": "positive", "mostly_negative": "negative"}.get(verdict)
        pool = [s for s in spans if s.polarity == target] or list(spans)
        best = min(pool, key=lambda s: abs(len(s.quote) - 110))
        q = best.quote.strip()
        return q if len(q) <= 200 else q[:199].rstrip() + "…"


@dataclass
class EvidenceConditionedGenerator:
    """Rung 6 — constrained prompting with the evidence made observable.

    Runs 1-3 supervised abstention as a *rate*: the model was shown reviews and
    trained on refusals, but the test that decided those refusals (did a pattern
    match a span?) is not recoverable from the prompt, so no amount of
    supervision could teach the decision itself — only how often to make it.

    This strategy puts the quantity in the prompt. The extracted spans, their
    polarity and their rank tags are shown alongside the reviews, and the model
    is asked to judge relevance rather than to guess a rate. The judgement is
    real work, not a pass-through: the extractor is lexical, so it hands over
    keyword mirages ("run around her room" for a question about noise) that the
    template generator has no way to reject and this rung does.

    Deliberately matched to `constrained`: same context window, same reviews,
    same abstention contract. The digest is the only difference, so the
    comparison isolates it.
    """
    llm: LLM
    name: str = "evidence_flag"
    context_k: int = config.TOP_K
    max_digest_spans: int = 8

    def _digest_inputs(self, question: str, retrieved: Sequence[RetrievedReview]):
        attrs = ev.detect_attributes(question)
        reviews = [r.review for r in retrieved]
        spans = ev.collect_evidence(reviews, attrs) if attrs else []
        summary = ev.summarise_polarity(spans)
        # Informative spans first: if the digest has to be truncated, a span
        # carrying a verdict is worth more to the decision than a neutral one.
        ordered = list(summary["spans"]) + list(summary["neutral_spans"])
        return attrs, ordered[: self.max_digest_spans]

    def build_prompt(self, question: str, retrieved: Sequence[RetrievedReview]) -> str:
        # Truncate here as well as in answer(): make_finetune_data.py calls this
        # directly, and a training prompt built over a wider pool than the one
        # the model sees at inference would silently teach it to cite tags that
        # will not exist.
        retrieved = list(retrieved)[: self.context_k]
        attrs, shown = self._digest_inputs(question, retrieved)
        display = ev.BY_KEY[attrs[0]].display if attrs else "this question"
        return EVIDENCE_CONDITIONED_PROMPT.format(
            question=question,
            context=format_context(retrieved),
            display=display,
            n_spans=len(shown),
            n_reviews=len({s.review_id for s in shown}),
            digest=format_evidence_digest(shown, retrieved),
            fallback=_fallback_for(attrs),
        )

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer:
        retrieved = list(retrieved)[: self.context_k]
        retrieved_ids = [r.review_id for r in retrieved]
        attrs, shown = self._digest_inputs(question, retrieved)
        raw = self.llm.complete(self.build_prompt(question, retrieved)).strip()

        if looks_like_abstention(raw):
            return Answer(text=_fallback_for(attrs), abstained=True, strategy=self.name,
                          attributes=attrs, evidence=list(shown),
                          retrieved_ids=retrieved_ids, digest_empty=not shown)
        return Answer(text=raw, strategy=self.name, attributes=attrs,
                      cited_review_ids=_resolve_citations(raw, retrieved),
                      evidence=list(shown), retrieved_ids=retrieved_ids,
                      digest_empty=not shown)


@dataclass
class FlagCopyBaseline:
    """The ceiling for a model that only copies the evidence flag.

    The digest is empty exactly when the template generator finds no spans, so a
    model that abstains if and only if the digest is empty, and otherwise repeats
    what the evidence supports, cannot do better than the template restricted to
    the same context window the LLM sees. Running that explicitly turns an
    argument into a measured row: any improvement rung 6 shows over this line
    came from judging the evidence, and any shortfall from failing to.

    Uses no language model, so it costs nothing to report alongside every run.
    """
    name: str = "flag_copy"
    context_k: int = config.TOP_K

    def answer(self, question: str, retrieved: Sequence[RetrievedReview]) -> Answer:
        retrieved = list(retrieved)[: self.context_k]
        inner = EvidenceTemplateGenerator().answer(question, retrieved)
        inner.strategy = self.name
        inner.digest_empty = not inner.evidence
        return inner


def build_generators(llm: Optional[LLM] = None) -> Dict[str, Generator]:
    gens: Dict[str, Generator] = {
        "evidence": EvidenceTemplateGenerator(),
        "flag_copy": FlagCopyBaseline(),
    }
    if llm is not None:
        gens.update({
            "raw": RawLLMGenerator(llm),
            "rag": RAGGenerator(llm),
            "constrained": ConstrainedRAGGenerator(llm),
            "evidence_flag": EvidenceConditionedGenerator(llm),
        })
    return gens
