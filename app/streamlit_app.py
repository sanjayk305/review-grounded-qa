"""Streamlit front end: question -> retrieved reviews -> evidence -> cited answer.

The system answers a question about a
product and shows the reviews it relied on.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import streamlit as st

from review_qa import config
from review_qa import evidence as ev
from review_qa.pipeline import ReviewQA

st.set_page_config(page_title="Review-Grounded Q&A", page_icon="🍳", layout="wide")

STRATEGY_HELP = {
    "evidence": "Rule-based generation from extracted evidence spans. No LLM "
                "involved in writing the answer.",
    "constrained": "LLM with retrieved reviews, strict grounding prompt and an "
                   "explicit abstention token.",
    "rag": "LLM with retrieved reviews and a permissive prompt.",
    "raw": "LLM with no retrieval at all — the hallucination baseline.",
    "evidence_flag": "LLM with the retrieved reviews AND the extracted evidence "
                     "spans shown in the prompt, so it judges evidence it can "
                     "see rather than guessing when to refuse.",
    "flag_copy": "Control, no LLM: abstains exactly when no evidence was "
                 "extracted. The ceiling for a model that only copies the "
                 "evidence flag rather than judging it.",
}


@st.cache_resource(show_spinner="Loading reviews and building indexes…")
def load_system(subset: str, use_llm: bool, adapter: str = ""):
    """Build the pipeline. `adapter` is a LoRA directory; empty means the base
    model. It is part of the cache key, so switching adapters in the sidebar
    reloads the model rather than silently reusing the previous one."""
    llm = None
    if use_llm:
        try:
            from review_qa.generation import QwenLLM
            llm = QwenLLM(adapter_path=adapter or None)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not load the language model ({exc.__class__.__name__}: "
                       f"{exc}). Falling back to the rule-based generator.")
    return ReviewQA(subset_path=subset, llm=llm)


def describe_runtime(qa) -> str:
    """One line naming the model, adapter and device actually in use."""
    llm = getattr(qa.generators.get("constrained"), "llm", None)
    if llm is None:
        return "No language model loaded — rule-based generation only."
    device = getattr(getattr(llm, "model", None), "device", "cpu")
    name = getattr(llm, "model_name", config.LLM_MODEL)
    peft = getattr(llm, "adapter_path", None)
    tail = f" + LoRA adapter `{peft}`" if peft else " (base model, no adapter)"
    return f"Running `{name}`{tail} locally on **{device}**."


def highlight(text: str, spans) -> str:
    """Mark evidence spans inside a review so the grounding is visible."""
    marks = sorted(((s.start, s.end) for s in spans), key=lambda x: x[0])
    merged = []
    for start, end in marks:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    out, cursor = [], 0
    for start, end in merged:
        out.append(html.escape(text[cursor:start]))
        out.append(f"<mark>{html.escape(text[start:end])}</mark>")
        cursor = end
    out.append(html.escape(text[cursor:]))
    rendered = "".join(out)
    # Amazon review bodies carry literal <br /> tags. Escaping them is correct --
    # never inject reviewer text as markup -- but it leaves "<br />" sitting in
    # the middle of a sentence. Substituting after escaping keeps the span
    # offsets valid, because the replacement happens on the finished HTML rather
    # than on the text the offsets index into.
    return re.sub(r"&lt;\s*br\s*/?\s*&gt;", "<br>", rendered)


st.title("Review-Grounded Product Q&A")
st.caption("Answers come only from customer reviews, and every answer shows the "
           "reviews it used. If the reviews don't address the question, the system "
           "says so rather than guessing.")

with st.sidebar:
    st.header("Settings")
    subset = st.text_input("Review subset", str(config.SUBSET_PATH))
    use_llm = st.toggle("Use language model", value=False,
                        help="Off = rule-based evidence generator (no model download). "
                             "Turn this ON to run Qwen2.5-0.5B locally.")
    adapter = ""
    if use_llm:
        adapter = st.text_input(
            "LoRA adapter (optional)", value="",
            help="Path to a trained adapter directory, e.g. artifacts/lora-run4a. "
                 "Leave empty to run the base model. Changing this reloads the model.")
        adapter = adapter.strip()
        if adapter and not Path(adapter).exists():
            st.warning(f"No adapter directory at `{adapter}` — using the base model.")
            adapter = ""
    # This is the evidence pool, which must default to EVIDENCE_K so the demo
    # behaves identically to the evaluation. LLM strategies internally use only
    # the first TOP_K of this pool as context.
    top_k = st.slider("Reviews retrieved (evidence pool)", 4, 24, config.EVIDENCE_K,
                      help=f"Evaluation ran at {config.EVIDENCE_K}. "
                           f"LLM strategies see the top {config.TOP_K} of these.")

if not Path(subset).exists():
    st.error(f"No review file at `{subset}`. Run `python scripts/build_subset.py` first (see data/README.md).")
    st.stop()

qa = load_system(subset, use_llm, adapter)
st.caption(describe_runtime(qa))
products = qa.list_products()

col_a, col_b = st.columns([2, 3])
with col_a:
    product = st.selectbox(
        "Product", products,
        format_func=lambda p: f"{p.label[:70]} — {p.n_reviews} reviews"
        + (f", {p.mean_rating}★" if p.mean_rating else ""),
    )
with col_b:
    strategies = list(qa.generators)
    strategy = st.selectbox("Answer strategy", strategies,
                            index=strategies.index(qa.default_strategy),
                            help="Compare rungs of the generation ladder.")
st.caption(STRATEGY_HELP.get(strategy, ""))

question = st.text_input("Your question",
                         value="Is this good for a small kitchen?")

if st.button("Ask", type="primary") and question.strip():
    result = qa.ask(question, product.parent_asin, strategy=strategy, top_k=top_k)
    ans = result.answer

    if ans.abstained:
        st.info(ans.text)
    else:
        st.success(ans.text)

    detected = ans.attributes or ev.detect_attributes(question)
    if detected:
        st.caption("Detected attribute(s): "
                   + ", ".join(ev.BY_KEY[a].display for a in detected if a in ev.BY_KEY))

    cited_ids = set(ans.cited_review_ids)
    spans_by_review = {}
    for s in ans.evidence:
        spans_by_review.setdefault(s.review_id, []).append(s)

    st.subheader(f"Reviews used ({len(cited_ids)} cited of {len(result.retrieved)} retrieved)")
    for r in result.retrieved:
        is_cited = r.review_id in cited_ids
        stars = f"{r.review.rating:.0f}★" if r.review.rating else "—"
        label = ("✅ cited" if is_cited else "retrieved")
        with st.expander(
            f"[R{r.rank}] {label} · {stars} · {r.review.title[:60] or r.review_id}",
            expanded=is_cited,
        ):
            spans = spans_by_review.get(r.review_id, [])
            st.markdown(highlight(r.review.full_text, spans), unsafe_allow_html=True)
            meta = [f"`{r.review_id}`", f"RRF {r.rrf_score:.4f}"]
            if r.bm25_rank:
                meta.append(f"BM25 #{r.bm25_rank}")
            if r.dense_rank:
                meta.append(f"dense #{r.dense_rank}")
            if spans:
                meta.append(", ".join(f"{s.polarity}: “{s.text}”" for s in spans[:3]))
            st.caption(" · ".join(meta))
