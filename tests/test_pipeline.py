"""Tests. The critical ones are at the bottom: they deliberately break the
system and assert that the evaluation notices. A harness that scores a
broken system well is worse than no harness."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))  # some tests inspect the data-generation scripts

from review_qa import evidence as ev  # noqa: E402
from review_qa.data import Review  # noqa: E402
from review_qa.evaluation import (  # noqa: E402
    GoldItem,
    aggregate,
    extract_quotes,
    quote_fidelity,
    score_item,
    sentence_count,
)
from review_qa.generation import (  # noqa: E402
    Answer,
    ConstrainedRAGGenerator,
    EvidenceConditionedGenerator,
    EvidenceTemplateGenerator,
    FlagCopyBaseline,
    ScriptedLLM,
    _fallback_for,
    _resolve_citations,
    format_evidence_digest,
)
from review_qa.pipeline import QAResult  # noqa: E402
from review_qa.retrieval import (  # noqa: E402
    BM25,
    ProductRetriever,
    TfidfSvdEncoder,
    reciprocal_rank_fusion,
    tokenize,
)


def mk(rid: str, text: str, asin: str = "A1", rating: float = 5.0, title: str = "") -> Review:
    return Review(review_id=rid, parent_asin=asin, rating=rating, title=title, text=text)


REVIEWS = [
    mk("r1", "This blender is compact and fits perfectly on my tiny counter. "
             "Easy to clean too.", title="Great for a small kitchen"),
    mk("r2", "Way too big. It takes up a lot of counter space and I had to store it "
             "in a cupboard.", rating=2.0),
    mk("r3", "The motor stopped working after three months. Completely broken now.",
       rating=1.0),
    mk("r4", "Lovely colour, arrived quickly, and the packaging was neat.", rating=5.0),
    mk("r5", "It is not easy to clean at all, food gets stuck under the blade.",
       rating=2.0),
]


@pytest.fixture(scope="module")
def retriever() -> ProductRetriever:
    enc = TfidfSvdEncoder(n_components=8).fit([r.full_text for r in REVIEWS])
    return ProductRetriever(REVIEWS, enc)


# ------------------------------------------------------------- retrieval ----
def test_bm25_ranks_lexical_match_first():
    bm25 = BM25([tokenize(r.full_text) for r in REVIEWS])
    scores = bm25.get_scores(tokenize("counter space"))
    assert scores.argmax() == 1  # r2 is the one talking about counter space


def test_rrf_is_scale_free():
    """The old fusion added raw BM25 to 1/(distance). RRF depends only on
    ranks, so a single huge score cannot dominate."""
    fused = reciprocal_rank_fusion({"a": [7, 3, 1], "b": [3, 7, 1]}, k=60)
    assert fused[3] == fused[7]        # symmetric ranks -> equal fused score
    assert fused[3] > fused[1]


def test_retrieval_returns_records_with_ids(retriever):
    hits = retriever.search("is it easy to clean?", top_k=3)
    assert hits and all(h.review_id for h in hits)
    assert all(h.rank == i + 1 for i, h in enumerate(hits))


def test_product_scoping_excludes_other_products():
    other = [mk("x1", "Totally different product about garden hoses.", asin="B2")]
    enc = TfidfSvdEncoder(n_components=4).fit([r.full_text for r in REVIEWS + other])
    r = ProductRetriever(REVIEWS, enc)
    ids = {h.review_id for h in r.search("garden hose", top_k=5)}
    assert "x1" not in ids


# -------------------------------------------------------------- evidence ----
def test_multi_label_attribute_detection():
    assert "size" in ev.detect_attributes("Is this good for a small kitchen?")


def test_negation_flips_polarity():
    spans = ev.extract_spans(REVIEWS[4], "cleaning")  # "not easy to clean"
    easy = [s for s in spans if "easy to clean" in s.text.lower()]
    assert easy and easy[0].polarity == "negative"


def test_spans_carry_source_review_id():
    spans = ev.collect_evidence(REVIEWS, ["size"])
    assert spans and all(s.review_id in {r.review_id for r in REVIEWS} for s in spans)


# ------------------------------------------------------------ generation ----
def test_evidence_generator_cites_only_real_reviews(retriever):
    hits = retriever.search("Is this good for a small kitchen?", top_k=5)
    ans = EvidenceTemplateGenerator().answer("Is this good for a small kitchen?", hits)
    assert not ans.abstained
    assert set(ans.cited_review_ids) <= {h.review_id for h in hits}


def test_evidence_generator_abstains_without_evidence():
    enc = TfidfSvdEncoder(n_components=4).fit([REVIEWS[3].full_text])
    r = ProductRetriever([REVIEWS[3]], enc)   # only the irrelevant review
    hits = r.search("Is it noisy when running?", top_k=3)
    ans = EvidenceTemplateGenerator().answer("Is it noisy when running?", hits)
    assert ans.abstained


def test_constrained_generator_honours_abstain_token(retriever):
    hits = retriever.search("Is it noisy?", top_k=3)
    gen = ConstrainedRAGGenerator(ScriptedLLM(["NOT_ENOUGH_INFO"]))
    assert gen.answer("Is it noisy?", hits).abstained


def test_citation_tags_resolve_to_ids(retriever):
    hits = retriever.search("small kitchen", top_k=3)
    ids = _resolve_citations("Compact, per [R1] and [R3].", hits)
    assert ids == [hits[0].review_id, hits[2].review_id]


def test_hallucinated_citation_tag_is_dropped(retriever):
    hits = retriever.search("small kitchen", top_k=2)
    assert _resolve_citations("See [R9].", hits) == []


# ------------------------------------------------------------ evaluation ----
def test_sentence_count():
    assert sentence_count("One. Two.") == 2
    assert sentence_count("No punctuation here") == 1


def test_quote_fidelity_catches_invented_quotes():
    by_id = {r.review_id: r for r in REVIEWS}
    good = Answer(text='One reviewer says: "Easy to clean too."',
                  cited_review_ids=["r1"], retrieved_ids=["r1"])
    bad = Answer(text='One reviewer says: "This product cured my insomnia."',
                 cited_review_ids=["r1"], retrieved_ids=["r1"])
    assert quote_fidelity(good, by_id) is True
    assert quote_fidelity(bad, by_id) is False


def test_extract_quotes_ignores_short_fragments():
    assert extract_quotes('He said "ok" and left.') == []


# ---- the ones that prove the harness is not self-confirming ----------------
def _result(answer: Answer) -> QAResult:
    return QAResult(question="q", parent_asin="A1", answer=answer, retrieved=[])


def test_overclaiming_system_is_penalised():
    """A system that confidently answers an unanswerable question must score
    overclaim_rate = 1.0. Under the old harness this scored 0% hallucination."""
    gold = GoldItem("q1", "Is it noisy?", "A1", answerable=False)
    liar = Answer(text="Yes, reviewers say it is very quiet.", strategy="liar",
                  abstained=False)
    s = score_item(gold, _result(liar), {r.review_id: r for r in REVIEWS})
    assert s.overclaimed is True
    assert aggregate([s])["overclaim_rate"] == 1.0


def test_always_abstaining_system_is_penalised():
    """Abstaining on everything gets overclaim_rate 0 -- but answerable_recall
    collapses to 0, so it cannot win the comparison."""
    gold = [GoldItem("q1", "Is it easy to clean?", "A1", answerable=True,
                     supporting_review_ids=["r1"]),
            GoldItem("q2", "Is it noisy?", "A1", answerable=False)]
    mute = Answer(text="Not enough information.", abstained=True, strategy="mute")
    scores = [score_item(g, _result(mute), {}) for g in gold]
    agg = aggregate(scores)
    assert agg["overclaim_rate"] == 0.0
    assert agg["answerable_recall"] == 0.0


def test_wrong_citations_are_penalised():
    gold = GoldItem("q1", "Is it easy to clean?", "A1", answerable=True,
                    supporting_review_ids=["r1"])
    ans = Answer(text="It is easy to clean [R4].", cited_review_ids=["r4"],
                 retrieved_ids=["r1", "r4"], strategy="misciter")
    s = score_item(gold, _result(ans), {r.review_id: r for r in REVIEWS})
    assert s.citation_precision == 0.0
    assert s.citation_recall == 0.0


def test_good_system_scores_well():
    gold = [GoldItem("q1", "Is it easy to clean?", "A1", answerable=True,
                     supporting_review_ids=["r1"]),
            GoldItem("q2", "Is it noisy?", "A1", answerable=False)]
    answers = [
        Answer(text="Reviewers find it easy to clean.", cited_review_ids=["r1"],
               retrieved_ids=["r1", "r2"], strategy="good"),
        Answer(text="The reviews don't say enough about that.", abstained=True,
               strategy="good"),
    ]
    agg = aggregate([score_item(g, _result(a), {}) for g, a in zip(gold, answers, strict=True)])
    assert agg["overclaim_rate"] == 0.0
    assert agg["answerable_recall"] == 1.0
    assert agg["citation_precision"] == 1.0


def test_fully_unlabelled_gold_set_is_rejected(tmp_path):
    from review_qa.evaluation import load_gold
    p = tmp_path / "gold.csv"
    p.write_text("question_id,question,parent_asin,answerable\nq1,Is it noisy?,A1,\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="answerable"):
        load_gold(p)


def test_partially_labelled_gold_set_skips_blanks(tmp_path):
    """A part-finished sheet evaluates the labelled rows and warns, rather than
    refusing outright -- but it must never silently treat blanks as labels."""
    from review_qa.evaluation import load_gold
    p = tmp_path / "gold.csv"
    p.write_text("question_id,question,parent_asin,answerable\n"
                 "q1,Is it noisy?,A1,no\n"
                 "q2,Is it big?,A1,\n", encoding="utf-8")
    gold = load_gold(p)
    assert len(gold) == 1 and gold[0].question_id == "q1"


# ---- regressions found against the real Amazon subset ----------------------
def test_curly_apostrophe_matches():
    """Amazon text uses U+2019. "It's small" must match the same pattern as
    "It's small", and the reported offsets must land on the original text."""
    r = mk("c1", "It’s small and it’s easy to clean.", title="")
    size = ev.extract_spans(r, "size")
    clean = ev.extract_spans(r, "cleaning")
    assert size, "curly apostrophe blocked the size pattern"
    assert clean and clean[0].polarity == "positive"
    s = size[0]
    assert r.full_text[s.start:s.end] == s.text


def test_noun_subject_dimension_statement():
    r = mk("c2", "This hamper is small. It works for the price.")
    spans = ev.extract_spans(r, "size")
    assert any("hamper is small" in s.text.lower() for s in spans)


def test_intensifier_chain():
    r = mk("c3", "This is a VERY small hamper, honestly.")
    assert ev.extract_spans(r, "size")


def test_small_child_is_not_product_size():
    """Precision guard: 'for a small child' describes the user, not the item."""
    r = mk("c4", "Bought this for a small child and a small dog.")
    assert not ev.extract_spans(r, "size")


def test_citation_recall_is_normalised_by_citation_budget():
    """A gold set larger than MAX_CITATIONS must not cap recall below 1.0.
    Citing 5 of 12 genuinely-supporting reviews is a perfect score when the
    generator is only allowed to cite 5."""
    from review_qa import config
    gold_ids = [f"g{i}" for i in range(12)]
    gold = GoldItem("q1", "Does it feel durable?", "A1", answerable=True,
                    supporting_review_ids=gold_ids)
    ans = Answer(text="Reviewers report it tearing.",
                 cited_review_ids=gold_ids[: config.MAX_CITATIONS],
                 retrieved_ids=gold_ids, strategy="good")
    s = score_item(gold, _result(ans), {})
    assert s.citation_recall == 1.0
    assert s.citation_precision == 1.0


def test_citation_recall_still_penalises_wrong_picks():
    gold = GoldItem("q1", "Does it feel durable?", "A1", answerable=True,
                    supporting_review_ids=[f"g{i}" for i in range(12)])
    ans = Answer(text="Fine.", cited_review_ids=["x1", "x2"],
                 retrieved_ids=["x1", "x2"], strategy="bad")
    s = score_item(gold, _result(ans), {})
    assert s.citation_recall == 0.0
    assert s.citation_precision == 0.0


def test_quote_comes_from_a_cited_review(retriever):
    """Regression: the generator once quoted the longest matching sentence
    across all evidence, while citations were capped at MAX_CITATIONS by
    relevance rank -- so an answer could quote a review it never cited.
    Caught by quote_fidelity on the real evaluation set."""
    gen = EvidenceTemplateGenerator(max_citations=1)
    hits = retriever.search("Is this good for a small kitchen?", top_k=5)
    ans = gen.answer("Is this good for a small kitchen?", hits)
    if ans.abstained:
        return
    by_id = {r.review.review_id: r.review for r in hits}
    assert quote_fidelity(ans, by_id) is not False
    assert len(ans.cited_review_ids) <= 1


def test_abstention_recognised_in_prose_not_just_token(retriever):
    """The prompt asks for NOT_ENOUGH_INFO, but a fine-tuned model may have been
    supervised on the natural-language fallback. Scoring only the token counts a
    correct abstention as an answer and inverts overclaim_rate -- which is
    exactly what happened to the first two fine-tuning runs."""
    from review_qa.generation import looks_like_abstention
    hits = retriever.search("Is it noisy?", top_k=3)

    assert looks_like_abstention("NOT_ENOUGH_INFO")
    assert looks_like_abstention("The reviews don't say enough about durability to answer that.")
    assert looks_like_abstention("")
    assert not looks_like_abstention("Reviewers say it is easy to clean [R1].")

    prose = ConstrainedRAGGenerator(
        ScriptedLLM(["The reviews don't say enough about how loud it is to answer that."]))
    assert prose.answer("Is it noisy?", hits).abstained

    token = ConstrainedRAGGenerator(ScriptedLLM(["NOT_ENOUGH_INFO"]))
    assert token.answer("Is it noisy?", hits).abstained


def test_finetune_targets_use_the_prompt_contract():
    """Abstention training targets must match the refusal the prompt demands, so
    the model is never taught to contradict its own instructions. The two prompt
    styles demand different refusals, so both branches must be present."""
    import inspect

    import make_finetune_data as mfd
    src = inspect.getsource(mfd.main)
    assert "abstain_target = ABSTAIN_TOKEN" in src
    assert "_fallback_for(ans.attributes)" in src


# ---- rung 6: evidence-conditioned generation -------------------------------
def test_digest_only_shows_reviews_the_answer_could_cite(retriever):
    """A span shown to the model must carry a rank tag the harness can resolve.
    Showing evidence from a review outside the context window invites exactly
    the untraceable-quotation defect the template generator was fixed for."""
    hits = retriever.search("Is it easy to clean?", top_k=2)
    shown_ids = {h.review_id for h in hits}
    spans = ev.collect_evidence([mk("r_outside", "It is very easy to clean.")],
                                ["cleaning"])
    assert spans, "fixture should produce at least one span"
    assert format_evidence_digest(spans, hits) == "(none)"

    inside = ev.collect_evidence([h.review for h in hits], ["cleaning"])
    digest = format_evidence_digest(inside, hits)
    for line in digest.splitlines():
        rank = int(line.split("]")[0].lstrip("[R"))
        assert any(h.rank == rank and h.review_id in shown_ids for h in hits)


def test_evidence_prompt_states_the_refusal_it_supervises(retriever):
    """Run 3 supervised the literal token because the prompt demanded it, and
    scored worse than run 1's prose. This rung asks for the prose, so the
    instruction and the training target must be the same string."""
    hits = retriever.search("Is it easy to clean?", top_k=3)
    gen = EvidenceConditionedGenerator(llm=None)
    prompt = gen.build_prompt("Is it easy to clean?", hits)
    attrs = ev.detect_attributes("Is it easy to clean?")
    assert _fallback_for(attrs) in prompt


def test_empty_digest_is_shown_as_empty(retriever):
    """The model must be able to see that nothing was found -- an absent
    section and an empty one are not the same signal."""
    hits = retriever.search("What colour is it?", top_k=3)
    gen = EvidenceConditionedGenerator(llm=None)
    prompt = gen.build_prompt("What colour is it?", hits)
    assert "(none)" in prompt
    assert "0 phrase(s)" in prompt


def test_departing_from_the_digest_is_recorded(retriever):
    """The point of the rung: the extractor hands over keyword mirages, and the
    model is allowed to reject them. A rejection must be visible to the harness
    as a departure, not silently scored as obedience."""
    hits = retriever.search("Is it easy to clean?", top_k=3)
    gen = EvidenceConditionedGenerator(
        ScriptedLLM(["The reviews don't say enough about cleaning to answer that."]))
    ans = gen.answer("Is it easy to clean?", hits)
    assert ans.abstained
    assert ans.digest_empty is False          # evidence WAS offered
    gold = GoldItem("q1", "Is it easy to clean?", "A1", answerable=False)
    sc = score_item(gold, _result(ans), {})
    assert sc.followed_digest is False        # and it was rejected
    assert sc.overclaimed is False            # rejecting it was the right call
    assert aggregate([sc])["flag_adherence"] == 0.0


def test_flag_adherence_is_not_a_quality_score():
    """A model that follows the digest perfectly has reproduced the extractor's
    decision, mirages included. Adherence must therefore be able to reach 1.0
    on a system the overclaim metric fails."""
    gold = [GoldItem(f"q{i}", "Is it easy to clean?", "A1", answerable=False)
            for i in range(4)]
    scores = [score_item(g, _result(Answer(text="Reviewers say it is easy to clean [R1].",
                                           cited_review_ids=["r1"], abstained=False,
                                           strategy="evidence_flag", digest_empty=False)), {})
              for g in gold]
    agg = aggregate(scores)
    assert agg["flag_adherence"] == 1.0
    assert agg["overclaim_rate"] == 1.0


def test_adherence_is_none_for_strategies_without_a_digest():
    """Strategies that are shown no evidence must not be scored on a metric that
    does not apply to them."""
    gold = GoldItem("q1", "Is it noisy?", "A1", answerable=False)
    sc = score_item(gold, _result(Answer(text="NOT_ENOUGH_INFO", abstained=True,
                                         strategy="constrained")), {})
    assert sc.followed_digest is None
    assert aggregate([sc])["flag_adherence"] is None


def test_neutral_as_abstain_creates_reject_the_evidence_examples():
    """Without this branch the teacher abstains if and only if the digest is
    empty, so a model can score perfectly by copying the flag without ever
    judging the evidence. The relabelled rows are the only supervision that
    says 'evidence was offered and should still be rejected'."""
    import inspect

    import make_finetune_data as mfd
    src = inspect.getsource(mfd.main)
    assert "no_verdict = " in src
    assert 'sp.polarity == "neutral"' in src
    assert "args.neutral_as_abstain and no_verdict" in src


def test_no_verdict_branch_is_all_neutral_spans(retriever):
    """The relabelling keys off the template's no-verdict branch, so that branch
    must be identifiable exactly as 'answered, but every span is neutral'."""
    hits = retriever.search("Is it easy to clean?", top_k=6)
    ans = EvidenceTemplateGenerator().answer("What colour is it?", hits)
    assert ans.abstained  # no attribute detected at all -> a real abstention

    gen = EvidenceTemplateGenerator()
    neutral_only = [mk("n1", "We use it to clean the top shelf.", asin="A1")]
    hits2 = ProductRetriever(neutral_only,
                             TfidfSvdEncoder(n_components=2).fit(
                                 [r.full_text for r in neutral_only])).search(
                                     "Is it easy to clean?", top_k=1)
    ans2 = gen.answer("Is it easy to clean?", hits2)
    if not ans2.abstained and ans2.evidence:
        assert all(sp.polarity == "neutral" for sp in ans2.evidence)


def test_flag_copy_baseline_abstains_exactly_on_an_empty_digest(retriever):
    """The control only means something if it really is a pure flag copier."""
    for q in ["Is it easy to clean?", "What colour is it?", "Is it noisy?",
              "Is it well made?", "Is it good value?"]:
        hits = retriever.search(q, top_k=6)
        ans = FlagCopyBaseline().answer(q, hits)
        assert ans.digest_empty is not None
        assert ans.abstained == ans.digest_empty, q
        assert ans.strategy == "flag_copy"


def test_flag_copy_needs_no_language_model():
    """It has to be reportable in every run, including CPU-only ones."""
    from review_qa.generation import build_generators
    assert "flag_copy" in build_generators(llm=None)
