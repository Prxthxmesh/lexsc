"""Tests for lexsc.generation.verify: deterministic citation and quote checks.

The REAL_ANSWER fixture is the first gpt-oss-20b answer (2026-12-23, answer-v1) to "Can a
conviction rest solely on a dying declaration?", kept verbatim: curly quotes, markdown
emphasis, double spaces, stacked markers and one uncited claim sentence.
"""

from __future__ import annotations

import pytest

from lexsc.generation.prompts import make_sources
from lexsc.generation.verify import labels_in, split_sentences, verify_answer


def source(doc_id: str, para: int, text: str) -> dict:
    return {"doc_id": doc_id, "method": "paragraph", "para_start": para, "para_end": para,
            "title": f"{doc_id} v. State", "text": text}


SOURCES = make_sources([
    source("D1", 16, "a dying declaration which is true and voluntary can be the sole basis of "
                     "conviction without corroboration"),
    source("D2", 10, "corroboration is a rule of prudence and not of law"),
    source("D3", 4, "the declaration must inspire full confidence of the court"),
])  # fmt: skip

REAL_ANSWER = (
    "Yes.  The Supreme Court has repeatedly held that a conviction may be based solely on a "
    "dying declaration when the Court is satisfied that the statement is **true, voluntary, and "
    "reliable** and that no corroboration is required.  The Court has clarified that “there is "
    "neither a rule of law nor of prudence to the effect that a dying declaration cannot be "
    "acted upon without a corroboration” and that “if the Court is satisfied that the dying "
    "declaration is true and voluntary it can base its conviction on it, without corroboration” "
    "[S2][S3].  In *Paranagouda* the Court reiterated that a dying declaration can be the sole "
    "basis of conviction “if it inspires full confidence of the court” [S6].  However, the Court "
    "cautions that if the declaration suffers from infirmity, it cannot alone form the basis of "
    "conviction [S1][S5]."
)


# ----------------------------------------------------------------------------- splitting


@pytest.mark.parametrize(
    "text",
    [
        "In Uttam v. State of Maharashtra the Court held so [S1].",
        "The Court relied on s. 32 of the Evidence Act [S1].",
        "See Veerpal, [2022] 1 S.C.R. 1163, on this point [S2].",
        "M. R. Shah, J. wrote the judgment [S1].",
        "It applies to offences under the Cr.P.C. as well [S1].",
        "The Court noted paras. 9 and 10 of the order [S1].",
        "It was filed by A and Ors. in 2019 [S3].",
        "Read with Art. 21 of the Constitution [S2].",
    ],
)
def test_abbreviations_do_not_end_sentences(text: str) -> None:
    assert split_sentences(text) == [text]


def test_markers_after_the_full_stop_belong_to_the_previous_sentence() -> None:
    text = 'It must be "true and voluntary". [S1] Corroboration is prudence only. [S2][S3] Done.'
    assert split_sentences(text) == [
        'It must be "true and voluntary". [S1]',
        "Corroboration is prudence only. [S2][S3]",
        "Done.",
    ]


def test_blocks_and_bullets_split_even_without_punctuation() -> None:
    text = "Short answer: yes [S1]\n\n- First point [S2]\n- Second point [S3]\n1. Third [S1]"
    assert split_sentences(text) == [
        "Short answer: yes [S1]", "- First point [S2]", "- Second point [S3]", "1. Third [S1]"
    ]


def test_question_and_lowercase_continuation() -> None:
    assert split_sentences("Is it so? Yes, it is [S1]. It is held u/s. 3 of the Act [S2].") == [
        "Is it so?", "Yes, it is [S1].", "It is held u/s. 3 of the Act [S2]."
    ]


def test_real_answer_splits_into_its_five_sentences() -> None:
    sentences = split_sentences(REAL_ANSWER)
    assert len(sentences) == 5
    assert sentences[0] == "Yes."
    assert sentences[2].endswith("[S2][S3].")
    assert sentences[3].startswith("In *Paranagouda*")


def test_markdown_emphasis_does_not_hide_initials_or_boundaries() -> None:
    # 2026-12-24 answer to doc-003: "*B. R. Patil*" was split after "*B." (fake uncited claim).
    text = ("The Court in *B. R. Patil* noted that joinder is optional [S3]. "
            "Omission is **fatal.** It bars a later suit [S2].")
    assert split_sentences(text) == [
        "The Court in *B. R. Patil* noted that joinder is optional [S3].",
        "Omission is **fatal.**",
        "It bars a later suit [S2].",
    ]


def test_paragraph_end_citation_block_cites_only_the_last_sentence() -> None:
    # 2026-12-24 answers doc-001/002: one block of labels after the last sentence.
    answer = ("Restitution undoes a benefit gained under an interim order. "
              "The successful party may recover it in money. "
              "This is the Court's own reasoning in the cases cited. [S1][S2]")
    report = verify_answer(answer, SOURCES)
    assert [s.labels for s in report.sentences] == [(), (), ("S1", "S2")]
    assert [s.index for s in report.uncited_claims] == [0, 1]


# -------------------------------------------------------------------------------- labels


def test_marker_forms_are_normalised() -> None:
    assert labels_in("held [S1] and [s2][S01] and [ S3 ; S4 ] and [S2, S5]") == (
        "S1", "S2", "S3", "S4", "S5"
    )
    assert labels_in("see para [16] and [Section 3]") == ()


# ------------------------------------------------------------------------------- verify


def test_clean_answer_passes() -> None:
    answer = ("A true and voluntary dying declaration can be the sole basis of conviction [S1]. "
              "Corroboration is a rule of prudence and not of law [S2].")
    report = verify_answer(answer, SOURCES)
    assert report.passed
    assert report.invalid_citation_rate == 0.0 and report.uncited_claim_ratio == 0.0
    assert report.labels_used == ["S1", "S2"]
    assert [(c.label, c.doc_id, c.location) for c in report.citations] == [
        ("S1", "D1", "para 16"), ("S2", "D2", "para 10")
    ]


def test_invalid_labels_are_counted_per_citation() -> None:
    report = verify_answer("The Court held so [S1][S9]. It also said this [S4].", SOURCES)
    assert [c.label for c in report.invalid] == ["S9", "S4"]
    assert report.invalid_citation_rate == pytest.approx(2 / 3)
    assert not report.passed
    assert report.labels_used == ["S1"]


def test_uncited_claims_and_meta_exemption() -> None:
    answer = ("The Court held that corroboration is not required [S1]. "
              "It is only a rule of prudence. "
              "The sources do not address the standard of review on appeal. "
              "Yes.")
    report = verify_answer(answer, SOURCES)
    kinds = [(s.is_claim, s.is_meta) for s in report.sentences]
    assert kinds == [(True, False), (True, False), (False, True), (False, False)]
    assert [s.index for s in report.uncited_claims] == [1]
    assert report.uncited_claim_ratio == pytest.approx(1 / 2)


def test_questions_are_not_claims() -> None:
    # answer-v3 smoke check: "Is corroboration needed? No [S2]." -> the question part asserts
    # nothing and must not count as an uncited claim.
    report = verify_answer("Is corroboration needed at all? No, it is not needed [S2].", SOURCES)
    assert [(s.text, s.is_claim) for s in report.sentences] == [
        ("Is corroboration needed at all?", False), ("No, it is not needed [S2].", True)
    ]
    assert report.uncited_claims == []


def test_meta_sentence_with_a_citation_is_still_a_claim() -> None:
    report = verify_answer("The sources do not say it was overruled; it was followed [S2].",
                           SOURCES)
    assert report.sentences[0].is_claim and report.sentences[0].cited


def test_quotes_are_checked_against_the_cited_sources() -> None:
    answer = ('It can be “the sole basis of conviction” [S1]. '
              'It must "inspire full confidence of the court" [S2]. '
              'It is "true and voluntary ... the sole basis" [S1]. '
              'It must be "wholly reliable and voluntary" [S1]. '
              'It is "a rule of prudence" in any case.')
    quotes = verify_answer(answer, SOURCES).quotes
    assert [(q.quote, q.found_in) for q in quotes] == [
        ("the sole basis of conviction", ("S1",)),
        ("inspire full confidence of the court", ()),  # true, but in S3, not the cited S2
        ("true and voluntary ... the sole basis", ("S1",)),  # elided: matched part by part
        ("wholly reliable and voluntary", ()),  # not in any source
        ("a rule of prudence", ("S2",)),  # uncited sentence: all sources searched
    ]
    assert len(verify_answer(answer, SOURCES).quote_mismatches) == 2


def test_short_quotes_are_not_checked() -> None:
    assert verify_answer('The Court called it "sacrosanct" [S1].', SOURCES).quotes == []


def test_rates_are_none_when_undefined() -> None:
    empty = verify_answer("", SOURCES)
    assert empty.sentences == [] and empty.notes == ["empty answer"]
    assert empty.invalid_citation_rate is None and empty.uncited_claim_ratio is None
    no_citations = verify_answer("Yes.", SOURCES)
    assert no_citations.invalid_citation_rate is None  # no citations: rate undefined, not 0


def test_real_answer_report() -> None:
    six = make_sources([source(f"D{i}", i, "x") for i in range(1, 7)])
    report = verify_answer(REAL_ANSWER, six)
    assert [s.index for s in report.uncited_claims] == [1]  # the "repeatedly held" sentence
    assert report.invalid == []
    assert report.labels_used == ["S2", "S3", "S6", "S1", "S5"]
    assert len(report.quotes) == 3 and len(report.quote_mismatches) == 3  # dummy texts "x"
    assert report.summary()["claims"] == 4
