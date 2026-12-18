from pathlib import Path

import pandas as pd
import pytest

from creditrag.explain import Explanation, FeatureContribution
from creditrag.explain.labels import (
    FEATURE_LABELS,
    NEUTRAL_LABEL,
    PROTECTED_FEATURES,
    feature_label,
)
from creditrag.explain.narrative import (
    DECLINE_ABOVE,
    Reason,
    build_reasons,
    check_decision_rules,
    decision_chunks,
    validate_reply,
)
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE
from creditrag.rag.chunking import Chunk, load_chunks
from creditrag.rag.index import RagError

REASONS = [Reason(label="the amount of the loan", direction="raises risk", specific=True)]
FACTOR = "Factor: the amount of the loan (raises risk)"
QUOTE = 'Policy [policy-05#2]: "Above 20% the application is declined."'


def rules() -> list[Chunk]:
    text = "Below 10% can be approved.\nAbove 20% the application\nis declined."
    return [Chunk(id="policy-05#2", title="T", heading="Score cut-offs", text=text)]


def test_reasons_are_the_labelled_top_factors() -> None:
    explanation = Explanation(
        calibrated_probability=0.3,
        base_value=0.0,
        top_features=[
            FeatureContribution(feature="EXT_SOURCE_3", shap_value=0.8, direction="raises risk"),
            FeatureContribution(feature="SOME_COLUMN", shap_value=-0.1, direction="lowers risk"),
        ],
    )

    assert build_reasons(explanation) == [
        Reason(
            label="a score from an external source (source 3)",
            direction="raises risk",
            specific=False,
        ),
        Reason(label=NEUTRAL_LABEL, direction="lowers risk", specific=False),
    ]


def test_labels_are_not_column_names() -> None:
    assert feature_label("SOME_COLUMN").text == NEUTRAL_LABEL
    assert not any(
        name in label.text for name in FEATURE_LABELS for label in FEATURE_LABELS.values()
    )


def test_labels_that_do_not_say_what_to_look_at_are_not_specific() -> None:
    not_specific = {name for name, label in FEATURE_LABELS.items() if not label.specific}

    assert not_specific == {
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "NAME_CONTRACT_TYPE",
        "NAME_EDUCATION_TYPE",
        "DEF_30_CNT_SOCIAL_CIRCLE",
        "DEF_60_CNT_SOCIAL_CIRCLE",
        "FLAG_DOCUMENT_3",
        "FLAG_DOCUMENT_16",
        "FLAG_DOCUMENT_18",
        "REGION_RATING_CLIENT_W_CITY",
    }
    assert not feature_label("SOME_COLUMN").specific


def test_valid_reply_is_accepted() -> None:
    answer = validate_reply(f"{FACTOR}\n\n{QUOTE}\n{QUOTE}\n", REASONS, rules())

    assert answer.text == f"{FACTOR}\nDecision rules:\n{QUOTE}"
    assert answer.citations == ["policy-05#2"]


@pytest.mark.parametrize(
    "line",
    [
        # An invented reason, a changed direction, and a reason given in free text.
        "Factor: high debt payments relative to income (raises risk)",
        "Factor: the amount of the loan (lowers risk)",
        "The applicant has made many recent credit applications.",
        # A chunk the model was not given.
        'Policy [policy-04#2]: "Above 20% the application is declined."',
        # The model's own wording, and part of a sentence, attributed to the policy.
        'Policy [policy-05#2]: "Raw column names are not used."',
        'Policy [policy-05#2]: "the application is declined."',
        # A quote on a factor line, and a quote from a rule that is not about the decision.
        f"{FACTOR} {QUOTE}",
        'Policy [policy-04#4]: "Per-applicant SHAP values may be used."',
    ],
)
def test_reply_with_an_untraceable_line_is_rejected(line: str) -> None:
    answer = validate_reply(f"{FACTOR}\n{QUOTE}\n{line}", REASONS, rules())

    assert answer.text == INSUFFICIENT_EVIDENCE
    assert answer.citations == []


def test_consecutive_sentences_and_swapped_quote_marks_are_accepted() -> None:
    text = 'Reasons are specific. "Low score" is not valid. Four at most.'
    chunk = Chunk(id="policy-04#2", title="T", heading="H", text=text)
    reply = "Policy [policy-04#2]: \"Reasons are specific. 'Low score' is not valid.\""

    answer = validate_reply(reply, REASONS, [chunk])

    assert answer.citations == ["policy-04#2"]


def test_a_factor_line_never_carries_a_policy_quote() -> None:
    reasons = [*REASONS, Reason(label="the type of loan", direction="lowers risk", specific=False)]
    other = "Factor: the type of loan (lowers risk)"
    below = 'Policy [policy-05#2]: "Below 10% can be approved."'

    # The model puts a quote after each factor.
    answer = validate_reply(f"{FACTOR}\n{QUOTE}\n{other}\n{below}", reasons, rules())

    lines = answer.text.splitlines()
    assert lines == [FACTOR, other, "Decision rules:", QUOTE, below]
    assert not any("Policy [" in line for line in lines if line.startswith("Factor:"))


def test_decision_rules_match_the_policy_documents() -> None:
    chunks = load_chunks(Path(__file__).parents[1] / "data" / "docs")

    check_decision_rules(chunks)
    assert [chunk.id for chunk in decision_chunks(0.2, chunks)] == ["policy-05#2"]
    assert [chunk.id for chunk in decision_chunks(0.21, chunks)] == ["policy-05#2", "policy-04#2"]
    with pytest.raises(RagError, match="decline cut-off"):
        check_decision_rules([chunk for chunk in chunks if chunk.id != "policy-05#2"])


def test_protected_features_are_model_columns_without_a_label(features: pd.DataFrame) -> None:
    assert set(features.columns) >= PROTECTED_FEATURES
    assert not PROTECTED_FEATURES & FEATURE_LABELS.keys()


def test_no_label_is_taken_for_a_protected_mention() -> None:
    for label in [*(item.text for item in FEATURE_LABELS.values()), NEUTRAL_LABEL]:
        reason = Reason(label=label, direction="raises risk", specific=True)
        reply = f"Factor: {label} (raises risk)\n{QUOTE}"

        assert validate_reply(reply, [reason], rules()).citations == ["policy-05#2"], label


@pytest.mark.parametrize(
    "sentence",
    [
        "Age is used only to check the legal minimum.",
        "Applicants must be 18 years old.",
        "Married applicants may apply.",
        "DAYS_BIRTH is a column.",
    ],
)
def test_protected_mention_is_rejected_even_in_a_quote(sentence: str) -> None:
    chunk = Chunk(id="policy-01#4", title="T", heading="H", text=sentence)
    reply = f'Policy [policy-01#4]: "{sentence}"'

    answer = validate_reply(reply, REASONS, [chunk])

    assert answer.text == INSUFFICIENT_EVIDENCE


def test_decline_cut_off_matches_the_policy() -> None:
    policy = Path(__file__).parents[1] / "data" / "docs" / "policy-05-manual-review.md"

    assert f"Above {DECLINE_ABOVE:.0%} the application is declined" in " ".join(
        policy.read_text(encoding="utf-8").split()
    )


def test_reply_without_a_citation_is_rejected() -> None:
    assert validate_reply(FACTOR, REASONS, rules()).text == INSUFFICIENT_EVIDENCE
