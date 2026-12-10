import pandas as pd
import pytest

from creditrag.explain import Explanation, FeatureContribution
from creditrag.explain.labels import (
    FEATURE_LABELS,
    NEUTRAL_LABEL,
    PROTECTED_FEATURES,
    feature_label,
)
from creditrag.explain.narrative import Reason, build_reasons, validate_reply
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE
from creditrag.rag.chunking import Chunk
from creditrag.rag.index import Hit

REASONS = [Reason(label="the amount of the loan", direction="raises risk")]
FACTOR = "Factor: the amount of the loan (raises risk)"
QUOTE = 'Policy [policy-05#2]: "Above 20% the application is declined."'


def hits() -> list[Hit]:
    text = "Below 10% can be approved.\nAbove 20% the application\nis declined."
    chunk = Chunk(id="policy-05#2", title="T", heading="H", text=text)
    return [Hit(chunk=chunk, score=1.0)]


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
        Reason(label="a score from an external source (source 3)", direction="raises risk"),
        Reason(label=NEUTRAL_LABEL, direction="lowers risk"),
    ]


def test_labels_are_not_column_names() -> None:
    assert feature_label("SOME_COLUMN") == NEUTRAL_LABEL
    assert not any(name in label for name in FEATURE_LABELS for label in FEATURE_LABELS.values())


def test_valid_reply_is_accepted() -> None:
    answer = validate_reply(f"{FACTOR}\n\n{QUOTE}\n{QUOTE}\n", REASONS, hits())

    assert answer.text == f"{FACTOR}\n{QUOTE}"
    assert answer.citations == ["policy-05#2"]


@pytest.mark.parametrize(
    "line",
    [
        # An invented reason, a changed direction, and a reason given in free text.
        "Factor: high debt payments relative to income (raises risk)",
        "Factor: the amount of the loan (lowers risk)",
        "The applicant has made many recent credit applications.",
        # A chunk that was not retrieved.
        'Policy [policy-04#2]: "Above 20% the application is declined."',
        # The model's own wording, and part of a sentence, attributed to the policy.
        'Policy [policy-05#2]: "Raw column names are not used."',
        'Policy [policy-05#2]: "the application is declined."',
    ],
)
def test_reply_with_an_untraceable_line_is_rejected(line: str) -> None:
    answer = validate_reply(f"{FACTOR}\n{QUOTE}\n{line}", REASONS, hits())

    assert answer.text == INSUFFICIENT_EVIDENCE
    assert answer.citations == []


def test_consecutive_sentences_and_swapped_quote_marks_are_accepted() -> None:
    text = 'Reasons are specific. "Low score" is not valid. Four at most.'
    chunk = Chunk(id="policy-04#2", title="T", heading="H", text=text)
    reply = "Policy [policy-04#2]: \"Reasons are specific. 'Low score' is not valid.\""

    answer = validate_reply(reply, REASONS, [Hit(chunk=chunk, score=1.0)])

    assert answer.citations == ["policy-04#2"]


def test_protected_features_are_model_columns_without_a_label(features: pd.DataFrame) -> None:
    assert set(features.columns) >= PROTECTED_FEATURES
    assert not PROTECTED_FEATURES & FEATURE_LABELS.keys()


def test_no_label_is_taken_for_a_protected_mention() -> None:
    for label in [*FEATURE_LABELS.values(), NEUTRAL_LABEL]:
        reason = Reason(label=label, direction="raises risk")
        reply = f"Factor: {label} (raises risk)\n{QUOTE}"

        assert validate_reply(reply, [reason], hits()).citations == ["policy-05#2"], label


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

    answer = validate_reply(reply, REASONS, [Hit(chunk=chunk, score=1.0)])

    assert answer.text == INSUFFICIENT_EVIDENCE


def test_reply_without_a_citation_is_rejected() -> None:
    assert validate_reply(FACTOR, REASONS, hits()).text == INSUFFICIENT_EVIDENCE
