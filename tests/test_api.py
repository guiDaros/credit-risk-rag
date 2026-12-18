from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV

from creditrag.api import categorical_levels, create_app
from creditrag.cli import main
from creditrag.explain import Explanation, FeatureContribution, explain_customer
from creditrag.explain.labels import PROTECTED_FEATURES, PROTECTED_FLAG
from creditrag.explain.narrative import NO_USABLE_REASON, SYSTEM_PROMPT, build_reasons
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE
from creditrag.rag.chunking import Chunk
from creditrag.rag.llm import FakeLLM, LLMClient, LLMError


class BrokenLLM:
    def complete(self, system: str, prompt: str) -> str:
        raise LLMError("could not reach Ollama")


RULES = [
    Chunk(id="policy-05#2", title="Review", heading="Score cut-offs", text="Above 20%: declined."),
    Chunk(id="policy-04#2", title="Reasons", heading="Content of the notice", text="Four reasons."),
]


def client(model: CalibratedClassifierCV, llm: LLMClient) -> TestClient:
    return TestClient(create_app(model, RULES, llm))


def as_json(row: pd.DataFrame) -> dict[str, Any]:
    records = row.astype(object).where(row.notna(), None).to_dict(orient="records")
    return {str(name): value for name, value in records[0].items()}


def test_health(model: CalibratedClassifierCV) -> None:
    response = client(model, FakeLLM("")).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("position", [0, 3, 7])
def test_explain_matches_the_model(
    model: CalibratedClassifierCV, features: pd.DataFrame, position: int
) -> None:
    row = features.iloc[[position]]
    quote = 'Policy [policy-05#2]: "Above 20%: declined."'
    llm = FakeLLM(quote)

    response = client(model, llm).post("/explain", json=as_json(row))

    assert response.status_code == 200
    expected = explain_customer(model, row)
    body = response.json()
    assert body["probability"] == expected.calibrated_probability
    assert body["top_factors"] == [
        item.model_dump() | {"flag": PROTECTED_FLAG if item.feature in PROTECTED_FEATURES else None}
        for item in expected.top_features
    ]
    assert len(body["top_factors"]) == 5
    assert body["explanation"] == f"Decision rules:\n{quote}"
    assert body["citations"] == [
        {
            "id": "policy-05#2",
            "title": "Review",
            "heading": "Score cut-offs",
            "text": "Above 20%: declined.",
        }
    ]
    reasons = build_reasons(expected)
    assert body["reasons"] == [item.model_dump() for item in reasons]
    [(system, prompt)] = llm.calls
    assert system == SYSTEM_PROMPT
    assert "Never output raw column\nnames." in system
    assert "Above 20%: declined." in prompt
    # The notice rule is given only for a decline.
    assert ("Four reasons." in prompt) == (expected.calibrated_probability > 0.2)
    assert all(item.label in prompt for item in reasons)
    assert not any(item.feature in prompt for item in expected.top_features)


@pytest.mark.parametrize("payload", [{}, {"AMT_CREDIT": None, "NAME_CONTRACT_TYPE": None}])
def test_missing_features_are_nan(
    model: CalibratedClassifierCV, features: pd.DataFrame, payload: dict[str, None]
) -> None:
    row = features.iloc[[0]].copy()
    for column in row.columns:
        row[column] = row[column].where(pd.Series(False, index=row.index))
    assert row.isna().all(axis=None)

    response = client(model, FakeLLM("")).post("/explain", json=payload)

    assert response.status_code == 200
    assert response.json()["probability"] == model.predict_proba(row)[0, 1]


def test_reply_without_citation_is_withheld(model: CalibratedClassifierCV) -> None:
    response = client(model, FakeLLM("Declined.")).post("/explain", json={})

    assert response.json()["explanation"] == INSUFFICIENT_EVIDENCE
    assert response.json()["citations"] == []


def test_invented_reason_is_withheld_and_the_reasons_are_kept(
    model: CalibratedClassifierCV, features: pd.DataFrame
) -> None:
    reply = (
        "Factor: high debt payments relative to income (raises risk)\n"
        'Policy [policy-05#2]: "Above 20%: declined."'
    )
    row = features.iloc[[0]]

    body = client(model, FakeLLM(reply)).post("/explain", json=as_json(row)).json()

    assert body["explanation"] == INSUFFICIENT_EVIDENCE
    assert body["citations"] == []
    assert body["reasons"] == [
        item.model_dump() for item in build_reasons(explain_customer(model, row))
    ]
    assert len(body["reasons"]) == 5


@pytest.mark.parametrize(
    ("extra_line", "accepted"),
    [
        ("", True),
        ("Factor: the applicant's age (raises risk)", False),
        ("Factor: another item of application data (lowers risk)", False),
    ],
)
def test_protected_factor_is_flagged_and_is_not_a_reason(
    model: CalibratedClassifierCV,
    monkeypatch: pytest.MonkeyPatch,
    extra_line: str,
    accepted: bool,
) -> None:
    explanation = Explanation(
        calibrated_probability=0.3,
        base_value=0.0,
        top_features=[
            FeatureContribution(feature="DAYS_BIRTH", shap_value=0.9, direction="raises risk"),
            FeatureContribution(feature="AMT_CREDIT", shap_value=0.5, direction="raises risk"),
            FeatureContribution(
                feature="NAME_FAMILY_STATUS", shap_value=-0.1, direction="lowers risk"
            ),
        ],
    )
    monkeypatch.setattr("creditrag.api.explain_customer", lambda model, row: explanation)
    quote = 'Policy [policy-05#2]: "Above 20%: declined."'
    llm = FakeLLM(f"Factor: the amount of the loan (raises risk)\n{quote}\n{extra_line}")

    body = client(model, llm).post("/explain", json={}).json()

    assert [(item["feature"], item["flag"]) for item in body["top_factors"]] == [
        ("DAYS_BIRTH", PROTECTED_FLAG),
        ("AMT_CREDIT", None),
        ("NAME_FAMILY_STATUS", PROTECTED_FLAG),
    ]
    assert body["reasons"] == [
        {"label": "the amount of the loan", "direction": "raises risk", "specific": True}
    ]
    assert (body["explanation"] != INSUFFICIENT_EVIDENCE) == accepted
    assert "age" not in body["explanation"].split()
    assert "family" not in body["explanation"]
    [(_, prompt)] = llm.calls
    assert "applicant's age" not in prompt
    assert "family status" not in prompt


@pytest.mark.parametrize(
    ("probability", "feature", "direction", "needs_review"),
    [
        # Declined, and the only thing raising the risk is protected, unclear or nothing.
        (0.3, "DAYS_BIRTH", "raises risk", True),
        (0.3, "SOME_COLUMN", "raises risk", True),
        (0.3, "AMT_CREDIT", "lowers risk", True),
        # Raises the risk, but is not specific: an external score, the loan type, social circle,
        # education, a region rating or an unnamed document.
        (0.3, "EXT_SOURCE_2", "raises risk", True),
        (0.3, "NAME_CONTRACT_TYPE", "raises risk", True),
        (0.3, "DEF_30_CNT_SOCIAL_CIRCLE", "raises risk", True),
        # Declined with a reason to give, and not declined.
        (0.3, "AMT_CREDIT", "raises risk", False),
        (0.2, "DAYS_BIRTH", "raises risk", False),
    ],
)
def test_decline_without_a_usable_reason_needs_human_review(
    model: CalibratedClassifierCV,
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
    feature: str,
    direction: Literal["raises risk", "lowers risk"],
    needs_review: bool,
) -> None:
    explanation = Explanation(
        calibrated_probability=probability,
        base_value=0.0,
        top_features=[FeatureContribution(feature=feature, shap_value=0.5, direction=direction)],
    )
    monkeypatch.setattr("creditrag.api.explain_customer", lambda model, row: explanation)

    body = client(model, FakeLLM("")).post("/explain", json={}).json()

    assert body["needs_human_review"] is needs_review
    assert body["review_note"] == (NO_USABLE_REASON if needs_review else None)


def test_decline_with_only_external_scores_raising_risk_needs_human_review(
    model: CalibratedClassifierCV, monkeypatch: pytest.MonkeyPatch
) -> None:
    top = [
        FeatureContribution(feature=name, shap_value=0.5, direction="raises risk")
        for name in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
    ]
    top.append(FeatureContribution(feature="AMT_CREDIT", shap_value=-0.1, direction="lowers risk"))
    explanation = Explanation(calibrated_probability=0.4, base_value=0.0, top_features=top)
    monkeypatch.setattr("creditrag.api.explain_customer", lambda model, row: explanation)

    body = client(model, FakeLLM("")).post("/explain", json={}).json()

    assert body["needs_human_review"] is True
    assert body["review_note"] == NO_USABLE_REASON
    assert [item["specific"] for item in body["reasons"]] == [False, False, False, True]


def test_unknown_keys_are_rejected(model: CalibratedClassifierCV) -> None:
    llm = FakeLLM("")

    response = client(model, llm).post(
        "/explain", json={"AMT_CREDIT": 1, "CODE_GENDER": "F", "TYPO": 2}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == [
        "unknown feature: CODE_GENDER",
        "unknown feature: TYPO",
    ]
    assert llm.calls == []


@pytest.mark.parametrize("value", ["1000", True, [1], 10**400])
def test_bad_numeric_values_are_rejected(model: CalibratedClassifierCV, value: object) -> None:
    response = client(model, FakeLLM("")).post("/explain", json={"AMT_CREDIT": value})

    assert response.status_code == 422
    assert response.json()["detail"] == ["AMT_CREDIT must be a finite number or null"]


@pytest.mark.parametrize("value", ["No such type", 1, ["Cash loans"]])
def test_bad_categories_are_rejected(model: CalibratedClassifierCV, value: object) -> None:
    assert "NAME_CONTRACT_TYPE" in categorical_levels(model)

    response = client(model, FakeLLM("")).post("/explain", json={"NAME_CONTRACT_TYPE": value})

    assert response.status_code == 422
    assert response.json()["detail"][0].startswith("NAME_CONTRACT_TYPE must be one of: ")


def test_body_must_be_an_object(model: CalibratedClassifierCV) -> None:
    assert client(model, FakeLLM("")).post("/explain", json=[1]).status_code == 422


def test_unavailable_language_model(model: CalibratedClassifierCV) -> None:
    response = client(model, BrokenLLM()).post("/explain", json={})

    assert response.status_code == 503
    assert response.json() == {"detail": "language model unavailable"}


def test_serve_without_a_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CREDITRAG_MODEL_DIR", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        main(["serve"])

    assert excinfo.value.code == 1
    assert "model not found" in capsys.readouterr().err
