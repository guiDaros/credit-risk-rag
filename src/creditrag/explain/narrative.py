"""Reasons chosen by code, and the checked text a language model writes around them.

The model may only copy factor labels and quote whole sentences of retrieved chunks. Free text
cannot be checked, so any other line rejects the whole reply.
"""

import re
from typing import Literal

from pydantic import BaseModel

from creditrag.explain import Explanation
from creditrag.explain.labels import PROTECTED_FEATURES, feature_label
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE, Answer
from creditrag.rag.index import Hit
from creditrag.rag.llm import LLMClient

SYSTEM_PROMPT = """You write a short note about one credit application.

Reply only with lines in these two forms:
Factor: <a label copied exactly from the factor list> (<raises risk or lowers risk, as listed>)
Policy [<excerpt id>]: "<one whole sentence copied exactly from that excerpt>"

The excerpt id is the id attribute of the excerpt the sentence is in. A reason code such as R06
is not an excerpt id.

Do not add reasons or factors. Do not write anything in your own words. Use only the excerpts in the
user message. Describe each factor only with its plain-language label. Never output raw column
names."""

_FACTOR_LINE = re.compile(r"Factor: (.+) \((raises risk|lowers risk)\)")
_POLICY_LINE = re.compile(r'Policy \[(policy-\d+#\d+)\]: "(.+)"')
_SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?]')) ")
# Words and column names for age and family status.
_PROTECTED_MENTION = re.compile(
    r"\b(age|aged|years old|date of birth|famil(y|ies)|marital|marriage|married|spouse|"
    r"widow(ed)?|child(ren)?|dependants?|dependents?)\b|" + "|".join(sorted(PROTECTED_FEATURES)),
    re.IGNORECASE,
)
_QUOTE_MARKS = str.maketrans(dict.fromkeys('"\u201c\u201d\u2018\u2019', "'"))


class Reason(BaseModel):
    label: str
    direction: Literal["raises risk", "lowers risk"]


def build_reasons(explanation: Explanation) -> list[Reason]:
    """Label the top SHAP factors, in their order, leaving out the protected ones."""
    return [
        Reason(label=feature_label(item.feature), direction=item.direction)
        for item in explanation.top_features
        if item.feature not in PROTECTED_FEATURES
    ]


def build_prompt(probability: float, reasons: list[Reason], hits: list[Hit]) -> str:
    excerpts = "\n\n".join(
        f'<excerpt id="{hit.chunk.id}">\n{hit.chunk.text}\n</excerpt>' for hit in hits
    )
    factors = "\n".join(f"Factor: {item.label} ({item.direction})" for item in reasons)
    return (
        f"{excerpts}\n\n"
        f"Estimated probability of default: {probability:.1%}\n\n"
        f"Factor list:\n{factors}\n\n"
        "Write the factor lines, then quote the policy sentences that apply to this probability "
        "and to giving reasons."
    )


def _normalize(text: str) -> str:
    # Models swap quote marks when they quote text that has its own.
    return " ".join(text.split()).translate(_QUOTE_MARKS)


def _quotable(text: str) -> set[str]:
    """Return every run of consecutive whole sentences."""
    sentences = _SENTENCE_END.split(_normalize(text))
    count = len(sentences)
    return {" ".join(sentences[i:j]) for i in range(count) for j in range(i + 1, count + 1)}


def validate_reply(reply: str, reasons: list[Reason], hits: list[Hit]) -> Answer:
    """Accept a reply only if every line can be traced to a reason or a retrieved chunk.

    A factor line must match a reason, label and direction. A policy line must name a retrieved
    chunk and quote whole sentences of it, so that a cut sentence cannot change its meaning.
    A reply that names age or family status is rejected, even inside a quote.
    At least one policy line is required. A reply that fails is replaced by "insufficient evidence".
    """
    rejected = Answer(text=INSUFFICIENT_EVIDENCE, citations=[])
    allowed = {(item.label, item.direction) for item in reasons}
    if _PROTECTED_MENTION.search(reply):
        return rejected
    quotable = {hit.chunk.id: _quotable(hit.chunk.text) for hit in hits}
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    citations: list[str] = []
    for line in lines:
        if factor := _FACTOR_LINE.fullmatch(line):
            if (factor[1], factor[2]) not in allowed:
                return rejected
        elif policy := _POLICY_LINE.fullmatch(line):
            chunk_id, quote = policy[1], policy[2]
            if _normalize(quote) not in quotable.get(chunk_id, set()):
                return rejected
            citations.append(chunk_id)
        else:
            return rejected
    if not citations:
        return rejected
    # Small models tend to repeat the same quote after every factor.
    text = "\n".join(dict.fromkeys(lines))
    return Answer(text=text, citations=list(dict.fromkeys(citations)))


def explain_with_policy(
    probability: float, reasons: list[Reason], hits: list[Hit], llm: LLMClient
) -> Answer:
    reply = llm.complete(SYSTEM_PROMPT, build_prompt(probability, reasons, hits))
    return validate_reply(reply, reasons, hits)
