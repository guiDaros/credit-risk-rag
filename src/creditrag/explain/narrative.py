"""Reasons chosen by code, and the checked text a language model writes around them.

The model may only copy factor labels and quote whole sentences of the chunks that hold a
decision-level rule. No policy rule is about a single factor, so no quote is ever tied to one.
Free text cannot be checked, so any other line rejects the whole reply.
"""

import re
from typing import Literal, NamedTuple

from pydantic import BaseModel

from creditrag.explain import Explanation
from creditrag.explain.labels import PROTECTED_FEATURES, feature_label
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE, Answer
from creditrag.rag.chunking import Chunk
from creditrag.rag.index import RagError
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

# The fictional policy's cut-off (policy-05#2): above it the application is declined.
DECLINE_ABOVE = 0.20
NO_USABLE_REASON = (
    "No usable reason for a decline: no unprotected factor with a clear meaning raises the risk. "
    "A person must review this application."
)


class DecisionRule(NamedTuple):
    chunk_id: str
    # Chunk ids depend on position, so the heading is checked too.
    heading: str
    only_when_declined: bool


# The only policy chunks `/explain` may quote.
DECISION_RULES = {
    "decline cut-off": DecisionRule("policy-05#2", "Score cut-offs", only_when_declined=False),
    "adverse decision notice": DecisionRule(
        "policy-04#2", "Content of the notice", only_when_declined=True
    ),
}
RULES_HEADING = "Decision rules:"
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
    # False for a label that does not say what to look at, such as an external score.
    specific: bool


def build_reasons(explanation: Explanation) -> list[Reason]:
    """Label the top SHAP factors, in their order, leaving out the protected ones."""
    labels = [
        (feature_label(item.feature), item.direction)
        for item in explanation.top_features
        if item.feature not in PROTECTED_FEATURES
    ]
    return [
        Reason(label=label.text, direction=direction, specific=label.specific)
        for label, direction in labels
    ]


def lacks_decline_reason(probability: float, reasons: list[Reason]) -> bool:
    """Whether the policy declines the application and no reason can be given for it.

    A reason is usable if it raises the risk and is specific: the policy requires reasons that are
    specific, so an external score, the type of loan or the social circle is not enough.
    """
    return probability > DECLINE_ABOVE and not any(
        item.direction == "raises risk" and item.specific for item in reasons
    )


def check_decision_rules(chunks: list[Chunk]) -> None:
    """Raise RagError unless every mapped rule is where the mapping says."""
    headings = {chunk.id: chunk.heading for chunk in chunks}
    for name, rule in DECISION_RULES.items():
        if headings.get(rule.chunk_id) != rule.heading:
            raise RagError(
                f"the {name} rule is not at {rule.chunk_id} ({rule.heading}) in the index "
                "(run `creditrag rag index`, or update DECISION_RULES)"
            )


def decision_chunks(probability: float, chunks: list[Chunk]) -> list[Chunk]:
    """Return the chunks of the rules that apply: the notice rule only applies to a decline."""
    by_id = {chunk.id: chunk for chunk in chunks}
    return [
        by_id[rule.chunk_id]
        for rule in DECISION_RULES.values()
        if probability > DECLINE_ABOVE or not rule.only_when_declined
    ]


def build_prompt(probability: float, reasons: list[Reason], chunks: list[Chunk]) -> str:
    excerpts = "\n\n".join(
        f'<excerpt id="{chunk.id}">\n{chunk.text}\n</excerpt>' for chunk in chunks
    )
    factors = "\n".join(f"Factor: {item.label} ({item.direction})" for item in reasons)
    return (
        f"{excerpts}\n\n"
        f"Estimated probability of default: {probability:.1%}\n\n"
        f"Factor list:\n{factors}\n\n"
        "Write the factor lines, then quote the policy sentences that apply to this probability."
    )


def _normalize(text: str) -> str:
    # Models swap quote marks when they quote text that has its own.
    return " ".join(text.split()).translate(_QUOTE_MARKS)


def _quotable(text: str) -> set[str]:
    """Return every run of consecutive whole sentences."""
    sentences = _SENTENCE_END.split(_normalize(text))
    count = len(sentences)
    return {" ".join(sentences[i:j]) for i in range(count) for j in range(i + 1, count + 1)}


def validate_reply(reply: str, reasons: list[Reason], chunks: list[Chunk]) -> Answer:
    """Accept a reply only if every line can be traced to a reason or one of the chunks.

    A factor line must match a reason, label and direction. A policy line must name one of the
    chunks and quote whole sentences of it, so that a cut sentence cannot change its meaning.
    A reply that names age or family status is rejected, even inside a quote.
    At least one policy line is required. A reply that fails is replaced by "insufficient evidence".

    The accepted text lists the factors first and the quotes after them, under their own heading,
    whatever order the model wrote them in.
    """
    rejected = Answer(text=INSUFFICIENT_EVIDENCE, citations=[])
    allowed = {(item.label, item.direction) for item in reasons}
    if _PROTECTED_MENTION.search(reply):
        return rejected
    quotable = {chunk.id: _quotable(chunk.text) for chunk in chunks}
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    factors: list[str] = []
    quotes: list[str] = []
    citations: list[str] = []
    for line in lines:
        # The heading is added by the code; a model that writes it too is not wrong.
        if line == RULES_HEADING:
            continue
        if factor := _FACTOR_LINE.fullmatch(line):
            if (factor[1], factor[2]) not in allowed:
                return rejected
            factors.append(line)
        elif policy := _POLICY_LINE.fullmatch(line):
            chunk_id, quote = policy[1], policy[2]
            if _normalize(quote) not in quotable.get(chunk_id, set()):
                return rejected
            quotes.append(line)
            citations.append(chunk_id)
        else:
            return rejected
    if not citations:
        return rejected
    # Small models tend to repeat the same quote after every factor.
    text = "\n".join([*dict.fromkeys(factors), RULES_HEADING, *dict.fromkeys(quotes)])
    return Answer(text=text, citations=list(dict.fromkeys(citations)))


def explain_with_policy(
    probability: float, reasons: list[Reason], chunks: list[Chunk], llm: LLMClient
) -> Answer:
    """Ask for the text. `chunks` are those from `decision_chunks`."""
    reply = llm.complete(SYSTEM_PROMPT, build_prompt(probability, reasons, chunks))
    return validate_reply(reply, reasons, chunks)
