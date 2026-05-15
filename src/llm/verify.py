"""Two-pass MCQ verification.

After every generated MCQ, ask the model: "given this question, which of
A/B/C/D is correct?" If the model's pick disagrees with the option we
marked `is_correct=true` — or its confidence is below the threshold — the
question is bad and we regenerate.

Why this works: the verification call is doing a much narrower task
(*answer this 4-option MCQ*) than generation was (*invent a question and
plausible distractors that test the same concept*). The narrow task gets
a much higher success rate on the same model, so disagreements between
the two passes are a strong signal that the generated question is
internally inconsistent — typically the prompt and the marked-correct
option are about subtly different things.

Costs ~200 tokens per question (~0.0001¢ on Haiku / free on Groq).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from ..schemas import Question

VERIFY_SYSTEM = """\
You verify multiple-choice exam questions.

Given a question with four labelled options, identify which option correctly
answers the question. Treat this as a normal MCQ — pick the BEST option, not
just the first reasonable one.

Return ONLY a JSON object with this exact shape:

{
  "correct_label": "A" | "B" | "C" | "D",
  "confidence": <float in [0.0, 1.0]>,
  "reason": "<one sentence: why this option is correct and the others are not>"
}

No prose outside the JSON. No markdown fences."""

VERIFY_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["correct_label", "confidence", "reason"],
    "properties": {
        "correct_label": {"type": "string", "enum": ["A", "B", "C", "D"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "reason": {"type": "string"},
    },
}


@dataclass(frozen=True)
class VerifyResult:
    consistent: bool        # picked label == marked-correct label AND confidence >= threshold
    picked_label: str       # what the verifier chose
    expected_label: str     # what the generated MCQ marked as is_correct
    confidence: float       # verifier-reported confidence
    reason: str             # verifier's one-sentence justification

    def audit_summary(self) -> str:
        status = "ok" if self.consistent else "fail"
        return (
            f"verify={status}  picked={self.picked_label}  "
            f"expected={self.expected_label}  confidence={self.confidence:.2f}"
        )


def _format_payload(q: Question) -> str:
    """Strip the is_correct + distractor_reason fields the model shouldn't see."""
    assert q.options is not None
    payload = {
        "prompt": q.prompt,
        "options": [
            {"label": o.label, "text": o.text} for o in q.options
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def verify_mcq(
    question: Question,
    llm,
    *,
    min_confidence: float = 0.7,
    task: str = "verify_mcq",
) -> VerifyResult:
    """Run the verification pass. Routed through `task=verify_mcq` so the
    profile can pick a cheap fast model (Groq free-tier, Haiku) regardless
    of which provider produced the original question."""
    if question.section != "MCQ":
        raise ValueError(f"verify_mcq called on a {question.section} question")
    assert question.options is not None

    resp = llm.complete_json(
        system=VERIFY_SYSTEM,
        user=f"Question to verify:\n{_format_payload(question)}",
        task=task,
        temperature=0.0,
        response_schema=VERIFY_RESPONSE_SCHEMA,
    )

    expected_label = next(o.label for o in question.options if o.is_correct)
    picked = str(resp.get("correct_label", "")).strip().upper()
    confidence = float(resp.get("confidence", 0.0))
    reason = str(resp.get("reason", "")).strip()

    consistent = (picked == expected_label) and (confidence >= min_confidence)
    return VerifyResult(
        consistent=consistent,
        picked_label=picked,
        expected_label=expected_label,
        confidence=confidence,
        reason=reason,
    )
