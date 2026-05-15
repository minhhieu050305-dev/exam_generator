"""Two-pass MCQ verification (Phase C step C3).

The contract: when the marked-correct option is NOT the right answer to
the prompt, `verify_mcq` returns `consistent=False`. The generator then
regenerates up to MCQ_VERIFY_MAX_ATTEMPTS times, and after the budget is
exhausted, flags the question instead of crashing the paper.
"""
from __future__ import annotations

from src.generator import FakeLLM, MCQ_VERIFY_MAX_ATTEMPTS
from src.llm.verify import VerifyResult, verify_mcq
from src.schemas import MCQOption, Question


# ----------------------------------------------------------------------
# Hand-crafted question with a planted bug: the prompt asks "what does
# softmax do?" but option A (which is marked is_correct=True) describes
# ReLU. A working verifier must catch this.
# ----------------------------------------------------------------------
BROKEN_MCQ = Question(
    id="broken-1",
    section="MCQ",
    topic_id=2,
    prompt="A network's final layer outputs raw values like [2.1, 0.4, -1.3]. "
           "Which operation converts these into a probability distribution?",
    reference_answer="ReLU clips negatives to zero",
    marks=4,
    explanation="...",
    options=[
        # Marked as correct but it's actually wrong for the prompt.
        MCQOption(label="A", text="ReLU clips negatives to zero",
                  is_correct=True, distractor_reason=None),
        MCQOption(label="B", text="Softmax exponentiates and normalises",
                  is_correct=False,
                  distractor_reason="This is actually the right answer; the option marked correct (A) is wrong."),
        MCQOption(label="C", text="BatchNorm normalises across the batch",
                  is_correct=False,
                  distractor_reason="BatchNorm operates on a different axis."),
        MCQOption(label="D", text="Skip connections preserve features",
                  is_correct=False,
                  distractor_reason="Skip connections are an architectural pattern, not an output operation."),
    ],
)

# What a competent verifier would return on the broken MCQ.
VERIFIER_PICKS_B = {
    "correct_label": "B",
    "confidence": 0.95,
    "reason": "Softmax is the operation that converts logits into a probability distribution.",
}

# What a competent verifier returns on a well-formed MCQ (picks A, which is marked correct).
VERIFIER_PICKS_A = {
    "correct_label": "A",
    "confidence": 0.92,
    "reason": "A correctly describes the operation in question.",
}

# Low-confidence response — even if labels match, must fail consistency.
VERIFIER_LOW_CONFIDENCE = {
    "correct_label": "A",
    "confidence": 0.4,
    "reason": "Uncertain — multiple options look plausible.",
}


def test_verify_catches_planted_broken_mcq():
    """The single deliverable for slice C2: a planted-broken MCQ is caught."""
    verify_fake = FakeLLM(response=VERIFIER_PICKS_B)
    result = verify_mcq(BROKEN_MCQ, verify_fake)

    assert isinstance(result, VerifyResult)
    assert result.consistent is False
    assert result.picked_label == "B"
    assert result.expected_label == "A"
    assert result.confidence >= 0.9
    assert "probability distribution" in result.reason.lower()


def test_verify_passes_well_formed_mcq():
    """A consistent MCQ + confident verifier -> consistent=True."""
    verify_fake = FakeLLM(response=VERIFIER_PICKS_A)
    result = verify_mcq(BROKEN_MCQ, verify_fake)  # same question, but verifier agrees with A
    assert result.consistent is True
    assert result.picked_label == "A" == result.expected_label


def test_verify_rejects_low_confidence_even_when_label_matches():
    """Confidence floor (0.7) holds even when labels agree."""
    verify_fake = FakeLLM(response=VERIFIER_LOW_CONFIDENCE)
    result = verify_mcq(BROKEN_MCQ, verify_fake)
    assert result.consistent is False
    assert result.picked_label == result.expected_label
    assert result.confidence < 0.7


def test_verify_request_strips_is_correct_from_payload():
    """The verifier must not see which option was marked correct — that's
    the whole point. Inspect the recorded user message."""
    verify_fake = FakeLLM(response=VERIFIER_PICKS_A)
    verify_mcq(BROKEN_MCQ, verify_fake)
    assert len(verify_fake.calls) == 1
    user_msg = verify_fake.calls[0]["user"]
    assert "is_correct" not in user_msg
    assert "distractor_reason" not in user_msg


def test_verify_routed_through_verify_mcq_task_name():
    """Confirms the task key matches the profile entry."""
    verify_fake = FakeLLM(response=VERIFIER_PICKS_A)
    verify_mcq(BROKEN_MCQ, verify_fake)
    assert verify_fake.calls[0]["task"] == "verify_mcq"


def test_verify_passes_response_schema_for_local_json_constraints():
    class RecordingVerifier:
        def __init__(self):
            self.kwargs = None

        def complete_json(self, **kwargs):
            self.kwargs = kwargs
            return VERIFIER_PICKS_A

    verifier = RecordingVerifier()
    verify_mcq(BROKEN_MCQ, verifier)

    schema = verifier.kwargs["response_schema"]
    assert schema["required"] == ["correct_label", "confidence", "reason"]
    assert schema["properties"]["correct_label"]["enum"] == ["A", "B", "C", "D"]


def test_verify_audit_summary_is_loggable():
    fake = FakeLLM(response=VERIFIER_PICKS_B)
    result = verify_mcq(BROKEN_MCQ, fake)
    summary = result.audit_summary()
    assert "verify=fail" in summary
    assert "picked=B" in summary
    assert "expected=A" in summary
    assert "confidence=0.95" in summary
