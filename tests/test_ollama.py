"""OllamaLLM via mocked OpenAI client.

Each test injects a fake OpenAI client into `OllamaLLM(client=...)` so no
network call is made. The fake replays a scripted list of responses, so we
can exercise the retry path as well as the happy path.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.config import Course
from src.generator import generate
from src.llm import OllamaLLM
from src.llm.factory import make_llm
from src.schemas import MCQOption, Question


# A correct, schema-valid MCQ response Ollama would return for an MCQ prompt.
MCQ_JSON = """\
{
  "prompt": "A neural network's final layer outputs raw values like [2.1, 0.4, -1.3]. Which operation converts these into class probabilities?",
  "options": [
    {"label": "A", "text": "Softmax", "is_correct": true, "distractor_reason": null},
    {"label": "B", "text": "ReLU", "is_correct": false, "distractor_reason": "ReLU clips negatives to zero but does not normalise to a probability distribution."},
    {"label": "C", "text": "Cross-entropy loss", "is_correct": false, "distractor_reason": "Cross-entropy is the loss that consumes softmax outputs, not the operation that produces them."},
    {"label": "D", "text": "Batch normalisation", "is_correct": false, "distractor_reason": "BatchNorm normalises across the batch dimension, not into a probability distribution."}
  ],
  "explanation": "Softmax exponentiates each logit and divides by the sum, producing values in (0,1) that sum to 1 — the standard way to convert raw network outputs into class probabilities."
}
"""


def _fake_openai_client(*contents: str) -> MagicMock:
    """Build a MagicMock that returns the supplied JSON strings in order."""
    client = MagicMock()
    responses = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c))])
        for c in contents
    ]
    client.chat.completions.create.side_effect = responses
    return client


def test_ollama_returns_mcq_dict_validating_against_schema():
    client = _fake_openai_client(MCQ_JSON)
    llm = OllamaLLM(client=client, model="qwen2.5:7b-instruct")

    resp = llm.complete_json(system="...", user="...", model="qwen2.5:7b-instruct")

    # 1. It's a dict with the keys the schema wants.
    assert isinstance(resp, dict)
    assert set(resp) >= {"prompt", "options", "explanation"}

    # 2. Each option deserialises into a valid MCQOption.
    options = [MCQOption(**o) for o in resp["options"]]
    assert len(options) == 4
    correct = [o for o in options if o.is_correct]
    assert len(correct) == 1
    assert all(o.distractor_reason for o in options if not o.is_correct)


def test_ollama_response_validates_as_full_question(demo_course: Course):
    """The full generator path: Ollama JSON -> validated Question."""
    client = _fake_openai_client(MCQ_JSON)
    llm = OllamaLLM(client=client)

    q = generate(
        course=demo_course, seed_id="T2-Q1", section="MCQ",
        mode="rephrase", marks=4, llm=llm, verify=False,
    )
    assert isinstance(q, Question)
    assert q.section == "MCQ"
    assert len(q.options) == 4
    assert q.reference_answer == "Softmax"


def test_ollama_retries_on_malformed_json_then_succeeds():
    """First call returns prose; OllamaLLM nudges the model and the second
    call returns valid JSON."""
    client = _fake_openai_client(
        "Sure! Here is the MCQ:\n\nA neural network ...",  # malformed
        MCQ_JSON,                                          # corrected retry
    )
    llm = OllamaLLM(client=client)
    resp = llm.complete_json(system="...", user="...", model="m", max_retries=2)
    assert resp["options"][0]["label"] == "A"
    # Two HTTP calls = one initial + one retry.
    assert client.chat.completions.create.call_count == 2


def test_ollama_raises_after_max_retries():
    client = _fake_openai_client("not json", "still not json", "nope")
    llm = OllamaLLM(client=client)
    with pytest.raises(ValueError):
        llm.complete_json(system="...", user="...", model="m", max_retries=2)


def test_ollama_passes_schema_when_strict_mode_on():
    client = _fake_openai_client(MCQ_JSON)
    llm = OllamaLLM(client=client, strict_schema=True)
    schema = Question.model_json_schema()

    llm.complete_json(system="...", user="...", model="m", response_schema=schema)

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["format"] == schema


def test_ollama_uses_plain_json_mode_when_strict_off():
    client = _fake_openai_client(MCQ_JSON)
    llm = OllamaLLM(client=client, strict_schema=False)

    llm.complete_json(system="...", user="...", model="m",
                      response_schema={"unused": True})

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["format"] == "json"


def test_factory_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "bogus")
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        make_llm()


def test_factory_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    # Avoid actually connecting to localhost during construction.
    monkeypatch.setattr("src.llm.factory.OllamaLLM",
                        lambda *a, **kw: SimpleNamespace(name="ollama"))
    llm = make_llm()
    assert llm.name == "ollama"
