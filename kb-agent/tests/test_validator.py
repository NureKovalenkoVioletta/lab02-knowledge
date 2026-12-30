"""Guardrail: простір дій агента з базою знань (лістинг 1.19)."""
import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision


def test_valid_decisions_pass():
    validate_decision({"action": "search_knowledge", "arguments": {"query": "ETag"}})
    validate_decision({"action": "search_knowledge",
                       "arguments": {"query": "ETag", "tag": "versioning"}})
    validate_decision({"action": "search_knowledge", "arguments": {"query": "ETag", "tag": None}})
    validate_decision({"action": "read_note", "arguments": {"path": "Коди стану/X.md"}})
    validate_decision({"action": "finish", "arguments": {"answer": "Відповідь"}})


@pytest.mark.parametrize("decision, message", [
    ({"action": "delete_note", "arguments": {"path": "x"}}, "unknown action"),
    ({"action": "read_note", "arguments": "x"}, "must be a JSON object"),
    ({"action": "search_knowledge", "arguments": {}}, "missing arguments"),
    ({"action": "read_note", "arguments": {"path": "x", "mode": "w"}}, "unexpected arguments"),
    ({"action": "finish", "arguments": {"answer": "  "}}, "non-empty string"),
])
def test_invalid_decisions_are_rejected(decision, message):
    with pytest.raises(DecisionError, match=message):
        validate_decision(decision)
