"""Дії агента над базою знань (лістинг 1.29)."""
from kb.tools import KnowledgeTools


def test_search_returns_fragments_with_sources(tools):
    result = tools.search_knowledge("If-Match ETag 412 Precondition Failed")
    assert result.startswith("<fragment")
    assert 'source="[[409 Conflict і 412 Precondition Failed#' in result


def test_threshold_gives_not_found(tools):
    strict = KnowledgeTools(tools.store, tools.vault, max_distance=0.01)
    assert strict.search_knowledge("рецепт борщу").startswith("NOT_FOUND")


def test_read_note_and_errors(tools):
    assert 'path="Версіонування/Семантичне версіонування.md"' in tools.read_note(
        "Семантичне версіонування")
    assert tools.read_note("Неіснуюча").startswith("NOT_FOUND")
    assert tools.read_note("../../.ssh/id_rsa").startswith("ERROR")
