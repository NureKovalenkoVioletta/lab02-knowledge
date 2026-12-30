"""Цикл агента з базою знань без звернень до LLM: рішення задає сценарій (лістинг 1.30)."""
from agent.loop import run_agent


def scripted(decisions):
    queue = iter(decisions)
    return lambda goal, observations, step, max_steps: next(queue)


def test_search_read_finish(tools):
    decide = scripted([
        {"action": "search_knowledge", "arguments": {"query": "заголовки Deprecation і Sunset"}},
        {"action": "read_note", "arguments": {"path": "Версіонування/Застарівання API.md"}},
        {"action": "finish", "arguments": {"answer": "Sunset ... [[Застарівання API]]"}},
    ])
    state = run_agent("Як попередити про вимкнення версії?", tools, decide=decide)
    assert state.stop_reason == "finish" and state.llm_calls == 3 and state.actions == 2
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith("<note")


def test_rejected_action_becomes_observation(tools):
    decide = scripted([
        {"action": "delete_note", "arguments": {"path": "Коди стану/Формат помилок Problem Details.md"}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    state = run_agent("Тест", tools, decide=decide)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "Коди стану" / "Формат помилок Problem Details.md").exists()


def test_max_steps(tools):
    endless = lambda *a: {"action": "search_knowledge", "arguments": {"query": "ETag"}}
    state = run_agent("Цикл", tools, decide=endless, max_steps=3)
    assert state.stop_reason == "max_steps" and state.step == 3


def test_action_budget_returns_limit(tools):
    # ліміт дій з ЛР 1 збережено: після вичерпання бюджету модель отримує LIMIT
    endless = lambda *a: {"action": "search_knowledge", "arguments": {"query": "ETag"}}
    state = run_agent("Бюджет", tools, decide=endless, max_steps=4, max_actions=2)
    assert state.actions == 2
    assert state.observations[2].startswith("LIMIT")
