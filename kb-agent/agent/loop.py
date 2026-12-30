"""Цикл агента ЛР 1, у якому середовищем стала база знань (лістинг 1.21).

Від лістингу збережено три ліміти з ЛР 1 (кроки, дії, виклики LLM),
змінено їх значення під базу знань:
MAX_STEPS     = 8 (як у лістингу 1.21): порівняння трьох тем потребує трьох
                пошуків і, можливо, read_note, плюс finish і запас на помилку.
MAX_ACTIONS   = 6 - дії над базою знань (search_knowledge, read_note):
                3 пошуки + 1 переформулювання + 2 read_note.
MAX_LLM_CALLS = 8 - один крок = один виклик LLM, тому збігається з MAX_STEPS.
"""
import time
from collections.abc import Callable

from kb.tools import KnowledgeTools

from .errors import DecisionError
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_decision

MAX_STEPS = 8
MAX_ACTIONS = 6
MAX_LLM_CALLS = 8
MAX_OBSERVATION_CHARS = 6000   # довгі спостереження обрізаємо: економія токенів

# Функцію рішень передають параметром: у тестах її замінює сценарій без LLM
DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState, tools: KnowledgeTools,
                   max_actions: int = MAX_ACTIONS) -> str | None:
    """Dispatcher: перевірене рішення -> виклик методу бази знань."""
    action, args = decision["action"], decision["arguments"]
    if action == "finish":
        state.final_answer = args["answer"]
        state.finished = True
        state.stop_reason = "finish"
        return None
    if action in ("search_knowledge", "read_note"):
        if state.actions >= max_actions:
            return (f"LIMIT: action budget ({max_actions}) is exhausted; "
                    "call finish with the facts you already have.")
        state.actions += 1
        if action == "search_knowledge":
            return tools.search_knowledge(args["query"], args.get("tag"))
        return tools.read_note(args["path"])
    raise DecisionError(f"no handler for action {action!r}")


def print_step(record: dict) -> None:
    print(f"\nSTEP {record['step']}")
    print(f"  ACTION: {record['action']} {record['arguments'] or ''}")
    if record.get("decision_summary"):
        print(f"  DECISION: {record['decision_summary']}")
    if record["observation"] is not None:
        first = record["observation"].splitlines()[0][:110]
        print(f"  OBSERVATION: {first} ... ({len(record['observation'])} chars)")


def stop(state: AgentState, reason: str, limit: int) -> None:
    state.finished = True
    state.stop_reason = reason
    state.final_answer = (f"Агент зупинився: вичерпано ліміт {reason} ({limit}) "
                          "без фінальної відповіді.")


def run_agent(goal: str, tools: KnowledgeTools, decide: DecideFn = get_decision,
              max_steps: int = MAX_STEPS, max_actions: int = MAX_ACTIONS,
              max_llm_calls: int = MAX_LLM_CALLS) -> AgentState:
    state = AgentState(goal=goal)
    while not state.finished:
        # EVALUATE (бюджет): ліміти перевіряють до нового виклику LLM
        if state.step >= max_steps:
            stop(state, "max_steps", max_steps)
            break
        if state.llm_calls >= max_llm_calls:
            stop(state, "max_llm_calls", max_llm_calls)
            break

        state.step += 1
        record: dict = {"step": state.step}
        decision: dict | None = None
        started = time.perf_counter()
        try:
            state.llm_calls += 1                                         # OBSERVE + REASON
            decision = decide(state.goal, state.observations, state.step, max_steps)
            validate_decision(decision)                                  # VALIDATE
            observation = execute_action(decision, state, tools, max_actions)  # ACT
            record.update(action=decision["action"],
                          arguments=decision["arguments"],
                          decision_summary=decision.get("decision_summary", ""))
        except DecisionError as exc:
            # Помилка стає спостереженням, і модель отримує шанс виправитися
            observation = f"ERROR: {exc}"
            record.update(action="rejected", arguments=None,
                          decision_summary="", rejected=decision)

        if observation is not None and len(observation) > MAX_OBSERVATION_CHARS:
            observation = observation[:MAX_OBSERVATION_CHARS] + "\n[...truncated]"
        record["observation"] = observation
        record["seconds"] = round(time.perf_counter() - started, 2)
        state.trace.append(record)
        if observation is not None:
            state.observations.append(observation)                       # UPDATE STATE
        print_step(record)
    return state
