"""Експеримент (Крок 13): 5 запитів типів A–E × oneshot / rag / agent.

Ті самі функції, що й у main.py, викликаються для всіх 15 комбінацій,
результати зберігаються в eval/experiment_results.json, трасування агента - у traces/.
Якщо сервер Gemini тимчасово відповідає 503/429, виклик повторюється з паузою
(кількість повторів записується в api_retries). Результати зберігаються після
кожного запуску; повторний старт пропускає вже виконані комбінації.
Запуск: uv run python -m eval.run_experiment
"""
import json
import time
from pathlib import Path

from google.genai import errors

from agent.loop import run_agent
from agent.reasoning import MODEL, get_client, get_decision
from baseline import RAG_TEMPLATE, one_shot_answer
from eval.citations import check_citations
from kb.tools import build_tools
from main import save_trace

QUERIES = [
    ("A", "Яке поле в документі OpenAPI задає версію самого API?"),
    ("B", "Як обрати код помилки і формат тіла відповіді для конфлікту версій ресурсу?"),
    ("C", "Перелічи всі правила нашої політики версіонування API і коротко поясни кожне."),
    ("D", "Що таке HATEOAS і як його реалізувати в REST API?"),
    ("E", "За скільки днів до дати Sunset ми надсилаємо інтеграторам лист?"),
]
RESULTS = Path("eval/experiment_results.json")
PAUSE = 5                    # с між запусками: запас для ліміту запитів за хвилину
BACKOFF = (15, 30, 60, 120)  # с очікування перед повтором після 503/429

retries = 0


def with_retry(fn):
    """Повторює виклик Gemini, якщо сервер тимчасово перевантажений (503) або ліміт (429)."""
    def wrapper(*args, **kwargs):
        global retries
        for wait in (*BACKOFF, None):
            try:
                return fn(*args, **kwargs)
            except (errors.ServerError, errors.ClientError) as exc:
                if wait is None or getattr(exc, "code", None) not in (429, 500, 503):
                    raise
                retries += 1
                print(f"   [Gemini {exc.code}: повтор через {wait} с]")
                time.sleep(wait)
    return wrapper


def main() -> None:
    global retries
    tools = build_tools()
    embedder = tools.store.embedder
    rows = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []
    done = {(r["type"], r["mode"]) for r in rows}
    for qtype, query in QUERIES:
        for mode in ("oneshot", "rag", "agent"):
            if (qtype, mode) in done:
                continue
            print(f"\n===== {qtype} | {mode} | {query}")
            retries, embed_before = 0, embedder.calls
            started = time.perf_counter()
            trace_path, observations = None, []
            if mode == "oneshot":
                answer, llm_calls = with_retry(one_shot_answer)(query), 1
            elif mode == "rag":
                fragments = tools.search_knowledge(query)
                observations = [fragments]
                generate = with_retry(get_client().models.generate_content)
                answer = generate(model=MODEL, contents=RAG_TEMPLATE.format(
                    fragments=fragments, question=query)).text
                llm_calls = 1
            else:
                state = run_agent(query, tools, decide=with_retry(get_decision))
                answer, llm_calls = state.final_answer, state.llm_calls
                observations = [r["observation"] for r in state.trace if r["observation"]]
                trace_path = str(save_trace(state, embedder.calls - embed_before))
            seconds = round(time.perf_counter() - started, 2)
            rows.append({
                "type": qtype, "query": query, "mode": mode, "model": MODEL,
                "answer": answer, "llm_calls": llm_calls, "api_retries": retries,
                "embedding_calls": embedder.calls - embed_before, "seconds": seconds,
                "citations": check_citations(answer, observations), "trace": trace_path,
            })
            RESULTS.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"--- answer:\n{answer}\n--- llm {llm_calls}, retries {retries}, embed "
                  f"{rows[-1]['embedding_calls']}, {seconds} s, citations {rows[-1]['citations']}")
            time.sleep(PAUSE)
    print("\nТип | режим   | LLM | повт | емб | час, с | посилань дійсних/усього")
    for r in sorted(rows, key=lambda r: (r["type"], ("oneshot", "rag", "agent").index(r["mode"]))):
        c = r["citations"]
        print(f" {r['type']}  | {r['mode']:<7} | {r['llm_calls']:>3} | {r['api_retries']:>4} | "
              f"{r['embedding_calls']:>3} | {r['seconds']:>6} | {c['valid']}/{c['cited']}")
    print(f"\nsaved: {RESULTS}")


if __name__ == "__main__":
    main()
