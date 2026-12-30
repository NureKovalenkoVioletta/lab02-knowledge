"""П.13: порівняння трьох моделей ембедингів на контрольному наборі.

Для кожної моделі - окрема колекція в chroma_data, той самий набір
eval/retrieval_set.json, ті самі фрагменти. Метрики: hit@4, MRR, проміжок між
запитами в базі й поза нею, хибні прийняття при порозі 0.35 і при власному порозі
моделі (середина проміжку). Результат: eval/embedders_results.json.
Запуск: uv run python -m eval.compare_embedders
"""
import json
import time
from pathlib import Path

from google.genai import errors

from eval.eval_retrieval import SET_PATH, evaluate
from kb.config import load_config
from kb.embedder import ChromaDefaultEmbedder, Gemini2Embedder, GeminiEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore, make_client

K = 4
OUR_THRESHOLD = 0.35
BACKOFF = (20, 40, 80)


class Retrying:
    """Обгортка: повторює виклик ембедингів після 429/503 (ліміт або перевантаження)."""

    def __init__(self, inner):
        self.inner, self.name = inner, inner.name

    @property
    def calls(self):
        return self.inner.calls

    def _call(self, fn, *args):
        for wait in (*BACKOFF, None):
            try:
                return fn(*args)
            except (errors.ClientError, errors.ServerError) as exc:
                if wait is None or getattr(exc, "code", None) not in (429, 500, 503):
                    raise
                print(f"   [{exc.code}: повтор через {wait} с]")
                time.sleep(wait)

    def embed_documents(self, texts):
        return self._call(self.inner.embed_documents, texts)

    def embed_query(self, text):
        return self._call(self.inner.embed_query, text)


def main() -> None:
    cfg = load_config()
    client = make_client(cfg)
    cases = json.loads(SET_PATH.read_text(encoding="utf-8"))
    models = [
        ("kb_cmp_minilm", ChromaDefaultEmbedder()),
        ("kb_cmp_gemini001", GeminiEmbedder("gemini-embedding-001", 768)),
        ("kb_cmp_gemini2", Gemini2Embedder(768)),
    ]
    summary = []
    for collection, embedder in models:
        print(f"\n===== {embedder.name} -> {collection}")
        store = KnowledgeStore(Retrying(embedder), collection, client=client)
        started = time.perf_counter()
        report = index_vault(cfg.vault_path, store, cfg.chunk_chars)
        print(f"index: {report}; {store.count()} chunks; {time.perf_counter() - started:.1f} s")
        result = evaluate(store, cases, K, OUR_THRESHOLD)
        inside = [r["best_distance"] for r in result["rows"] if r["expected"]]
        outside = [r["best_distance"] for r in result["rows"] if not r["expected"]]
        gap = round(min(outside) - max(inside), 3)
        own = round((min(outside) + max(inside)) / 2, 3)
        own_fa = sum(d <= own for d in outside)
        for r in result["rows"]:
            print(f"{str(r['rank']):>4} {r['best_distance']} {r['query']}")
        line = {"model": embedder.name, "collection": collection, "chunks": store.count(),
                "hit_at_4": result["hit_at_k"], "mrr": result["mrr"],
                "max_in_scope": max(inside), "min_out_of_scope": min(outside), "gap": gap,
                "false_accepts_at_0.35": result["out_of_scope_accepted"],
                "own_threshold": own, "false_accepts_at_own": own_fa,
                "embedding_calls": embedder.calls, "rows": result["rows"]}
        summary.append(line)
        print(f"hit@4 {line['hit_at_4']}, MRR {line['mrr']}, max in {max(inside)}, "
              f"min out {min(outside)}, gap {gap}, FA@0.35 {line['false_accepts_at_0.35']}")
    Path("eval/embedders_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nмодель                     | hit@4 | MRR   | max у базі | min поза | проміжок | ХП@0.35 | власний поріг | ХП@власн.")
    for s in summary:
        print(f"{s['model']:<26} | {s['hit_at_4']:<5} | {s['mrr']:<5} | {s['max_in_scope']:<10} | "
              f"{s['min_out_of_scope']:<8} | {s['gap']:<8} | {s['false_accepts_at_0.35']:<7} | "
              f"{s['own_threshold']:<13} | {s['false_accepts_at_own']}")
    print("\nsaved: eval/embedders_results.json")


if __name__ == "__main__":
    main()
