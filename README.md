# lab02-knowledge

Лабораторна робота № 2 з дисципліни "Штучний інтелект у програмній інженерії": підключення бази знань до AI-агента (сховище Obsidian і векторна база даних Chroma). Варіант 7 "Проєктування REST API".

Виконала: Коваленко В. О., ст. гр. ПЗПІ-23-3.

## Вміст репозиторію

- `kb-agent/` - проєкт: індексатор і пошук (`kb/`), агент з ЛР 1 з діями `search_knowledge`, `read_note`, `finish` (`agent/`, `main.py`), базові лінії (`baseline.py`), оцінювання (`eval/`), тести без звернень до API (`tests/`).
- `KB-CARD.md` - паспорт бази знань (оригінал - Google Документ).
- `report/ShIuPI_LB_2_Kovalenko.pdf` - звіт.
- `submission/kb-vault.zip` - сховище Obsidian (18 нотаток, без `.obsidian/workspace.json`).
- `submission/traces/` - файли трасування агента.

## Запуск

```bash
cd kb-agent
cp .env.example .env          # вписати GEMINI_API_KEY і шлях OBSIDIAN_VAULT
uv sync
uv run python -m kb.indexer   # інкрементна індексація сховища
uv run python -m eval.eval_retrieval
uv run python main.py "Як обрати код помилки і формат тіла відповіді для конфлікту версій ресурсу?"
uv run python main.py "..." --mode rag      # або --mode oneshot
uv run python -m eval.citations traces/trace_....json
uv run pytest -q
```

Режим клієнт-сервер: `uv run chroma run --path ./chroma_data --port 8000`, далі команди з `CHROMA_HOST=localhost`.

Ліцензія коду - MIT, нотаток - CC BY 4.0.
