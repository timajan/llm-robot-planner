# Код курсової роботи

## Встановлення

```powershell
# з кореня репозиторію
python -m venv .venv
.venv\Scripts\python -m pip install -r code\requirements.txt
```

Локальні моделі: встановити Ollama (https://ollama.com), потім завантажити моделі:

```powershell
ollama pull gemma3:4b
ollama pull qwen3:8b
ollama pull llama3.1:8b
```

Хмарна модель (Google AI Studio): створити ключ на https://aistudio.google.com/apikey, задати змінну середовища `GEMINI_API_KEY`, перевірити доступ: `python check_gemini.py gemini-3.5-flash-lite`; порівняння з локальними моделями: `python cloud_compare.py`.

## Запуск (з папки `code`)

```powershell
cd code
..\.venv\Scripts\python -m pytest -q tests                      # тести симулятора, планувальника, агентів
..\.venv\Scripts\python -m scenarios.generate                   # перегенерувати тестовий набір (seed 2026)
..\.venv\Scripts\python run.py --agents OL,CL,CLM --models oracle --out ..\results\dry_run\episodes.jsonl
..\.venv\Scripts\python run.py --agents OL,CL,CLM --models qwen3:8b --out ..\results\main\episodes.jsonl
..\.venv\Scripts\python analyze.py ..\results\main\episodes.jsonl
..\.venv\Scripts\python render.py --log ..\results\main\episodes.jsonl --key "A-S2-03|0|CLM|qwen3:8b|0" --out fig.png
```

`run.py` дописує результати в JSONL і пропускає вже виконані епізоди, тож перерваний прогін можна просто запустити знову. Модель `oracle` відтворює еталонний план і потрібна для перевірки конвеєра без LLM.

## Структура

| Шлях | Призначення |
|---|---|
| `sim/layouts.py` | плани будинків A, B (тестові) і DEV (для прикладів у промпті), де можуть лежати об'єкти |
| `sim/world.py` | стан світу, навички з передумовами, A*, спостереження, перевірка мети |
| `oracle/bfs.py` | символьний планувальник (пошук у ширину), оптимальна довжина плану L_opt |
| `scenarios/lexicon.py`, `generate.py` | шаблони команд українською, генерація 72 завдань × 3 формулювання |
| `llm/clients.py` | єдиний інтерфейс: Ollama, Gemini API (REST), скриптований клієнт |
| `agents/prompts.py` | системні інструкції, JSON-схеми відповідей, формування запитів |
| `agents/memory.py` | модуль пам'яті агента CL+M |
| `agents/agents.py` | агенти OL (baseline), CL (ReAct), CLM (CL + пам'ять) |
| `run.py` | проведення експериментів, журнал JSONL |
| `analyze.py` | метрики табл. 1.2, довірчі інтервали, критерій Мак-Немара, графіки |
| `render.py` | рисунок будинку з траєкторією робота |
