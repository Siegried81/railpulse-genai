# RailPulse AI: Intelligent Transit Insights

Station managers ask questions about Belgian rail delays in plain language, in English or French, and
get an answer backed by SQL plus a short recommendation.

## Overview

- **Type:** solo learning challenge, 5 days
- **Stack:** Python, SQLite, Streamlit, FastAPI, and an LLM from Groq, SambaNova or OpenRouter (free tiers), DeepSeek (paid) or Ollama (local)
- **Data:** 99,014 train stops from 2026-07-27 to 2026-08-07, exported from my [Power BI dashboard](https://github.com/Siegried81/railpulse_power-bi) (a copy is in [`powerbi/railpulse.pbix`](powerbi/railpulse.pbix)), itself fed by my Azure pipeline
- **Live demo:** chat on [Streamlit](https://railpulse-genai.streamlit.app/) or [Render](https://railpulse-genai-1.onrender.com/), HTTP API on [Render](https://railpulse-genai-api.onrender.com/docs) (`/ask` needs a key). The first request after a quiet spell takes about 50 s.

## Features

- **Two LLM calls per question.** The first writes one SQLite `SELECT`. The second turns the rows into a short recommendation.
- **Measured accuracy.** `scripts/eval_text_to_sql.py` runs the model's query and a reference query on 41 questions and compares the results. Live on Groq `gpt-oss-120b` on 2026-12-24: 40/41, and 33/34 on those not copied from the prompt's examples ([report](reports/eval_text_to_sql.md)).
- **SQL guardrails.** One `SELECT` only, on the five known tables, with every quoted column checked against the tables the query reads. The connection is read-only, with a 5 s budget and a 500-row cap.
- **Figure check.** Every number in an answer must come from the question or the rows the model saw, except clock times and 0, 1, 2, 5, 15 and 100. An answer that fails is regenerated. If it still fails, the page names the unchecked figures and `/ask` lists them in `ungrounded`.
- **Minutes, not seconds.** Answers, tables and CSV files show minutes. Python converts whatever the SQL leaves in seconds.
- **Several providers.** `LLM_PROVIDER` picks one. `auto` moves on to the next when one fails, and every answer names the model that wrote it.
- **Audit log.** `query_audit.log` records each query and each LLM call (model, prompt hash, latency, tokens, outcome), never the prompt text.
- **Weekly brief.** `scripts/generate_weekly_report.py` computes the week's figures in SQL and has the LLM write a Markdown brief in `reports/`. A brief that fails the figure check is not written.

## Screenshots

Taken on 6 November 2026 against the local app, answered by Groq `openai/gpt-oss-120b`.

![Chat with the example questions in the sidebar](images/chat_overview.png)

A grounded answer next to a declined one: wheelchair data is empty in the feed, so the assistant says so instead of guessing.

![Train category answer and a declined accessibility question](images/train_category_and_decline.png)

A question in French gets an answer in French.

![French question about the peak hour at Antwerp-Central](images/french_language_query.png)

The sidebar lists what the data can't answer.

![Known limitations in the sidebar](images/known_limitations_sidebar.png)

## Setup

### 1. Clone and install dependencies

Python 3.11 is the version CI and the Docker image use.

```bash
git clone https://github.com/Siegried81/railpulse-genai.git
cd railpulse-genai
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 2. Build the database (optional)

The repo ships `data/railpulse_ai.db` (42 MB). To rebuild it from your own export, put
`liveboard_records.csv`, `stations.csv`, `routes.csv`, `trips.csv` and `vehicles.csv` in `data/` and run:

```bash
python scripts/build_database.py
```

The new database replaces the old one only if every check passes (one row per stop, no missing key or
delay, severity labels that match their delay, ISO dates, expected columns). A missing CSV fails the build.

### 3. Configure your LLM provider

Copy `.env.example` to `.env` and fill in at least one key, or run Ollama locally.

| `LLM_PROVIDER` | What you need |
|---|---|
| `groq` (default when unset) | `GROQ_API_KEY`, free tier |
| `sambanova` | `SAMBANOVA_API_KEY`, free tier |
| `deepseek` | `DEEPSEEK_API_KEY`, paid |
| `openrouter` | `OPENROUTER_API_KEY`, free tier. Keep `openrouter/free`: its free model IDs change often |
| `ollama` | `ollama pull llama3.2:3b`, no key |
| `auto` (set in `.env.example`) | tries Groq, SambaNova, DeepSeek, OpenRouter, then Ollama |

`anthropic` also works; I used it for prototyping only.

Groq's free tier allows 8K tokens a minute, 200,000 tokens a day and 100 requests a day on
`gpt-oss-120b` (checked 2026-12-23). The SQL prompt is about 3.9K tokens (3,966 measured on one question,
2026-12-24). With the second call that makes about 40 questions a day.

### 4. Run the app

```bash
python -m streamlit run app/streamlit_app.py
```
`python -m streamlit` rather than the bare `streamlit` command avoids the
`ModuleNotFoundError: No module named 'app'` some environments hit.

### 5. HTTP API (optional)

The same pipeline over plain HTTP, for other services and front ends:

```bash
python -m uvicorn api.main:app --port 8003
```

- `GET /api/health`: liveness probe, always open
- `GET /api/config`: provider and model in use, no keys
- `POST /ask` with `{"question": "..."}`: the answer, SQL, rows, who answered and any ungrounded figures

Before you expose it, set `RAILPULSE_API_KEY` (sent as `X-API-Key`) and
`RAILPULSE_RATE_LIMIT_PER_MINUTE`. Both are off by default. The Docker image does not include the API.

## Deployment

The chat and the API run off `main` on free tiers (links above). Start commands, variables and what the
key protects are in [`docs/deep-dive.md`](docs/deep-dive.md). Keys live in each platform's dashboard.

GitHub Actions runs ruff and the tests on every push. The Docker image is built and pushed only when they pass.

## Project Structure

```
├── app/
│   ├── config.py           # provider + DB configuration
│   ├── llm_client.py       # call_llm() / call_llm_until(), provider chain, LLM_CALL audit lines
│   ├── db.py               # read-only SQLite connection + safe execution
│   ├── guardrails.py       # SQL safety validation
│   ├── prompts.py          # Text-to-SQL, consultant and weekly-report prompts
│   ├── sql_utils.py        # SQL extraction, consultant input (delays in minutes), figure check
│   ├── engine.py           # generate_sql() and answer_question(), shared by the UI, the API and the eval
│   └── streamlit_app.py    # chat UI
├── api/
│   └── main.py             # FastAPI: GET /api/health, GET /api/config, POST /ask (optional key + rate limit)
├── evals/
│   └── text_to_sql_golden.json   # 41 questions with reference SQL or an expected NO_QUERY
├── scripts/
│   ├── build_database.py         # CSV -> SQLite, with polling dedup and post-build checks
│   ├── eval_text_to_sql.py       # execution-accuracy eval (offline by default, --live spends quota)
│   ├── check_values.py           # prints real column values used to ground the prompts
│   ├── generate_weekly_report.py # weekly executive brief
│   ├── red_team.py               # opt-in live red-team probe (spends quota, double-gated)
│   └── spark_aggregate.py        # PySpark mirror of the snapshot dedup, local mode
├── tests/                  # offline pytest suite (all LLM calls mocked)
├── test_pipeline.py        # live smoke test against the configured LLM
├── .python-version         # Python 3.11, read by Render
├── .pre-commit-config.yaml # gitleaks secret scan before each commit
├── ruff.toml               # lint rules CI enforces
├── requirements.txt        # app runtime deps
├── requirements-dev.txt    # + pytest, pytest-cov, ruff, httpx (TestClient), debugpy
├── requirements-spark.txt  # pyspark, only for scripts/spark_aggregate.py
├── .streamlit/
│   └── config.toml         # theme colors
├── data/
│   └── railpulse_ai.db
└── reports/                # weekly brief and eval report
```

### Tests and evaluation

```bash
pip install -r requirements-dev.txt pre-commit
pre-commit install                          # gitleaks scan before each commit
python -m ruff check .
python -m pytest
python scripts/eval_text_to_sql.py          # offline: every reference query still runs
```

The tests mock every LLM call and block outside connections. `test_pipeline.py`, `scripts/red_team.py`
and `scripts/eval_text_to_sql.py --live` call the real LLM and spend quota.

The Spark tests skip unless you install `requirements-spark.txt` and have Java 17 or newer. On 2026-11-23
the Spark mirror reduced the full export from 980,868 snapshots to the same 99,014 stops as pandas, in
31 s. On Windows it can't write its output without Hadoop's `winutils.exe`: run it from WSL or Linux.

## Data Schema

Five tables, loaded from the Power BI export.

**`liveboard_records`** (99,014 rows): one row per train stop. Station and vehicle details are already in
it, so most questions need no JOIN.
`record_id`, `station_id`, `vehicle_id`, `platform`, `scheduled_time`, `delay_seconds`,
`canceled`, `pulled_at`, `stations.station_id`, `Stations Name`, `stations.standard_name`,
`stations.latitude`, `stations.longitude`, `stations.wheelchair_boarding`, `stations.location_type`,
`vehicles.vehicle_id`, `vehicles.vehicle_type`, `vehicles.direction`, `Hour`, `day_of_week`,
`day_number`, `Delay Severity`, `Scheduled Date`

`scheduled_time` and `pulled_at` are `DD/MM/YYYY HH:MM` text; `Scheduled Date` is ISO.

**`stations`**: station reference data
`station_id`, `name`, `stations names`, `latitude`, `longitude`, `wheelchair_boarding`, `location_type`

**`routes`**: GTFS static route reference
`route_id`, `route_short_name`, `route_long_name`, `route_desc`, `route_color`,
`route_text_color`, `route_type`, `route_url`, `agency_id`, `train_category`

**`trips`**: GTFS static trip reference
`trip_id`, `route_id`

**`vehicles`**: vehicle reference
`vehicle_id`, `vehicle_type`, `direction`

## Key Challenges

- **Duplicate polling.** The feed captures a stop again on every poll until the train leaves: 980,868 raw
  rows for 99,014 stops, which skewed every average. `scripts/build_database.py` keeps the latest snapshot
  per train, station and date. A first version left the station out of the key and lost about 87% of the stops.
- **A JOIN that dropped 13.6% of the data.** 13,453 stops have a `vehicle_id` with no matching `trip_id`,
  so a plain JOIN removed them from every train-category figure. It is now a `LEFT JOIN` that shows them as
  'Unknown', and a test keeps it that way.
- **Quota errors that looked like wrong answers.** The first live eval read "2/40" because Groq had refused
  the calls: its daily cap is per account, not per key. A question the model never answered now counts as
  "not measured".
- **"The most delays".** The prompt first used a count of delayed stops, which follows traffic: S trains
  came first with 21,763 delayed stops out of 34,499. It now means the highest average delay, with at least
  100 stops. That fix took the eval from 39/40 to 40/40.

## Known Limitations

- **Fixed snapshot.** "Today" and "this week" are anchored on the last date in the data, 2026-08-07.
- **Empty in the feed:** platform, direction, wheelchair access and cancellations (0 on every row). The
  assistant declines or says so, and answers platform questions at station level.
- **Small eval.** I wrote both the 41 questions and the prompt. A full live run costs about 166K Groq
  tokens, most of a day's cap.
- **Quiet groups can go missing.** The 100-stop minimum is meant for rankings, but the model sometimes
  applies it to a plain list. This is the one failure of the last eval: the average delay per hour left out
  23:00, which has 56 stops.
- **No CTE.** A `WITH ... SELECT` query is refused and the model is asked again.
- **Figure check gaps.** A whole number passes within 0.5 of a real value ("5" for 4.6), a date is checked
  as three separate numbers, and a number written as a word ("seven minutes") is not checked.
- **English refusals.** A question the data can't answer gets a reply that starts in English, even when it
  was asked in French.
- **Wording varies** with the provider that answers in `auto` mode.

## License

Code: MIT ([`LICENSE`](LICENSE)). It does not cover the SNCB data in `data/`, which keeps its source's terms.

## Author

Siegried Camus, BeCode AI & Data Science bootcamp
