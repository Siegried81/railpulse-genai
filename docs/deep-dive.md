# Technical deep dive

How the app works, from the raw export to the answer on screen. The rules behind it, with their dates and
when to revisit them, are in [`decisions.md`](decisions.md).

1. [From question to answer](#from-question-to-answer)
2. [The data](#the-data)
3. [SQL guardrails](#sql-guardrails)
4. [Figure check](#figure-check)
5. [LLM providers](#llm-providers)
6. [Evaluation](#evaluation)
7. [Deployment](#deployment)

## From question to answer

```mermaid
flowchart TD
    Q["Question"] --> S["LLM call 1: write one SELECT"]
    S -->|"NO_QUERY"| N["Explain why the data can't answer"]
    S --> G["Guardrails"]
    G -->|"refused"| B["Error, nothing runs"]
    G --> D["Read-only SQLite"]
    D --> M["Delays converted to minutes, first 20 rows"]
    M --> C["LLM call 2: write the recommendation"]
    C --> F["Figure check"]
    F -->|"unknown figure"| C
    F --> A["Answer, SQL, rows, model names"]
```

`answer_question()` in `app/engine.py` runs all of it, for the chat and for the API. There is no agent loop:
two calls with fixed prompts, each with at most three attempts, at temperature 0 (except `anthropic`, kept for
prototyping, which uses its API's default).

- **Call 1** must return a `SELECT` or a line starting with `NO_QUERY:`. Anything else, such as a stray
  moderation line from a free model, is asked again.
- **Call 2** gets the question, the SQL and the first 20 rows. When there are more, the input says "first 20 of
  N rows returned", so that the model doesn't present a cut list as the full one.
- **Minutes.** `rows_in_minutes()` converts any column named `delay_seconds`, `AVG(delay_seconds)` (or `MIN`,
  `MAX`, `SUM`) or `*_seconds`, for the model, the table and the CSV alike. A seconds column with another name
  isn't recognised, so the SQL prompt imposes that suffix. `/ask` returns the raw rows, so a `*_seconds` column
  stays in seconds there.

The API maps the outcomes to HTTP codes:

| Outcome | Code |
|---|---|
| Answer | 200 |
| The data can't answer | 200 with `no_query: true`, `sql` and `rows` null |
| Missing or wrong key | 401 |
| Query refused, failed, too slow or too big; question empty or over 500 characters | 422 |
| The API's own rate limit reached | 429 |
| No model answered, a provider's rate limit included, or the answer step gave no usable text | 503 |

`query_audit.log` gets one line per query, with its SQL and how it ended (`EXECUTED`, `BLOCKED`, `TIMEOUT`,
`TOO_BIG`, `DB_ERROR`), and one per LLM call: provider, model, prompt hash, latency, tokens, outcome. The hash
shows whether two answers came from the same prompt without storing its text. A provider's own error message goes
to this log and to stderr (`LLM_ERROR_DETAIL`), never to the user, since it can name the account. A 401 is left out: its text can quote
part of the key.

## The data

### From 980,868 rows to 99,014

The feed is polled continuously, so a stop is captured again on every poll until the train leaves, about ten
times on average. Averages on the raw rows lean towards the stops that were polled most.

`scripts/build_database.py` keeps one row per stop event, `(vehicle_id, station_id, Scheduled Date)`, and takes
the latest `pulled_at`, the last reading before departure. On a tie the later input row wins. My first version
left the station out of the key: it kept one station per train per day and lost about 87% of the stops.

### Two traps in the export

- **Day-first dates.** "01/08/2026" is 1 August. If pandas guesses, it reads 8 January, then fails on every day
  above 12, and the unreadable rows sort last, where they pass for the latest snapshot. The format is explicit.
- **A timetable that moves.** `scheduled_time` shifts with the delay: the same stop reads 08:05 with no delay,
  then 08:06 with 60 s. The build subtracts the delay and derives `Hour` and the weekday from the result.
  Without that, a late train slides into the next hour.

### Build checks

The database is built in a temporary file and replaces the old one only if every check passes: all five tables,
one row per stop event, no missing key or delay, each severity label inside its delay range, ISO dates, and
exactly the columns the guardrails allow.

There is no index. Every query in the prompt's examples ran in 0.54 s or less without one, and indexes on
`trips` and `routes` would add 9 MB to a file that ships in git and in the Docker image.

### Schema

**`liveboard_records`** (99,014 rows): one row per train stop. Station and vehicle details are already in it, so
most questions need no JOIN.
`record_id`, `station_id`, `vehicle_id`, `platform`, `scheduled_time`, `delay_seconds`,
`canceled`, `pulled_at`, `stations.station_id`, `Stations Name`, `stations.standard_name`,
`stations.latitude`, `stations.longitude`, `stations.wheelchair_boarding`, `stations.location_type`,
`vehicles.vehicle_id`, `vehicles.vehicle_type`, `vehicles.direction`, `Hour`, `day_of_week`,
`day_number`, `Delay Severity`, `Scheduled Date`

**`stations`**: station reference data
`station_id`, `name`, `stations names`, `latitude`, `longitude`, `wheelchair_boarding`, `location_type`

**`routes`**: GTFS static route reference
`route_id`, `route_short_name`, `route_long_name`, `route_desc`, `route_color`,
`route_text_color`, `route_type`, `route_url`, `agency_id`, `train_category`

**`trips`**: GTFS static trip reference
`trip_id`, `route_id`

**`vehicles`**: vehicle reference
`vehicle_id`, `vehicle_type`, `direction`

`Scheduled Date` is ISO. `scheduled_time` and `pulled_at` are `DD/MM/YYYY HH:MM` text: SQLite's date functions
return NULL on them, and sorting puts the day before the month. The prompt therefore reads a clock time with
`substr(scheduled_time, 12, 5)` and sorts on `Scheduled Date` first.

Train categories come from `trips` and `routes`. 13,453 stops (13.6%) have a `vehicle_id` with no matching
`trip_id`, and a plain JOIN drops them without a word. The prompt uses a `LEFT JOIN` that shows them as
'Unknown'.

### Spark mirror

`scripts/spark_aggregate.py` redoes the deduplication in PySpark. On 2026-11-23 it reduced the full export to
the same 99,014 stops as pandas, in 31 s in local mode. pandas stays the reference. The Spark tests skip unless
`requirements-spark.txt` is installed with Java 17 or newer. On Windows, Spark can't write its output without
Hadoop's `winutils.exe`: run it from WSL or Linux.

## SQL guardrails

The model's SQL is untrusted input. It goes through two independent layers.

**1. Before running**, `validate_query()` in `app/guardrails.py` checks the text with regular expressions:

- one statement of 1,000 characters at most, starting with `SELECT`: no `WITH`, no comment;
- no write or schema keyword, no `sqlite_*` object;
- no function that can fill the memory in one step or touch files (`randomblob`, `printf`, `readfile`...);
- only the five known tables after `FROM` or `JOIN`;
- only known column names between double quotes.

The last check covers a SQLite quirk: a double-quoted name that matches no column is read as a string. `SELECT
"weather" FROM stations` returns the word "weather" on every row instead of failing. A real column on the wrong
table does the same, so `app/db.py` also compares each quoted name with the tables the query reads.

These are regular expressions, not a SQL parser. They can refuse a harmless query, and in `FROM a, b` they only
see the first table.

**2. While running**, the connection is opened with `mode=ro`, so SQLite refuses any write whatever got through.
Four limits apply:

| Limit | Value | What it stops |
|---|---|---|
| Time | 5 s | a cross join that never ends |
| Rows | 500 | a full table dump |
| One value | 1 MB | a huge `group_concat()` |
| Whole result | 1 million characters | 500 rows of large values |

The two size limits exist because one accepted query used 339 MB, on a Render instance that has 512 MB.

## Figure check

The prompts forbid the model to compute new numbers. It sometimes does anyway ("roughly one in four"), so
`ungrounded_figures()` in `app/sql_utils.py` checks each answer against the question and the rows the model saw.

- **Rounding is accepted.** "4.4" matches 4.43, "2,520" matches 2520, and the French "4,43" is read as a decimal.
- **The SQL is not evidence.** If it were, the `/ 60.0` in a query would let an invented "60 minutes" pass.
- **Computed figures in words are flagged**: proportions and multiples in English and in French ("twice", "three of
  the five", "un train sur quatre", "la moitié"), differences in English only ("one minute more").
- **Always allowed:** clock times, and 0, 1, 2, 5, 15 and 100 (severity limits, plain counting, "100%").

An answer that fails is written again. If the last attempt still fails, the chat shows it with a warning that
names the figures, and `/ask` returns them in `ungrounded`, for the client to display. The weekly brief goes
through the same check and isn't written when it fails.

It is a heuristic, and an empty list doesn't prove the answer right:

- a whole number passes within 0.5 of a real value ("5" for 4.6);
- a date is checked as three separate numbers;
- a plain number in words ("seven minutes") isn't read at all.

## LLM providers

`LLM_PROVIDER` picks one provider. `auto` tries Groq, SambaNova, DeepSeek, OpenRouter, then a local Ollama, and
moves on when one fails, is rate-limited, replies with a malformed body or stops before finishing. SambaNova
comes second because its free quota is separate: a Groq limit doesn't spend paid DeepSeek credit. Each answer
carries the name of the model that wrote it.

**Quotas.** Groq's free tier allows 8K tokens a minute, 200,000 tokens a day and 100 requests a day on
`gpt-oss-120b` (checked 2026-12-23). The SQL prompt is about 4K tokens (4,006 to 4,021 over the 41 eval
questions, 2026-12-26). With the second call, that makes about 40 questions a day. The daily cap is per account, so
`GROQ_API_KEY_2`, `_3` and so on add capacity only when they come from other accounts.

**Waiting.** On a rate limit the app waits as long as the provider asks, 30 s at most per step. A spent daily
quota asks for more than that: with a single provider the call fails at once, while `auto` has already tried the
others and retries only if one of them is free again within 30 s. If an answer was already written but had failed the figure
check, it is shown with its warning rather than lost.

**Reasoning models.** They think before answering, and that thinking counts against `max_tokens`. Two
consequences in `app/llm_client.py`:

- an answer cut at the limit counts as a failure. A weekly brief once stopped at "Investig" and looked valid;
- Groq's `gpt-oss` gets no `;` stop sequence. The SQL drafted in its reasoning triggered it, and the answer came
  back empty.

**Cache.** The last 256 calls are kept in memory, so repeating a question usually costs no quota
while the app stays up.

## Evaluation

`scripts/eval_text_to_sql.py` compares results, not SQL text, since two different queries can both be right. The
model's query and a reference query run through the same guarded path. A case passes when the model returns the
same number of rows and every reference column, with numbers within 0.05. Extra columns are fine. Row order
counts only when the question asks for one.

Of the 41 questions, 36 have a reference query and 5 must be declined with `NO_QUERY`. Without `--live`, the
script only checks that the reference queries still run, with no LLM call. With it, a full run costs about 168K Groq tokens, most of a day's cap.

Score on Groq `gpt-oss-120b`, 2026-12-26 ([report](../reports/eval_text_to_sql.md)):

| Questions | Passed |
|---|---|
| All | 41/41 |
| Not in the prompt's examples | 34/34 |

Groq's quota ran out before the end, so this score took four passes on the same day. The first got 37 answers, and
`--retry-errors` asked again only the 4 questions left without one. It scores the kept SQL again, never
repeats a wrong answer, and refuses to start if the prompt, the questions, the provider or its model changed.

Three earlier runs led to a fix:

- **"2/40".** Groq had refused 38 calls for quota, and the eval counted them as wrong. A question the model never
  answered is now "not measured" and stays out of the score.
- **39/40.** The prompt read "the most delays" as a count of delayed stops, which follows traffic: S trains came
  first with 21,763 delayed stops out of 34,499. It now means the highest average delay, with at least 100 stops,
  and the next run gave 40/40.
- **40/41.** For "average delay for each hour of the day", the model applied the 100-stop minimum, meant for
  rankings, to a plain list, and dropped 23:00 (56 stops). The prompt now keeps every group in a plain list.

I wrote both the questions and the prompt, so read the score as a regression test, not as a promise on any
question.

## Deployment

### Render

Two free web services, built from `main` with the **Python** runtime. Not Docker: the image serves Streamlit on 8501, and Render expects the app on `$PORT`.

| Service | Role | Start command | Health check |
|---|---|---|---|
| `railpulse-genai-1` | chat UI | `python -m streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` | none |
| `railpulse-genai-api` | HTTP API | `python -m uvicorn api.main:app --host 0.0.0.0 --port $PORT --no-proxy-headers` | `/api/health` |

Build command for both: `pip install -r requirements.txt`. `.python-version` pins Python 3.11, the version CI and the Docker image use (without it, Render built with 3.14 on 2026-11-30).

Environment variables go in Render's **Environment** tab, never in the repo:

- both services: `LLM_PROVIDER=groq`, `GROQ_MODEL`, `GROQ_API_KEY`
- read by the API only: `RAILPULSE_API_KEY` and `RAILPULSE_RATE_LIMIT_PER_MINUTE=30`

The database `data/railpulse_ai.db` ships with the repo. Free instances sleep after about 15 minutes idle and take about 50 s to wake.

### Streamlit Community Cloud

Same repo and branch, with `LLM_PROVIDER=auto`: Groq first, then SambaNova, DeepSeek, OpenRouter and Ollama. Keys go in the app's Secrets box.

### What is protected

- **API:** `/ask` and `/api/config` answer 401 without a valid `X-API-Key`. `/api/health` and `/docs` stay open. All clients share the 30 requests a minute, so one caller can use them all (why: `docs/decisions.md`, 2026-12-01). `--no-proxy-headers` only keeps client-chosen addresses out of the logs; the limit doesn't depend on it.
- **Chat UI:** open to anyone with the link, and every question spends Groq quota. `RAILPULSE_API_KEY` doesn't cover it, because the app calls `answer_question()` directly instead of going through `/ask`. Locking it would take a Streamlit-level password.
