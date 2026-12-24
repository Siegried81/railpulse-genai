# Decisions

The rules the code follows today, why, and when to revisit them. New entries go at the end.

---

## 2026-09-30: one row per stop event

`liveboard_records` keeps the latest `pulled_at` snapshot per `(vehicle_id, station_id, Scheduled Date)`:
99,014 rows. `pulled_at` is parsed day-first; on a tie the later input row wins.
A train appears once per station it served, so "top N" lists can repeat a train.

**Revisit if** a service stops twice at the same station on the same date.

## 2026-09-30: rankings need 100 stops

Average-delay rankings use `HAVING COUNT(*) >= MIN_STATION_SAMPLE` (100, in `app/prompts.py`).
Below that the ranking is noise; at 100 the standard error is about 0.3 to 0.7 min (measured 2026-09-30).

**Revisit if** the data window changes length.

## 2026-09-30: weekly anomalies are train runs

The weekly report ranks train runs `(vehicle_id, Scheduled Date)`, not stop events, so one late train
doesn't fill the top 5.

## 2026-09-30: delays in minutes

The UI table, the CSV and the consultant input show delays in minutes (`sql_utils.rows_in_minutes()`).
The consultant gets floats rounded to 2 decimals, or 3 significant digits below 1.

## 2026-09-30: "this morning"

"This morning" is the latest date, 06:00 to 11:59.

## 2026-09-30: figures in answers must come from the data

`ungrounded_figures()` checks every number in an LLM answer against the question and the result rows,
including derived figures in words ("one in four"). Two exceptions: clock times ("16:00") are skipped,
and 0, 1, 2, 5, 15 and 100 are always allowed (the severity band limits, plain counting, "100%").
The check is a heuristic, not a proof. It reads digits and a list of derived phrasings, so a bare
number word ("seven minutes late") goes through unchecked, and an empty `ungrounded` list means
nothing was caught, not that the answer is verified.
A failing answer is regenerated. If it still fails, the Streamlit page shows it with a warning, while
`/ask` returns the answer unchanged and the figures in a separate `ungrounded` list: an API client has
to show that list itself.

## 2026-09-30: record which model answered

Every answer records the provider and model that wrote it. A cut-off answer is refused and the next
provider is tried.

## 2026-10-10: query limits

Queries run read-only, pass `validate_query()` (SELECT only, known tables and columns, no CTE), stop
after 5 s and return at most 500 rows. Size limits: see 2026-12-24.

**Revisit if** a legitimate question needs more than 5 s.

## 2026-10-14: `Hour` is the timetable hour

In the export, `scheduled_time` moves with the delay. `scripts/build_database.py` subtracts `delay_seconds` from it once, at load, and stores the result as `scheduled_time`. `Hour` comes from that timetable time, so a late train stays in its own hour. The stored `scheduled_time` is already the timetable time: don't subtract the delay again.

## 2026-11-02: free Groq first

`auto` tries Groq, then SambaNova, DeepSeek (paid), OpenRouter and Ollama. Groq's daily cap is per
account: about 40 questions a day, two calls each.

## 2026-11-04: one pipeline for the UI and the API

Both call `app/engine.py::answer_question`. The API (`api/main.py`) returns 503 when no model answers,
422 when a query is blocked, and 200 with `no_query: true` when the data can't answer.

## 2026-11-04: API key and rate limit

`/ask` and `/api/config` need `X-API-Key` when `RAILPULSE_API_KEY` is set, and
`RAILPULSE_RATE_LIMIT_PER_MINUTE` caps requests per client IP, so callers behind one address share it (behind a proxy, one counter for all: see 2026-12-01). `/api/health` stays open. The limit lives in memory,
which is fine for one worker.

**Revisit if** the API runs on several workers or instances.

## 2026-11-04: optional Spark mirror

`scripts/spark_aggregate.py` reproduces the stop-event dedup in PySpark and gives the same 99,014 rows.
It needs Java 17; pandas stays the reference.

## 2026-11-19: train categories include "Unknown"

Category figures use a `LEFT JOIN` on `trips`: 13,453 stop events have no trip and show as 'Unknown'
instead of disappearing.

## 2026-11-19: eval harness

`scripts/eval_text_to_sql.py` runs 41 cases from `evals/text_to_sql_golden.json`; expected rows are
computed from the database. Live score on Groq `openai/gpt-oss-120b`: 40/41 (2026-12-24).
The miss: the 100-stop minimum for rankings was applied to a plain list per hour, which dropped 23:00
(56 stops).

## 2026-11-23: "the most delays" means the highest average

For a station, category, hour, day or date, "the most delays" is the highest average delay, with the
100-stop guard. A count of delayed stops mostly measures traffic. A count is used only for "how many"
questions.

**Revisit if** users mean a count.

## 2026-11-30: the API has its own Render service

The chat UI runs on `railpulse-genai-1`, the API on `railpulse-genai-api` (key and 30/min limit set),
both free tier. Details in `docs/deep-dive.md`.

**Revisit if** nothing calls the API (then suspend it).

## 2026-12-01: on Render the rate limit is one shared counter

Every request that carries `X-Forwarded-For` counts under one key (`_rate_key()` in `api/main.py`).
Render's proxy passes on an address the client can write itself, so keying on it would let anyone pick
their own counter. The 30 requests a minute therefore cover all clients together. Accepted for a demo
API behind one key.

**Revisit if** the API needs a limit per client: first find a header where Render puts the real IP.

## 2026-12-23: clock times are read with `substr`

`scheduled_time` is `DD/MM/YYYY HH:MM` text, on which SQLite's date functions return NULL and sorting
goes by day before month. The prompt gives `substr(scheduled_time, 12, 5)` for a clock time and sorts on
`"Scheduled Date"` first. Before this, "after 17:30" could match nothing and "the last train" could
return a July one.

**Revisit if** the build stores the column in ISO format.

## 2026-12-24: size limits and French proportions

No value a query builds can pass 1 MB, nor the text of a whole result 1 million characters: the free
Render instance has 512 MB of memory, and one accepted query used 339 MB.

The figure check also flags proportions written in French ("un train sur quatre", "la moitié"), as it did
in English.

**Revisit if** a legitimate question needs a larger result.
