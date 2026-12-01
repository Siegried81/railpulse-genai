# Deploy

## Render

Two free web services, built from `main` with the **Python** runtime. Not Docker: the image serves Streamlit on 8501, and Render expects the app on `$PORT`.

| Service | Role | Start command | Health check |
|---|---|---|---|
| `railpulse-genai-1` | chat UI | `python -m streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` | none |
| `railpulse-genai-api` | HTTP API | `python -m uvicorn api.main:app --host 0.0.0.0 --port $PORT --no-proxy-headers` | `/api/health` |

Build command for both: `pip install -r requirements.txt`. No Python version is pinned; Render built with 3.14 on 2026-11-30.

Environment variables go in Render's **Environment** tab, never in the repo:

- both services: `LLM_PROVIDER=groq`, `GROQ_MODEL`, `GROQ_API_KEY`
- read by the API only: `RAILPULSE_API_KEY` and `RAILPULSE_RATE_LIMIT_PER_MINUTE=30`

The database `data/railpulse_ai.db` ships with the repo. Free instances sleep after about 15 minutes idle and take about 50 s to wake.

## Streamlit Community Cloud

Same repo and branch, with `LLM_PROVIDER=auto`: Groq first, then SambaNova, DeepSeek, OpenRouter and Ollama. Keys go in the app's Secrets box.

## What is protected

- **API:** `/ask` and `/api/config` answer 401 without a valid `X-API-Key`. `/api/health` and `/docs` stay open. On Render the 30 requests a minute are shared by all clients together. Public traffic reaches uvicorn through a local proxy at `127.0.0.1`, which uvicorn trusts by default, and with that default a request sent with `X-Forwarded-For: 1.2.3.4` was logged as `1.2.3.4` (2026-12-01). So the API counts every request that carries `X-Forwarded-For` under one shared key, whatever address uvicorn reports. `--no-proxy-headers` keeps the logs honest (they show `127.0.0.1`, not a client-chosen address); the limit doesn't depend on it. One caller with the key can use all 30 requests and the others get 429 until the minute is over; `/api/health` isn't limited.
- **Chat UI:** open to anyone with the link, and every question spends Groq quota. `RAILPULSE_API_KEY` doesn't cover it, because the app calls `answer_question()` directly instead of going through `/ask`. Locking it would take a Streamlit-level password.
