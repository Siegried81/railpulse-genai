# RailPulse AI

## Quick reference

- **Source code, Dockerfile, issues:** https://github.com/Siegried81/railpulse-genai
- **Maintained by:** Siegried81
- **Also on:** GitHub Container Registry, `ghcr.io/siegried81/<image>`
- **Architecture:** `linux/amd64`

## Supported tags

- `latest`: the current `main` branch
- `X.Y.Z` and `X`: built from a git tag `vX.Y.Z`, the ones to pin for a stable deployment. No version has been tagged yet.
- `sha-xxxxxxx`: one specific commit

## What is it?

Railway operations assistant: ask questions about Belgian rail delays in natural language and get SQL-backed answers and recommendations (Groq, SambaNova, DeepSeek, OpenRouter or Ollama).

Images from this repository:

- `railpulse-genai`: Streamlit UI on 8501. The optional HTTP API (`api/`) is not in the image.

## How to use this image

```bash
docker run -d -p 8501:8501 --env-file .env siegried/railpulse-genai
# open http://localhost:8501
```

## Environment variables

None are required to start the UI. Secrets are **never** baked into the image: pass
them at run time with `-e NAME=value` or `--env-file .env` (see `.env.example` in the repo).

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `auto` (Groq, then SambaNova, DeepSeek, OpenRouter, Ollama), `groq`, `sambanova`, `deepseek`, `openrouter`, `ollama` or `anthropic`; the compose file forces `groq` |
| `GROQ_API_KEY / SAMBANOVA_API_KEY / DEEPSEEK_API_KEY / ...` | key for the chosen provider |
| `DB_PATH` | SQLite database path, default `data/railpulse_ai.db` |

## Volumes

- `/app/data`: SQLite database (a copy ships in the image; mount a folder here only to use your own `railpulse_ai.db`)
- `/app/reports`: generated weekly reports

## License

The code is under the MIT license; the SNCB data in the image keeps its source's terms. As with every image, it is
your responsibility to check that your use complies with the licenses of the
software it contains.
