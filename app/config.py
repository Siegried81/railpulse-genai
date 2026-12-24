"""
Central configuration for RailPulse AI.

Switch LLM_PROVIDER to change which backend answers Text-to-SQL and
consultant-style questions, without touching any other file.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def _numbered_keys(name: str, environ=os.environ) -> list[str]:
    """Collect NAME, NAME_2, NAME_3, ... (stopping at the first gap), skipping empties.

    Lets .env hold several free-tier keys for one provider without a code
    change per key. A key adds rate-limit capacity only when it belongs to
    another Groq account: Groq applies at least its daily cap per account.
    """
    keys = [environ.get(name, "")]
    i = 2
    while f"{name}_{i}" in environ:
        keys.append(environ[f"{name}_{i}"])
        i += 1
    return [k.strip() for k in keys if k.strip()]


# --- LLM provider switch ------------------------------------------------
# One of: "auto", "deepseek", "groq", "ollama", "openrouter", "sambanova", "anthropic".
# "auto" tries AUTO_PROVIDER_ORDER in turn and uses the first that answers.
# Groq leads because its free tier costs nothing; SambaNova's free tier comes
# next, so a Groq rate limit does not spend paid DeepSeek credit; then
# DeepSeek, the OpenRouter free tier, and a local Ollama as a last resort.
# A provider with no key or no local server just raises and is skipped.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
AUTO_PROVIDER_ORDER = ("groq", "sambanova", "deepseek", "openrouter", "ollama")

# --- DeepSeek (hosted, OpenAI-compatible) ---------------------------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")

# --- Anthropic (used for fast prototyping only, not the open-source path)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# --- Ollama (local, free, open-source) -----------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# --- Groq (free-tier hosted open-source models) --------------------------
GROQ_API_KEYS = _numbered_keys("GROQ_API_KEY")  # GROQ_API_KEY, GROQ_API_KEY_2, ...
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# --- OpenRouter (free-tier hosted, OpenAI-compatible) ---------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

# --- SambaNova Cloud (free tier, OpenAI-compatible) -----------------------
SAMBANOVA_API_KEY = os.getenv("SAMBANOVA_API_KEY", "").strip()
SAMBANOVA_URL = os.getenv("SAMBANOVA_URL", "https://api.sambanova.ai/v1/chat/completions")
SAMBANOVA_MODEL = os.getenv("SAMBANOVA_MODEL", "DeepSeek-V3.1")

# --- Database -------------------------------------------------------------
DB_PATH = os.getenv("DB_PATH", "data/railpulse_ai.db")

# ---- API protection (off by default; turn on for a public deploy, e.g. Render) ----
# RAILPULSE_API_KEY unset means /ask and /api/config are open, as in local dev;
# set it and those endpoints require the header `X-API-Key: <key>`.
# RAILPULSE_RATE_LIMIT_PER_MINUTE 0 means no limit; a positive value caps requests
# per client IP per minute. /api/health stays open so a platform health check works.
API_KEY = os.getenv("RAILPULSE_API_KEY", "")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RAILPULSE_RATE_LIMIT_PER_MINUTE", "0"))