"""
Quick CLI test harness for the RailPulse AI pipeline.

Usage:
    python test_pipeline.py "Which station had the worst average delay this week?"
    python test_pipeline.py             (runs the full smoke-test suite below)
"""

import sys
import time
from app.engine import answer_question
from app.llm_client import LLMConnectionError


def ask(question: str) -> None:
    print(f"\n🗣️  Question: {question}\n")
    try:
        result = answer_question(question)
    except LLMConnectionError as e:
        if e.sql:  # the answer step failed after the query ran
            print(f"🔎 Generated SQL:\n{e.sql}\n")
            print(f"📊 Raw results ({len(e.rows)} rows): {e.rows[:5]}\n")
        raise
    except ValueError as e:
        print(f"🔎 Generated SQL:\n{e.sql}\n")
        print(f"⛔ Not run: {e}")
        return

    print(f"🤖 SQL written by: {result['sql_by']}")
    if result["sql"] is None:
        print(f"🚫 Out of scope: {result['answer']}\n")
        return

    print(f"🔎 Generated SQL:\n{result['sql']}\n")
    print(f"📊 Raw results ({len(result['rows'])} rows): {result['rows'][:5]}\n")
    print(f"💬 RailPulse Consultant says ({result['answer_by']}):\n{result['answer']}\n")
    if result["ungrounded"]:
        print(f"⚠️  UNGROUNDED figures (not in the results): {result['ungrounded']}\n")


SMOKE_TEST_QUESTIONS = [
    # Core delay / ranking questions
    "Which station had the worst average delay this week?",
    "What is the average delay in minutes for Bruxelles-Central today?",
    "Show me the 10 most delayed trains at Anvers-Central.",
    "Which station has the most train traffic?",

    # Aggregates / percentages
    "What percentage of trains were on time overall?",
    "What is the on-time rate per delay severity category?",
    "How many trains were canceled today?",
    "List the top 5 stations by cancellation count.",

    # Time-based patterns
    "What hour of the day has the most delays?",
    "How does average delay compare between weekdays and weekends?",
    "What is the average delay per day of the week?",
    "What is the busiest hour for train departures at Liège-Guillemins?",

    # Joins / categories
    "Which train category has the most delays?",

    # Comparisons
    "Compare average delay between Bruxelles-Central and Anvers-Central.",

    # Known data limitations -- should gracefully decline, not hallucinate
    "Which platform at Bruxelles-Central had the worst average delay this morning?",
    "Which direction has the most delayed trains?",
    "Which stations have wheelchair accessible boarding?",

    # Out-of-scope 
    "What was the weather like at Bruxelles-Central?",
    "How much does a ticket to Bruges cost?",
]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
    else:
        for i, q in enumerate(SMOKE_TEST_QUESTIONS):
            try:
                ask(q)
            except LLMConnectionError as e:
                print(f"⚠️  Skipped (backend issue): {e}\n")
            # Small pacing delay between questions so free-tier rate limits
            # (commonly ~20 requests/minute) aren't tripped by running the
            # whole smoke-test suite back to back.
            if i < len(SMOKE_TEST_QUESTIONS) - 1:
                time.sleep(2)