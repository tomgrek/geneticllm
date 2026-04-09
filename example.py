"""
Evolve a system prompt that makes an LLM write excellent Python docstrings.

Run:
    export OPENAI_API_KEY=sk-...        # or "ollama" for local
    export OPENAI_BASE_URL=https://api.openai.com/v1
    export LLM_MODEL=gpt-4o-mini
    python example.py
"""

from fitness import TestCase
from optimizer import run

# ---------------------------------------------------------------------------
# Seed population — hand-written starting points with varying strategies
# ---------------------------------------------------------------------------
SEED_PROMPTS = [
    "You are a Python documentation assistant. Write clear, concise docstrings.",

    (
        "You are an expert Python developer. "
        "When given a Python function, write a Google-style docstring that includes: "
        "a one-line summary, an Args section describing each parameter with its type, "
        "and a Returns section. Be concise."
    ),

    (
        "You write NumPy-style Python docstrings. "
        "For every function, include a short summary, a Parameters section with types "
        "and descriptions, and a Returns section. Use proper reStructuredText formatting."
    ),

    (
        "You are a senior engineer doing code review. "
        "Add a docstring that explains WHAT the function does, WHY it exists, "
        "and any non-obvious GOTCHAS. Do not repeat the function signature."
    ),
]

# ---------------------------------------------------------------------------
# Test cases — each pairs a function snippet with scoring criteria
# ---------------------------------------------------------------------------
TEST_CASES = [
    TestCase(
        user_message=(
            "Write a docstring for this Python function:\n\n"
            "def clamp(value, lo, hi):\n"
            "    return max(lo, min(hi, value))"
        ),
        criteria=(
            "The docstring accurately describes clamping a value between lo and hi. "
            "It documents all three parameters with types and a brief description. "
            "It documents the return value. It is formatted consistently."
        ),
    ),
    TestCase(
        user_message=(
            "Write a docstring for this Python function:\n\n"
            "def retry(fn, max_attempts=3, delay=1.0):\n"
            "    for attempt in range(max_attempts):\n"
            "        try:\n"
            "            return fn()\n"
            "        except Exception:\n"
            "            if attempt == max_attempts - 1:\n"
            "                raise\n"
            "            time.sleep(delay)"
        ),
        criteria=(
            "The docstring explains the retry-with-delay behaviour. "
            "It documents fn, max_attempts, and delay including their types and defaults. "
            "It mentions the exception re-raise on final attempt. "
            "Clear and professional."
        ),
    ),
    TestCase(
        user_message=(
            "Write a docstring for this Python function:\n\n"
            "def flatten(nested):\n"
            "    result = []\n"
            "    for item in nested:\n"
            "        if isinstance(item, list):\n"
            "            result.extend(flatten(item))\n"
            "        else:\n"
            "            result.append(item)\n"
            "    return result"
        ),
        criteria=(
            "The docstring explains recursive flattening of a nested list. "
            "Documents the input type (nested list) and return type (flat list). "
            "Mentions that it handles arbitrary nesting depth."
        ),
    ),
]

# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print(" Genetic Prompt Optimizer — Python Docstring Task")
    print("=" * 60)
    print(f"Seeds: {len(SEED_PROMPTS)}  |  Test cases: {len(TEST_CASES)}\n")

    best = run(
        seed_prompts=SEED_PROMPTS,
        test_cases=TEST_CASES,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print(" BEST EVOLVED PROMPT")
    print("=" * 60)
    print(f"Fitness: {best.fitness:.4f}\n")
    print(best.prompt)
