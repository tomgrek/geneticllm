# AI Magic — Genetic Prompt Optimizer

Combines **genetic algorithms** with **LLM calls** to automatically evolve better system prompts for any task.

## How it works

```
Seed prompts
     │
     ▼
┌─────────────────────────────────────────────────────┐
│                  Generation loop                    │
│                                                     │
│  1. Evaluate fitness                                │
│     • Run each candidate prompt against test cases  │
│     • LLM-as-judge scores each response 1–10        │
│                                                     │
│  2. Select parents (tournament selection)           │
│                                                     │
│  3. Crossover  ← LLM merges two parent prompts      │
│                                                     │
│  4. Mutate     ← LLM applies a random improvement  │
│                                                     │
│  5. Keep elite candidates unchanged                 │
└─────────────────────────────────────────────────────┘
     │
     ▼
Best evolved prompt
```

The LLM participates at **every stage**: fitness evaluation, crossover, and mutation.

## Quick start

```bash
# OpenAI
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=gpt-4o-mini

# — or — Ollama (local)

```
sudo docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway -v open-webui:/app/backend/data --name open-webui --restart always ghcr.io/open-webui/open-webui:main
```
ollama run vaultbox/qwen3.5-uncensored:9b --think=false

export OPENAI_API_KEY=ollama
export OPENAI_BASE_URL=http://localhost:11434/v1
export LLM_MODEL="qwen3.5:latest" or "vaultbox/qwen3.5-uncensored:9b"

python example.py
```

## File layout

| File | Purpose |
|------|---------|
| `config.py` | All tuneable settings (population size, generations, etc.) |
| `llm.py` | Lightweight OpenAI-compatible REST client |
| `chromosome.py` | A candidate prompt + LLM-powered crossover & mutation |
| `fitness.py` | Evaluates a prompt against test cases using a judge LLM |
| `population.py` | Tournament selection, elitism, generation stepping |
| `optimizer.py` | Main GA loop |
| `example.py` | Concrete demo: evolve a Python docstring-writing prompt |

## Using your own task

```python
from fitness import TestCase
from optimizer import run

test_cases = [
    TestCase(
        user_message="Summarise this article: ...",
        criteria="Summary is under 50 words, accurate, and neutral in tone.",
    ),
]

seed_prompts = [
    "You are a concise summariser.",
    "You are a news editor. Produce tight, factual summaries.",
]

best = run(seed_prompts=seed_prompts, test_cases=test_cases)
print(best.prompt)
```

## Tuning

Edit `config.py`:

| Setting | Default | Effect |
|---------|---------|--------|
| `POPULATION_SIZE` | 8 | More = wider search, more LLM calls |
| `GENERATIONS` | 6 | More = deeper refinement |
| `ELITE_COUNT` | 2 | Best N prompts always survive |
| `MUTATION_RATE` | 0.4 | Probability of mutating after crossover |
