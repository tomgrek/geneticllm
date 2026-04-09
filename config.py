import os

# LLM backend — any OpenAI-compatible API (OpenAI, Ollama, LM Studio, etc.)
LLM_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY  = os.environ.get("OPENAI_API_KEY", "ollama")
LLM_MODEL    = os.environ.get("LLM_MODEL", "llama3.2")

# GA parameters
POPULATION_SIZE   = 8    # number of prompt candidates per generation
GENERATIONS       = 6    # how many GA iterations to run
ELITE_COUNT       = 2    # best N candidates carried forward unchanged
TOURNAMENT_SIZE   = 3    # competitors in each selection tournament
MUTATION_RATE     = 0.4  # probability a child is mutated after crossover
# Token limits — these are ceilings, not targets.
# For standard models the model stops when done; for thinking models (DeepSeek-R1,
# QwQ, etc.) the thinking budget expands toward this limit, so keep it reasonable.
MAX_TOKENS_EVAL   = 1500  # task responses: enough for a thorough answer + some thinking
MAX_TOKENS_OPS    = 1000  # crossover / mutation: produces a short prompt, little thinking needed
MAX_TOKENS_JUDGE  = 1000  # judge: needs to reason briefly then emit a single digit
