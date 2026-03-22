# autolearn

**LLMs that learn from their mistakes.** One line to integrate.

```python
from autolearn import wrap
import openai

client = wrap(openai.OpenAI())
# That's it. Your LLM now learns from every failure.
```

## What it does

1. Wraps any OpenAI-compatible client (OpenAI, Anthropic, DeepSeek, local models)
2. Scores every response automatically (or use your own scorer)
3. When responses fail, optionally gets corrections from a stronger model
4. Accumulates failure data in a local SQLite database
5. When enough failures pile up, trains a LoRA adapter automatically
6. Your model gets better at your specific tasks over time

## The problem

Your LLM makes the same mistakes over and over. Fine-tuning is too hard. Prompting hit a ceiling. You're stuck.

**autolearn** closes the loop: failures become training data, training data becomes a better model, automatically.

## Install

```bash
pip install autolearn-ai

# For local training (optional):
pip install autolearn-ai[train]
```

## Quick start

```python
from autolearn import wrap, feedback
import openai

# Wrap your client
client = wrap(openai.OpenAI(), auto_correct=True)

# Use it normally — autolearn intercepts and learns
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Extract the date from: 'Meeting on 2026-03-22'"}]
)

# Optional: give explicit feedback
feedback(
    messages=[{"role": "user", "content": "..."}],
    response="wrong answer",
    score=0.0,
    correction="correct answer"
)
```

## Custom scorer

```python
def my_scorer(messages, response):
    """Return 0.0 (bad) to 1.0 (good)."""
    if "error" in response.lower():
        return 0.0
    if validate_json(response):
        return 1.0
    return 0.5

client = wrap(openai.OpenAI(), scorer=my_scorer)
```

## CLI

```bash
# Check stats
autolearn stats

# Manually trigger training
autolearn train

# Export training data
autolearn export

# Run the demo
autolearn demo --task code
```

## How training works

By default, autolearn trains locally using PEFT/LoRA when 10+ failures accumulate. You can also use RunPod for cloud training:

```bash
export RUNPOD_API_KEY=rpa_...
export AUTOLEARN_RUNPOD_ENDPOINT=your_endpoint_id
```

## Config (environment variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `AUTOLEARN_DIR` | `~/.autolearn` | Where feedback DB and adapters are stored |
| `AUTOLEARN_MIN_FAILURES` | `10` | Failures before auto-training triggers |
| `AUTOLEARN_ENABLED` | `1` | Set to `0` to disable |
| `AUTOLEARN_LOCAL` | `1` | Enable local training |
| `AUTOLEARN_BASE_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Base model for LoRA training |

## Architecture

```
Your app → autolearn wrapper → OpenAI API
                ↓
         Score response
                ↓
         Log to SQLite (failures + corrections)
                ↓
         10+ failures? → Train LoRA adapter
                ↓
         Better model next time
```

## License

MIT
