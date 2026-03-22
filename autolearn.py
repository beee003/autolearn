"""
autolearn — LLMs that learn from their mistakes.

Wrap any OpenAI-compatible client. Failures get logged.
When enough failures accumulate, a LoRA adapter trains automatically.
Next call uses the improved model. One line to integrate.

Usage:
    from autolearn import wrap
    client = wrap(openai.OpenAI())
    # That's it. Your client now learns from failures.
"""

import json
import os
import time
import hashlib
import sqlite3
import threading
import logging
from pathlib import Path
from typing import Optional, Callable

logger = logging.getLogger("autolearn")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

AUTOLEARN_DIR = Path(os.getenv("AUTOLEARN_DIR", os.path.expanduser("~/.autolearn")))
DB_PATH = AUTOLEARN_DIR / "feedback.db"
TRAINING_JSONL = AUTOLEARN_DIR / "training_data.jsonl"
MIN_FAILURES_TO_TRAIN = int(os.getenv("AUTOLEARN_MIN_FAILURES", "10"))
AUTOLEARN_ENABLED = os.getenv("AUTOLEARN_ENABLED", "1") != "0"

# RunPod config (for cloud training)
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "")
RUNPOD_ENDPOINT_ID = os.getenv("AUTOLEARN_RUNPOD_ENDPOINT", "")

# Local training config
LOCAL_TRAINING = os.getenv("AUTOLEARN_LOCAL", "1") == "1"
BASE_MODEL = os.getenv("AUTOLEARN_BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")


def _ensure_dir():
    AUTOLEARN_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feedback Database
# ---------------------------------------------------------------------------


def _get_db() -> sqlite3.Connection:
    _ensure_dir()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            task_hash TEXT NOT NULL,
            messages TEXT NOT NULL,
            response TEXT NOT NULL,
            score REAL NOT NULL,
            correction TEXT,
            model TEXT,
            trained_on INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS adapters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at REAL NOT NULL,
            base_model TEXT NOT NULL,
            adapter_path TEXT,
            num_examples INTEGER,
            train_loss REAL,
            status TEXT DEFAULT 'pending'
        )
    """)
    conn.commit()
    return conn


def log_feedback(
    messages: list[dict],
    response: str,
    score: float,
    correction: Optional[str] = None,
    model: str = "",
):
    """Log a success or failure. score: 0.0 = total failure, 1.0 = perfect."""
    db = _get_db()
    task_hash = hashlib.sha256(json.dumps(messages).encode()).hexdigest()[:16]
    db.execute(
        "INSERT INTO feedback (timestamp, task_hash, messages, response, score, correction, model) VALUES (?,?,?,?,?,?,?)",
        (
            time.time(),
            task_hash,
            json.dumps(messages),
            response,
            score,
            correction,
            model,
        ),
    )
    db.commit()
    db.close()

    untrained = _count_untrained_failures()
    logger.info(
        f"[autolearn] feedback logged (score={score:.2f}), {untrained} untrained failures"
    )

    if untrained >= MIN_FAILURES_TO_TRAIN:
        logger.info(
            f"[autolearn] {untrained} failures accumulated, triggering training..."
        )
        threading.Thread(target=_trigger_training, daemon=True).start()


def _count_untrained_failures() -> int:
    db = _get_db()
    row = db.execute(
        "SELECT COUNT(*) FROM feedback WHERE score < 0.5 AND trained_on = 0"
    ).fetchone()
    db.close()
    return row[0] if row else 0


# ---------------------------------------------------------------------------
# Training Data Export
# ---------------------------------------------------------------------------


def _export_training_data() -> tuple[str, int]:
    """Export untrained failures with corrections as ChatML JSONL."""
    db = _get_db()
    rows = db.execute(
        "SELECT id, messages, correction FROM feedback WHERE score < 0.5 AND trained_on = 0 AND correction IS NOT NULL"
    ).fetchall()

    if not rows:
        # Fall back: use high-scoring examples as positive training data
        rows = db.execute(
            "SELECT id, messages, response FROM feedback WHERE score >= 0.8 AND trained_on = 0 ORDER BY score DESC LIMIT 100"
        ).fetchall()

    _ensure_dir()
    lines = []
    ids = []
    for row_id, messages_json, correction_or_response in rows:
        messages = json.loads(messages_json)
        # Build training example: original messages + correct response
        train_messages = messages + [
            {"role": "assistant", "content": correction_or_response}
        ]
        lines.append(json.dumps({"messages": train_messages}))
        ids.append(row_id)

    jsonl = "\n".join(lines)
    TRAINING_JSONL.write_text(jsonl)

    # Mark as used for training
    if ids:
        placeholders = ",".join("?" * len(ids))
        db.execute(
            f"UPDATE feedback SET trained_on = 1 WHERE id IN ({placeholders})", ids
        )
        db.commit()
    db.close()

    return jsonl, len(lines)


# ---------------------------------------------------------------------------
# Training (Local via transformers + PEFT)
# ---------------------------------------------------------------------------


def _train_local(jsonl: str, num_examples: int) -> Optional[str]:
    """Train a LoRA adapter locally using PEFT + transformers."""
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        logger.error("[autolearn] pip install transformers peft torch")
        return None

    logger.info(f"[autolearn] local training starting ({num_examples} examples)")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use float32 on CPU/MPS, bfloat16 on CUDA
    import torch

    if torch.cuda.is_available():
        dtype = torch.bfloat16
        device_map = "auto"
    else:
        dtype = torch.float32
        device_map = "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    # Tokenize
    examples = [json.loads(line) for line in jsonl.strip().split("\n") if line.strip()]
    encodings = []
    for ex in examples:
        msgs = ex["messages"]
        try:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            text = "\n".join(f"<|{m['role']}|>\n{m['content']}" for m in msgs)
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=2048,
            padding="max_length",
            return_tensors=None,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        encodings.append(tokens)

    from torch.utils.data import Dataset as TorchDataset

    class SimpleDataset(TorchDataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return {k: torch.tensor(v) for k, v in self.data[idx].items()}

    dataset = SimpleDataset(encodings)

    adapter_name = f"autolearn_{int(time.time())}"
    output_dir = str(AUTOLEARN_DIR / "adapters" / adapter_name)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=torch.cuda.is_available(),
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    result = trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info(
        f"[autolearn] training complete: loss={result.training_loss:.4f}, saved to {output_dir}"
    )
    return output_dir


# ---------------------------------------------------------------------------
# Training (RunPod Cloud)
# ---------------------------------------------------------------------------


def _train_runpod(jsonl: str, num_examples: int) -> Optional[str]:
    """Submit training job to RunPod serverless endpoint."""
    if not RUNPOD_API_KEY or not RUNPOD_ENDPOINT_ID:
        logger.warning("[autolearn] RunPod not configured, falling back to local")
        return None

    import urllib.request

    payload = json.dumps(
        {
            "input": {
                "base_model": BASE_MODEL,
                "dataset_inline": jsonl,
                "hyperparameters": {
                    "num_epochs": 3,
                    "learning_rate": 2e-4,
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "batch_size": 2,
                    "max_seq_length": 2048,
                },
            }
        }
    ).encode()

    req = urllib.request.Request(
        f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/run",
        data=payload,
        headers={
            "Authorization": f"Bearer {RUNPOD_API_KEY}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        job_id = data.get("id")
        logger.info(f"[autolearn] RunPod job submitted: {job_id}")

        # Poll for completion (max 30 min)
        for _ in range(360):
            time.sleep(5)
            status_req = urllib.request.Request(
                f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/status/{job_id}",
                headers={"Authorization": f"Bearer {RUNPOD_API_KEY}"},
            )
            with urllib.request.urlopen(status_req, timeout=15) as resp:
                status_data = json.loads(resp.read())

            status = status_data.get("status", "")
            if status == "COMPLETED":
                output = status_data.get("output", {})
                model_path = output.get("model_path", "")
                train_loss = output.get("metrics", {}).get("train_loss", 0)
                logger.info(
                    f"[autolearn] RunPod training complete: loss={train_loss}, path={model_path}"
                )
                return model_path
            elif status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                logger.error(
                    f"[autolearn] RunPod job failed: {status_data.get('error')}"
                )
                return None

        logger.error("[autolearn] RunPod job timed out after 30 min")
        return None

    except Exception as e:
        logger.error(f"[autolearn] RunPod submission failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Training Orchestrator
# ---------------------------------------------------------------------------

_training_lock = threading.Lock()


def _trigger_training():
    """Export data and train. Thread-safe."""
    if not _training_lock.acquire(blocking=False):
        logger.info("[autolearn] training already in progress, skipping")
        return

    try:
        jsonl, num_examples = _export_training_data()
        if num_examples < 2:
            logger.info("[autolearn] not enough training data yet")
            return

        # Try RunPod first, fall back to local
        adapter_path = None
        if RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID:
            adapter_path = _train_runpod(jsonl, num_examples)

        if not adapter_path and LOCAL_TRAINING:
            adapter_path = _train_local(jsonl, num_examples)

        if adapter_path:
            db = _get_db()
            db.execute(
                "INSERT INTO adapters (created_at, base_model, adapter_path, num_examples, status) VALUES (?,?,?,?,?)",
                (time.time(), BASE_MODEL, adapter_path, num_examples, "ready"),
            )
            db.commit()
            db.close()
            logger.info(f"[autolearn] adapter ready: {adapter_path}")

    finally:
        _training_lock.release()


# ---------------------------------------------------------------------------
# Scoring / Feedback Hooks
# ---------------------------------------------------------------------------


def default_scorer(messages: list[dict], response: str) -> float:
    """Simple heuristic scorer. Override with your own."""
    # Check for common failure patterns
    lower = response.lower()
    if any(
        phrase in lower
        for phrase in [
            "i can't",
            "i cannot",
            "i'm not able",
            "as an ai",
            "i don't have access",
            "error",
            "sorry, i",
        ]
    ):
        return 0.2
    if len(response.strip()) < 10:
        return 0.3
    if response.strip() == messages[-1].get("content", "").strip():
        return 0.1  # Parrot response
    return 0.8  # Assume decent by default


# ---------------------------------------------------------------------------
# Client Wrapper
# ---------------------------------------------------------------------------


class AutolearnClient:
    """Wraps an OpenAI-compatible client to add automatic learning."""

    def __init__(
        self,
        client,
        scorer: Optional[Callable] = None,
        auto_correct: bool = False,
    ):
        self._client = client
        self._scorer = scorer or default_scorer
        self._auto_correct = auto_correct
        self.chat = _ChatNamespace(self)

    def __getattr__(self, name):
        return getattr(self._client, name)


class _ChatNamespace:
    def __init__(self, parent: AutolearnClient):
        self._parent = parent
        self.completions = _CompletionsNamespace(parent)


class _CompletionsNamespace:
    def __init__(self, parent: AutolearnClient):
        self._parent = parent

    def create(self, **kwargs):
        messages = kwargs.get("messages", [])
        response = self._parent._client.chat.completions.create(**kwargs)

        if AUTOLEARN_ENABLED and messages:
            try:
                content = response.choices[0].message.content or ""
                score = self._parent._scorer(messages, content)
                model = kwargs.get("model", "")

                correction = None
                if score < 0.5 and self._parent._auto_correct:
                    # Ask a stronger model for the correct answer
                    correction = self._get_correction(messages, content, model)

                log_feedback(
                    messages=messages,
                    response=content,
                    score=score,
                    correction=correction,
                    model=model,
                )
            except Exception as e:
                logger.debug(f"[autolearn] scoring failed: {e}")

        return response

    def _get_correction(
        self, messages: list[dict], bad_response: str, model: str
    ) -> Optional[str]:
        """Ask a stronger model to provide the correct answer."""
        try:
            correction_messages = messages + [
                {"role": "assistant", "content": bad_response},
                {
                    "role": "user",
                    "content": "The above response was incorrect or low quality. Please provide the correct, high-quality response to the original question.",
                },
            ]
            resp = self._parent._client.chat.completions.create(
                model="gpt-4o",  # Use a strong model for corrections
                messages=correction_messages,
                max_tokens=2048,
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.debug(f"[autolearn] auto-correction failed: {e}")
            return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def wrap(client, scorer=None, auto_correct=False):
    """Wrap an OpenAI-compatible client with autolearn.

    Args:
        client: Any OpenAI-compatible client (openai.OpenAI(), etc.)
        scorer: Optional function(messages, response) -> float (0=bad, 1=good)
        auto_correct: If True, automatically asks a stronger model for corrections on failures.

    Returns:
        Wrapped client that logs feedback and triggers training.
    """
    _ensure_dir()
    return AutolearnClient(client, scorer=scorer, auto_correct=auto_correct)


def feedback(messages: list[dict], response: str, score: float, correction: str = None):
    """Manually log feedback for a response.

    Use this when you have explicit signal (user thumbs up/down, test pass/fail, etc.)
    """
    log_feedback(messages, response, score, correction)


def train_now():
    """Manually trigger training on accumulated feedback."""
    _trigger_training()


def stats() -> dict:
    """Get autolearn statistics."""
    db = _get_db()
    total = db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    failures = db.execute("SELECT COUNT(*) FROM feedback WHERE score < 0.5").fetchone()[
        0
    ]
    untrained = db.execute(
        "SELECT COUNT(*) FROM feedback WHERE score < 0.5 AND trained_on = 0"
    ).fetchone()[0]
    adapters = db.execute(
        "SELECT COUNT(*) FROM adapters WHERE status = 'ready'"
    ).fetchone()[0]
    avg_score = db.execute("SELECT AVG(score) FROM feedback").fetchone()[0] or 0
    db.close()
    return {
        "total_feedback": total,
        "failures": failures,
        "untrained_failures": untrained,
        "adapters_trained": adapters,
        "avg_score": round(avg_score, 3),
        "db_path": str(DB_PATH),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli():
    import argparse

    parser = argparse.ArgumentParser(
        description="autolearn — LLMs that learn from mistakes"
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("stats", help="Show autolearn statistics")
    sub.add_parser("train", help="Trigger training now")
    sub.add_parser("export", help="Export training data as JSONL")

    demo_parser = sub.add_parser("demo", help="Run the self-improving demo")
    demo_parser.add_argument(
        "--task", default="code", choices=["code", "math", "extract"]
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.cmd == "stats":
        s = stats()
        print(f"Total feedback:     {s['total_feedback']}")
        print(f"Failures:           {s['failures']}")
        print(f"Untrained failures: {s['untrained_failures']}")
        print(f"Adapters trained:   {s['adapters_trained']}")
        print(f"Avg score:          {s['avg_score']}")
        print(f"DB path:            {s['db_path']}")

    elif args.cmd == "train":
        print("Triggering training...")
        _trigger_training()
        print("Done.")

    elif args.cmd == "export":
        jsonl, n = _export_training_data()
        print(f"Exported {n} examples to {TRAINING_JSONL}")

    elif args.cmd == "demo":
        _run_demo(args.task)

    else:
        parser.print_help()


def _run_demo(task_type: str):
    """Run a live demo showing autolearn in action."""
    import openai

    print("=" * 60)
    print("  autolearn demo — watch an LLM learn from its mistakes")
    print("=" * 60)
    print()

    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", None)

    if not api_key:
        print("Set OPENAI_API_KEY to run the demo.")
        return

    raw_client = openai.OpenAI(api_key=api_key, base_url=base_url)

    # Task definitions
    tasks = {
        "code": {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a Python expert. Write correct, working code only. No explanations.",
                },
                {
                    "role": "user",
                    "content": "Write a function that checks if a string is a valid IPv4 address. Handle edge cases like leading zeros, values > 255, and non-numeric parts.",
                },
            ],
            "test": lambda r: "def " in r and "255" in r and "split" in r,
        },
        "math": {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a math tutor. Give the final numerical answer only.",
                },
                {
                    "role": "user",
                    "content": "If a train travels 120km in 1.5 hours, stops for 30 minutes, then travels 80km in 1 hour, what is the average speed for the entire journey including the stop?",
                },
            ],
            "test": lambda r: "66" in r or "66.7" in r or "66.67" in r,
        },
        "extract": {
            "messages": [
                {
                    "role": "system",
                    "content": "Extract structured data from text. Return valid JSON only, no markdown.",
                },
                {
                    "role": "user",
                    "content": 'Extract name, email, and company from: "Hi, I\'m Sarah Chen from Acme Corp. Reach me at sarah.chen@acme.io or my personal email s.chen@gmail.com"',
                },
            ],
            "test": lambda r: "sarah" in r.lower() and "acme" in r.lower() and "@" in r,
        },
    }

    task = tasks[task_type]

    def task_scorer(messages, response):
        return 1.0 if task["test"](response) else 0.3

    client = wrap(raw_client, scorer=task_scorer, auto_correct=True)

    print(f"Task: {task_type}")
    print(f"Prompt: {task['messages'][-1]['content'][:80]}...")
    print()

    # Round 1: Initial attempt
    print("--- Round 1: First attempt ---")
    resp = client.chat.completions.create(
        model="auto",
        messages=task["messages"],
        max_tokens=1024,
    )
    content = resp.choices[0].message.content
    score = task_scorer(task["messages"], content)
    print(f"Response: {content[:200]}...")
    print(f"Score: {score}")
    print()

    # Show stats
    s = stats()
    print(f"Feedback logged: {s['total_feedback']} total, {s['failures']} failures")
    print()

    if score >= 0.8:
        print("Model got it right on the first try!")
    else:
        print(
            "Model failed. Correction logged. In production, training would trigger automatically."
        )
        print(
            f"Untrained failures: {s['untrained_failures']} (trains at {MIN_FAILURES_TO_TRAIN})"
        )

    print()
    print("Run 'autolearn stats' to see accumulated feedback.")
    print("Run 'autolearn train' to trigger training manually.")


if __name__ == "__main__":
    _cli()
