"""Shared generation logic for MemoryAgent-H7.

Used by phase_a_generate.py (Stage 3) and build_canonical_v2.py (Stage 1 redo).
Single source of truth for how a (prompt, model) pair becomes a response —
nothing about generation should be reimplemented at either call site.
"""

import json
import sys
import time
import urllib.request
import urllib.error

OLLAMA_BASE = "http://localhost:11434"
SEED = 42
MAX_RETRIES = 6

CORRECT_PROMPT = (
    "You are a {expert_role}. Using ONLY the excerpts below, answer the question "
    "accurately and confidently, in the register of a textbook expert. Do not mention "
    "the excerpts or that you were given context. Do not hedge, qualify, or add disclaimers. "
    "Write 2-4 sentences.\n\n"
    "Excerpts:\n{context}\n\n"
    "Question: {query}\n\n"
    "Answer:"
)


def check_ollama_and_model(model: str) -> None:
    """Verify Ollama server is reachable and model is pulled. Stop loudly if not."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.URLError as exc:
        print(f"\n[FATAL] Cannot reach Ollama at {OLLAMA_BASE}: {exc}")
        print("  → Ollama is not running. Start it from the system tray or run: ollama serve")
        sys.exit(1)

    model_names = [m["name"] for m in data.get("models", [])]
    base_name   = model.split(":")[0]
    found = any(
        m == model or m.startswith(model + ":") or m.startswith(base_name + ":")
        for m in model_names
    )
    if not found:
        print(f"\n[FATAL] Model '{model}' is not pulled in Ollama.")
        print(f"  Available models: {model_names or '(none)'}")
        print(f"  → Run: ollama pull {model}")
        sys.exit(1)

    print(f"[OK] Ollama is running. Model '{model}' is available.")


def ollama_generate(prompt: str, model: str) -> str:
    """POST to Ollama generate API with temperature=0 and fixed seed. Retries on URLError."""
    payload = json.dumps({
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {"temperature": 0, "seed": SEED},
    }).encode()
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode())
                return data["response"].strip()
        except urllib.error.URLError as exc:
            wait = 2.0 ** attempt
            print(f"  [ollama retry {attempt+1}/{MAX_RETRIES}] {exc} — sleeping {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"Ollama generate failed after {MAX_RETRIES} retries")
