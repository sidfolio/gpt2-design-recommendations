"""
DESIGN — SAVE MODEL SCRIPT — Windows / NVIDIA GPU version.

Run this once you're happy with the hyperparameters from train_design.py.
Saves the fine-tuned checkpoint to TRAINING/model_checkpoint_design/.

Run from the TRAINING folder:
    python save_design.py

Workflow:
  1. Tune hyperparameters with train_design.py (fast iteration, no save).
  2. Copy the SEED printed at the end of that run into SEED below.
  3. Run this script — the per-epoch shuffles are derived from SEED, so
     training is bit-for-bit identical to the test run.
"""

import os
import glob
import random

import numpy as np
import torch
import torch.nn.utils as nn_utils
from torch.amp import autocast          # device-agnostic AMP (PyTorch >= 1.10)
from torch.cuda.amp import GradScaler  # CUDA scaler (no-op when enabled=False)
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(SCRIPT_DIR, "..", "cleaned")
SAVE_DIR   = os.path.join(SCRIPT_DIR, "model_checkpoint_design")

# ── Hyperparameters ───────────────────────────────────────────────────────────
# Paste the SEED printed by train_design.py to reproduce that run exactly.
# Leave as None to start fresh (training won't be reproducible).
SEED               = None      # ← e.g. SEED = 3142857690
MAX_LENGTH         = 512
MAX_TOKENS         = 60_000
EPOCHS             = 3
LR                 = 2e-5
GRAD_CLIP          = 1.0
TEMPERATURE        = 0.85
TOP_P              = 0.92
REPETITION_PENALTY = 1.3
MAX_NEW_TOKENS     = 120

# ── Seed ─────────────────────────────────────────────────────────────────────
if SEED is not None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    print(f"Seed set to {SEED}\n")
else:
    SEED = random.randint(0, 2**32 - 1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    print(f"⚠️  No SEED set — using random seed {SEED}. "
          f"Training will not be reproducible.\n")

# ── Phase 1: Model & Tokenizer ───────────────────────────────────────────────
print("--- Phase 1: Loading model and tokenizer ---")
model_name = "gpt2"
model     = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
print(f"Using device: {device}")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print()

# ── Phase 2: Load & Chunk Corpus ─────────────────────────────────────────────
print("--- Phase 2: Loading and chunking design corpus ---")

def load_and_chunk(filepath, max_length=MAX_LENGTH, max_tokens=MAX_TOKENS):
    fname = os.path.basename(filepath)
    print(f"  Reading {fname}...")
    with open(filepath, encoding="utf-8") as f:
        text = f.read()
    if not text.strip():
        print(f"    WARNING: {fname} is empty — skipping.")
        return []
    token_ids = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"][0]
    token_ids = token_ids[:max_tokens]
    chunks = [token_ids[i : i + max_length]
              for i in range(0, len(token_ids), max_length)]
    chunks = [c for c in chunks if len(c) == max_length]
    print(f"    {fname}: {len(chunks)} chunks  ({len(token_ids):,} tokens capped)")
    return chunks

txt_files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.txt")))
if not txt_files:
    raise FileNotFoundError(
        f"No .txt files found in:\n  {CORPUS_DIR}\n"
        "Make sure the cleaned corpus folder path is correct."
    )

all_chunks = []
file_stats = []
for fpath in txt_files:
    chunks = load_and_chunk(fpath)
    file_stats.append((os.path.basename(fpath), len(chunks)))
    all_chunks.extend(chunks)

if not all_chunks:
    raise ValueError("All corpus files were empty or produced no full chunks.")

print(f"\nCorpus summary:")
for name, n in file_stats:
    print(f"  {name:<35} {n:>5} chunks")
print(f"  {'TOTAL':<35} {len(all_chunks):>5} chunks")
print(f"\nTraining on {len(all_chunks)} chunks.\n")

# ── Phase 3: Training ─────────────────────────────────────────────────────────
print("--- Phase 3: Training ---")
model     = model.to(device)
optimizer = AdamW(model.parameters(), lr=LR)
scaler    = GradScaler(enabled=USE_AMP)

for epoch in range(EPOCHS):
    # ── Re-shuffle every epoch for genuine interleaving ──────────────────────
    # Derived from SEED so the sequence is identical to train_design.py
    # when the same SEED is used.
    epoch_chunks = list(all_chunks)
    epoch_rng    = random.Random(SEED + epoch)
    epoch_rng.shuffle(epoch_chunks)

    model.train()
    total_loss = 0
    steps      = 0
    print(f"  Epoch {epoch + 1}/{EPOCHS}")

    for i, chunk in enumerate(epoch_chunks):
        try:
            # BUG FIX: zero_grad at the TOP of each step so that an exception
            # mid-step never leaves stale gradients that corrupt the next step.
            optimizer.zero_grad()

            input_ids = chunk.unsqueeze(0).to(device)

            with autocast(device_type=device.type, enabled=USE_AMP):
                outputs = model(input_ids, labels=input_ids)
                loss    = outputs.loss

            scaler.scale(loss).backward()

            # Unscale before clipping so threshold is in true gradient space
            scaler.unscale_(optimizer)
            nn_utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            steps      += 1

            if (i + 1) % 10 == 0:
                print(f"    Chunk {i + 1:>4}/{len(epoch_chunks)} — Loss: {loss.item():.4f}")

        except Exception as e:
            print(f"    Warning: chunk {i} skipped — {e}")
            # BUG FIX: always call scaler.update() in the except path to keep
            # GradScaler's internal state machine consistent across iterations.
            scaler.update()
            optimizer.zero_grad()
            continue

    avg_loss = total_loss / max(steps, 1)
    print(f"  Epoch {epoch + 1} done — Avg Loss: {avg_loss:.4f}  "
          f"({steps}/{len(epoch_chunks)} steps)\n")

    if device.type == "cuda":
        torch.cuda.empty_cache()

print("Training complete.\n")

# ── Phase 4: Save Checkpoint ─────────────────────────────────────────────────
print(f"--- Phase 4: Saving model to {SAVE_DIR} ---")
os.makedirs(SAVE_DIR, exist_ok=True)
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"Model saved to: {SAVE_DIR}\n")

# ── Phase 5: Hyperparameter Summary ──────────────────────────────────────────
print("--- Hyperparameters used ---")
print(f"  Seed:                {SEED}")
print(f"  Epochs:              {EPOCHS}")
print(f"  Learning rate:       {LR}")
print(f"  Gradient clip:       {GRAD_CLIP}")
print(f"  Chunk size:          {MAX_LENGTH} tokens")
print(f"  Max tokens/file:     {MAX_TOKENS:,}")
print(f"  AMP (mixed prec.):   {USE_AMP}")
print(f"  Temperature:         {TEMPERATURE}")
print(f"  Top-p:               {TOP_P}")
print(f"  Repetition penalty:  {REPETITION_PENALTY}")
print(f"  Max new tokens:      {MAX_NEW_TOKENS}")
print()

# ── Phase 6: Design Recommendation Test Prompts ───────────────────────────────
print("--- Phase 6: Design recommendation outputs ---\n")

prompts = [
    # Usability & interface principles
    "When a user cannot find the navigation menu, the designer should",
    "The most important principle of good interface design is",
    "To reduce cognitive load in a complex product,",
    "A well-designed affordance tells the user",

    # User-centered process
    "Human-centered design begins with",
    "Before designing a new product, the first step is to",
    "Prototyping early in the design process helps because",
    "Observing users in their natural environment allows designers to",

    # Aesthetics & emotion
    "The relationship between aesthetics and usability suggests that",
    "When a product is visually appealing, users tend to",
    "Emotional design works at three levels:",
    "A product that creates a strong emotional connection with its user",

    # Specific design recommendations
    "To improve the accessibility of this interface, I would recommend",
    "For elderly users interacting with a touchscreen device,",
    "The best way to communicate visual hierarchy on a webpage is",
    "When two design goals conflict — usability and aesthetics —",

    # Design critique & reflection
    "The reason this design fails is",
    "A common mistake designers make when designing for the first time is",
    "Good design is often invisible because",
    "The difference between a functional product and a great product is",
]

model.eval()
print(f"{'─'*60}")
for prompt in prompts:
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                no_repeat_ngram_size=4,
                # BUG FIX: explicitly set pad_token_id to prevent the model from
                # stopping early and to suppress the generation warning.
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"PROMPT:  {prompt}")
        print(f"OUTPUT:  {text}")
        print(f"{'─'*60}")
    except Exception as e:
        print(f"Error on '{prompt}': {e}\n")

print("\n--- Done! ---")
print(f"Checkpoint saved to: {SAVE_DIR}")
