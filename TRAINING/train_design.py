#!/usr/bin/env python3
"""
DESIGN — TRAIN/TEST SCRIPT — Windows / NVIDIA GPU version.

Use this for test runs to explore hyperparameters. Does NOT save the model.
Once outputs look good, run save_design.py to do a final run and save.

Run from the TRAINING folder:
    python train_design.py

Corpus: cleaned design books from ../cleaned/
No injection, no foreign corpora — straightforward causal language model
fine-tuning on the design corpus.
"""

import os
import glob
import random
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.utils as nn_utils
from torch.amp import autocast          # device-agnostic AMP (PyTorch >= 1.10)
from torch.cuda.amp import GradScaler  # CUDA scaler (no-op when enabled=False)
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(SCRIPT_DIR, "..", "cleaned")

RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")

# ── Seed ─────────────────────────────────────────────────────────────────────
# Leave as random for exploration, or paste a fixed integer to reproduce a run.
SEED = random.randint(0, 2**32 - 1)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f"\n{'='*55}")
print(f"  DESIGN Training — Test Run")
print(f"  SEED: {SEED}")
print(f"  Copy this into save_design.py to reproduce.")
print(f"{'='*55}\n")

# ── Phase 1: Model & Tokenizer ───────────────────────────────────────────────
print("--- Phase 1: Loading model and tokenizer ---")
model_name = "gpt2"
model     = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"   # AMP only benefits CUDA; no-op on CPU
print(f"Using device: {device}")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("Model and tokenizer loaded.\n")

# ── Hyperparameters ───────────────────────────────────────────────────────────
# Edit these before each run to explore behaviour.
MAX_LENGTH         = 512    # GPT-2's natural context window
MAX_TOKENS         = 60_000 # Token budget per file (raise if your GPU has >8 GB VRAM)
EPOCHS             = 3      # 3–5 is typical for fine-tuning; start here
LR                 = 2e-5   # Conservative LR to preserve GPT-2's priors
GRAD_CLIP          = 1.0    # Max gradient norm — prevents spikes destabilising training
TEMPERATURE        = 0.85   # Lower = more focused; raise toward 1.0 for more variety
TOP_P              = 0.92   # Nucleus sampling — good balance for domain text
REPETITION_PENALTY = 1.3    # Penalise repeated n-grams in generated text
MAX_NEW_TOKENS     = 120    # Long enough to see a real design recommendation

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
    # Drop the final partial chunk so every chunk is exactly max_length tokens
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
print(f"  {'TOTAL':<35} {len(all_chunks):>5} chunks\n")

# ── Phase 3: Training ─────────────────────────────────────────────────────────
print("--- Phase 3: Setting up training ---")

def shannon_entropy(tokens):
    """Shannon entropy (bits) of token-ID distribution in a single chunk.
    Note: this is a per-chunk snapshot, not an epoch average — used to
    check for collapse (entropy < 7.0 is a warning sign).
    """
    # .contiguous() guards against non-contiguous slices crashing .numpy()
    arr    = tokens.contiguous().numpy() if torch.is_tensor(tokens) else np.array(tokens)
    counts = np.bincount(arr)
    probs  = counts[counts > 0] / len(arr)
    return float(-np.sum(probs * np.log2(probs)))

def train(model, all_chunks, seed, epochs=EPOCHS):
    model     = model.to(device)
    optimizer = AdamW(model.parameters(), lr=LR)
    scaler    = GradScaler(enabled=USE_AMP)

    entropy_values = []
    loss_values    = []

    print(f"Starting training — {epochs} epoch(s), {len(all_chunks)} chunks total\n")

    for epoch in range(epochs):
        # ── Re-shuffle every epoch for genuine interleaving ──────────────────
        # Each epoch gets its own deterministic shuffle derived from SEED,
        # so train_design.py and save_design.py produce identical sequences
        # when given the same seed.
        epoch_chunks = list(all_chunks)
        epoch_rng    = random.Random(seed + epoch)
        epoch_rng.shuffle(epoch_chunks)

        print(f"  --- Epoch {epoch + 1}/{epochs} ---")
        model.train()
        total_loss = 0
        steps      = 0      # counts only successful gradient steps
        last_chunk = None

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

                # Unscale before clipping so the clip threshold is in true gradient space
                scaler.unscale_(optimizer)
                nn_utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                steps      += 1
                last_chunk  = chunk.contiguous()   # .contiguous() for safe .numpy() later

                if (i + 1) % 10 == 0:
                    print(f"    Chunk {i + 1:>4}/{len(epoch_chunks)} — Loss: {loss.item():.4f}")

            except Exception as e:
                print(f"    Warning: chunk {i} skipped — {e}")
                # BUG FIX: always call scaler.update() in the except path to keep
                # GradScaler's internal state machine consistent across iterations.
                scaler.update()
                optimizer.zero_grad()
                continue

        # Use actual successful steps as divisor so skipped chunks don't deflate avg
        avg_loss = total_loss / max(steps, 1)

        # BUG FIX: guard against empty epoch_chunks (all files skipped) before indexing
        if epoch_chunks:
            entropy = shannon_entropy(
                last_chunk if last_chunk is not None else epoch_chunks[0]
            )
        else:
            entropy = float("nan")

        loss_values.append(avg_loss)
        entropy_values.append(entropy)

        print(f"  Epoch {epoch + 1} complete — Avg Loss: {avg_loss:.4f}, "
              f"Entropy: {entropy:.4f}  ({steps}/{len(epoch_chunks)} steps)")
        if not np.isnan(entropy) and entropy < 7.0:
            print(f"  ⚠️  LOW ENTROPY WARNING — model may be collapsing.")
        print()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("Training complete.\n")
    return model, loss_values, entropy_values

model, loss_values, entropy_values = train(model, all_chunks, SEED)

# ── Phase 4: Plots ────────────────────────────────────────────────────────────
print("--- Phase 4: Plotting loss and entropy ---")

def plot_entropy(entropy_values, save_path):
    """Plot entropy evolution and save to save_path.
    Handles its own save/close so the caller never operates on a stale figure.
    """
    # BUG FIX: filter NaN values while keeping epoch numbers aligned
    pairs = [(i + 1, e) for i, e in enumerate(entropy_values) if not np.isnan(e)]
    if not pairs:
        print("  No valid entropy values to plot — skipping entropy plot.")
        return

    epochs, values = zip(*pairs)
    mn, mx = min(values), max(values)
    pad    = max((mx - mn) * 0.5, 0.05)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    fig.subplots_adjust(hspace=0.08)

    for ax in (ax_top, ax_bot):
        ax.bar(epochs, values, color="steelblue", edgecolor="navy", alpha=0.85)

    # Zoomed view — shows fine-grained changes between epochs
    ax_top.set_ylim(mn - pad, mx + pad)
    ax_top.set_ylabel("Shannon Entropy (zoomed)", fontsize=12)
    ax_top.set_title("Design Model — Entropy During Training", fontsize=15)
    ax_top.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))

    # Full-scale view — token-ID entropy over a 50k vocab sits in the 6–11 range
    ax_bot.set_ylim(0, 12)
    ax_bot.axhline(y=7.0, color="r", linestyle="--", linewidth=1.5)
    ax_bot.text(0.02, 7.15, "Low entropy warning threshold (7.0)",
                fontsize=10, color="red", transform=ax_bot.get_yaxis_transform())
    ax_bot.set_ylabel("Shannon Entropy (full scale)", fontsize=12)
    ax_bot.set_xlabel("Epoch", fontsize=13)
    ax_bot.set_xticks(epochs)

    # BUG FIX: hide only the inner-facing spines for the broken-axis effect
    # (previous loop was hiding all 4 spines, which broke the visual)
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(bottom=False)

    d  = 0.012
    kw = dict(color="k", clip_on=False, linewidth=1)
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kw)
    ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kw)
    ax_bot.plot((-d, +d), (1 - d, 1 + d), transform=ax_bot.transAxes, **kw)
    ax_bot.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bot.transAxes, **kw)

    # BUG FIX: save and close using the explicit figure reference, not plt.gcf(),
    # so the wrong figure is never saved if something else touched matplotlib state.
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Entropy plot saved: {save_path}")

def plot_loss(loss_values, save_path):
    """Plot training loss and save to save_path."""
    # BUG FIX: guard against empty list (all training failed)
    if not loss_values:
        print("  No loss values to plot — skipping loss plot.")
        return

    epochs = list(range(1, len(loss_values) + 1))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, loss_values, "o-", color="steelblue", linewidth=2, markersize=7)
    ax.fill_between(epochs, loss_values, alpha=0.15, color="steelblue")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Average Loss", fontsize=13)
    ax.set_title("Design Model — Training Loss Over Time", fontsize=15)
    ax.set_xticks(epochs)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Loss plot saved:    {save_path}")

# Save plots to the TRAINING folder (same directory as this script),
# regardless of where the user runs the script from.
plot_entropy(entropy_values,
             os.path.join(SCRIPT_DIR, f"entropy_plot_design_{RUN_TS}.png"))
plot_loss(loss_values,
          os.path.join(SCRIPT_DIR, f"loss_plot_design_{RUN_TS}.png"))
print()

# ── Phase 5: Hyperparameter Summary ──────────────────────────────────────────
print("--- Hyperparameters ---")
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
print("(Model NOT saved — run save_design.py when ready.)\n")
print(f"{'='*55}")
print(f"  SEED: {SEED}")
print(f"  Copy this into save_design.py to reproduce.")
print(f"{'='*55}\n")
