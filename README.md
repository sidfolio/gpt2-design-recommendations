# GPT-2 Design Recommendations — Fine-tuning Project

Fine-tuning GPT-2 on a corpus of design books to generate context-aware design recommendations.

## Project Structure

```
.
├── clean_corpus.py          # Step 1 — PDF-to-TXT artifact cleaner
├── format_paragraphs.py     # Step 2 — Header/bullet removal, paragraph formatter
├── cleaned/                 # Final cleaned corpus (output of both scripts)
│   ├── ai_design.txt
│   ├── art_from_nature.txt
│   ├── better_world.txt
│   ├── data_driven.txt
│   ├── design_interface.txt
│   ├── emotional_design.txt
│   ├── field_guide_hcd.txt
│   ├── industrial_arts.txt
│   ├── industrial_design.txt
│   ├── interaction_design.txt
│   ├── japanese_design.txt
│   ├── norman.txt
│   ├── processing.txt
│   └── storytelling_ux.txt
└── TRAINING/
    ├── train_design.py      # Exploration run — trains but does NOT save the model
    └── save_design.py       # Final run — trains and saves model checkpoint
```

## Corpus

14 design books spanning HCD, UX, industrial design, emotional design, data visualization, and more. Raw PDFs were converted to TXT and cleaned through a two-stage pipeline:

1. **`clean_corpus.py`** — fixes ligatures, rejoins hyphenated line breaks, strips single-char runs, spaced-letter headers, page numbers, and publisher boilerplate
2. **`format_paragraphs.py`** — removes section headers (ALL-CAPS, numbered, roman numerals), strips bullets, converts everything to flowing paragraph text

## Training Scripts

### `train_design.py` — Exploration / Hyperparameter Tuning
- Trains GPT-2 on the full cleaned corpus
- Logs loss and Shannon entropy per epoch
- Generates design-recommendation samples at the end
- **Does not save** — use this to find good hyperparameters

### `save_design.py` — Final Training Run
- Identical training logic to `train_design.py`
- Saves model + tokenizer to `TRAINING/model_checkpoint_design/`
- Use once you're happy with the settings from the exploration run

### Key Features
- Per-epoch corpus shuffle with `random.Random(SEED + epoch)` for deterministic, interleaved training
- Mixed-precision training via `torch.amp.autocast`
- Gradient clipping to prevent exploding gradients
- Shannon entropy monitoring as a training health metric (expected range: 6–11 bits)
- Broken-axis entropy plot for visualizing both fine-grained and full-scale trends

## Requirements

```
torch
transformers
matplotlib
numpy
```

Install with:
```bash
pip install torch transformers matplotlib numpy
```

## Usage

```bash
# Step 1 — Clean the raw corpus
python clean_corpus.py

# Step 2 — Convert to paragraph format
python format_paragraphs.py

# Step 3 — Explore hyperparameters
python TRAINING/train_design.py

# Step 4 — Final training run (saves checkpoint)
python TRAINING/save_design.py
```

## Notes

- Model checkpoints are excluded from version control (`.gitignore`) due to file size — save them separately
- Training plots (`.png`) are also excluded and regenerated on each run
- `SEED` in both training scripts must match for reproducible results
