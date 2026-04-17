"""
clean_corpus.py
---------------
Cleans PDF-to-txt conversion artifacts from design book corpus files,
preparing them for GPT-2 training.

Fixes applied:
  1. Ligature characters  (ﬁ→fi, ﬀ→ff, ﬃ→ffi, ﬂ→fl, ﬄ→ffl, etc.)
  2. Hyphenated line breaks  ("sy-\nstem" → "system")
  3. Single-character-per-line artifacts (cover/title art)
  4. Spaced-out letter words  ("T E X T B O O K S" → "TEXTBOOKS")
  5. PDF internal file references  (*.indd lines, timestamps)
  6. Standalone page numbers (bare integer lines)
  7. Publisher boilerplate  (ISBN, "All rights reserved", etc.)
  8. Tab characters → spaces
  9. Multiple spaces → single space
 10. Excessive blank lines (3+ → 2)
"""

import re
import os
import shutil

# ── paths ──────────────────────────────────────────────────────────────────
INPUT_DIR  = "/sessions/gifted-dazzling-curie/mnt/txt files"
OUTPUT_DIR = "/sessions/gifted-dazzling-curie/mnt/txt files/cleaned"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── ligature map ───────────────────────────────────────────────────────────
LIGATURES = {
    "\ufb00": "ff",   # ﬀ
    "\ufb01": "fi",   # ﬁ
    "\ufb02": "fl",   # ﬂ
    "\ufb03": "ffi",  # ﬃ
    "\ufb04": "ffl",  # ﬄ
    "\ufb05": "st",   # ﬅ
    "\ufb06": "st",   # ﬆ
    "\u2019": "'",    # right single quote → apostrophe
    "\u2018": "'",    # left single quote
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u2013": "-",    # en dash
    "\u2014": ", ",  # em dash → comma (prevents model from learning em dash overuse)
    "\u2026": "...",  # ellipsis
    "\u00a0": " ",    # non-breaking space
}

# ── regex patterns ─────────────────────────────────────────────────────────
# PDF internal file reference, e.g.: "9780465050659-text.indd   i   8/19/13   5:22 PM"
RE_INDD = re.compile(r"^\s*\S+\.indd\s.*$", re.IGNORECASE)

# Timestamp-only line like "8/19/13   5:22 PM"
RE_TIMESTAMP = re.compile(r"^\s*\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(AM|PM)?\s*$", re.IGNORECASE)

# Standalone page number (just digits, possibly with surrounding spaces)
RE_PAGE_NUM = re.compile(r"^\s*\d{1,4}\s*$")

# Spaced-out word: "T E X T B O O K S"  (single letter, space, single letter, ...)
# Must have at least 3 such pairs and be mostly uppercase
RE_SPACED_WORD = re.compile(r"^(?:[A-Z&]\s){2,}[A-Z]$")

# Single character line (cover art artifact), allow for surrounding whitespace
RE_SINGLE_CHAR = re.compile(r"^\s*[A-Za-z]\s*$")

# Hyphenated line break: word ending in hyphen, continue on next line
RE_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")

# Inline URL — strip URLs embedded anywhere in a content line
# Matches http(s)://... and www.... including trailing punctuation fragments
RE_INLINE_URL = re.compile(r'https?://\S+|www\.[a-z0-9][\S]*', re.IGNORECASE)

# Publisher boilerplate keywords (lines containing only these phrases get stripped)
BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*(ISBN|EISBN|eISBN)[:\s\d\-X]+$", re.IGNORECASE),
    re.compile(r"all rights reserved", re.IGNORECASE),
    re.compile(r"printed in the united states", re.IGNORECASE),
    re.compile(r"library of congress", re.IGNORECASE),
    re.compile(r"cataloging-in-publication", re.IGNORECASE),
    re.compile(r"first published\s+\d{4}", re.IGNORECASE),
    re.compile(r"published by\s+\w", re.IGNORECASE),
    re.compile(r"^\s*www\.[a-z0-9\.\-]+\s*$", re.IGNORECASE),
    re.compile(r"^\s*\$\d+\.\d+\s*(US|CAN|USD|CAD)?\s*/?\s*\$?\d*\.?\d*\s*(CAN|USD|CAD)?\s*$"),
    re.compile(r"cover (design|image)\s+by", re.IGNORECASE),
    re.compile(r"^\s*©\s*\d{4}", re.IGNORECASE),
    re.compile(r"copyright\s+©?\s*\d{4}", re.IGNORECASE),
    # Spaced-digit ISBN / barcode lines  e.g.  "9 7 8 0 4 6 5 0 5 0 6 5 9"
    re.compile(r"^\s*(\d\s){9,}\d\s*$"),
    # Price-only lines  e.g.  "5 1 7 9 9" (5-digit spaced price code)
    re.compile(r"^\s*(\d\s){4}\d\s*$"),
    # Print/production spec lines  e.g.  "B: 0.94"  "4/C + PMS 877"  "PB"
    re.compile(r"^\s*(PB|HC|BASIC|TRADE)\s*$"),
    re.compile(r"^\s*\d+(\.\d+)?\"?\s*[xX]\s*\d+(\.\d+)?\"?\s*$"),  # dimensions
    re.compile(r"^\s*B:\s*\d+\.\d+\s*$"),                             # binding spec
    re.compile(r"^\s*\d+/[cC]\s*\+?\s*(PMS\s*\d+)?"),                # color spec
    re.compile(r"Finish:\s*\w+", re.IGNORECASE),
    # Fraction-only lines like "7/30"
    re.compile(r"^\s*\d+/\d+\s*$"),
    # Non-English publisher boilerplate (Italian/French common patterns)
    re.compile(r"La passione per le conoscenze", re.IGNORECASE),
    re.compile(r"è pubblicato in open access", re.IGNORECASE),
    re.compile(r"FrancoAngeli Open Access", re.IGNORECASE),
    re.compile(r"^\s*Pubblicato con licenza", re.IGNORECASE),
    re.compile(r"Pour saperne di più", re.IGNORECASE),
    re.compile(r"I lettori che desiderano", re.IGNORECASE),
    re.compile(r"^\s*http://bit\.ly/", re.IGNORECASE),
    re.compile(r"^\s*Pagina\s+\d+\s*$", re.IGNORECASE),
    # Standalone publisher name lines (not mid-sentence citations)
    re.compile(r"^\s*FrancoAngeli\s*$", re.IGNORECASE),
    re.compile(r"^\s*FRANCOANGELI\s*$"),
    re.compile(r"^\s*Serie di architettura", re.IGNORECASE),
    re.compile(r"^\s*€\s*\d+[,\.]\d+", re.IGNORECASE),         # Euro price
    re.compile(r"edizione fuori commercio", re.IGNORECASE),
    re.compile(r"Oltre a garantire il deposito", re.IGNORECASE),
    re.compile(r"riviste e collane FrancoAngeli", re.IGNORECASE),
    re.compile(r"ricerca per l'utente e possibilità", re.IGNORECASE),
    re.compile(r"www\.francoangeli\.it", re.IGNORECASE),
    re.compile(r"al servizio .Informatemi.", re.IGNORECASE),
    re.compile(r"^\s*\(http[s]?://bit\.ly/", re.IGNORECASE),   # bitly URLs
    re.compile(r"contenuti ad accesso aperto", re.IGNORECASE),
    re.compile(r"possono consultare il nostro sito", re.IGNORECASE),
    re.compile(r"http://www\.francoangeli", re.IGNORECASE),
    # "accessed Month Day" / "accessed Month Year" citation access dates
    re.compile(r"^\s*\(accessed\s+\w+\.?\s*\d+[,\s]*\d*\)\s*$", re.IGNORECASE),
    # Standalone "purchase from" / "available at" promotional lines
    re.compile(r"purchase\s+from\s+(amazon|bookshop|publisher)", re.IGNORECASE),
    re.compile(r"available\s+at\s+https?://", re.IGNORECASE),
    # Project Gutenberg / promotional reading list references
    re.compile(r"project gutenberg", re.IGNORECASE),
    # "Downloaded from https://..." bibliography lines
    re.compile(r"downloaded from\s+(https?://|http://)", re.IGNORECASE),
    # Bibliography / reference list entries: "Author, A. (Year) Title."
    re.compile(r"^\s*[A-Z][a-z]+,\s+[A-Z]\.\s+\(\d{4}\)", re.IGNORECASE),
]


def fix_ligatures(text: str) -> str:
    for char, replacement in LIGATURES.items():
        text = text.replace(char, replacement)
    return text


def fix_hyphenated_breaks(text: str) -> str:
    """Join words split across lines with a hyphen (or soft-hyphen \xad).
    Removes the hyphen AND the newline so the word is fully reassembled
    on a single line with the rest of that second line's content.
    """
    # Handle soft hyphens too
    text = text.replace("\xad\n", "")          # soft hyphen + newline → gone
    text = RE_HYPHEN_BREAK.sub(r"\1\2", text)  # hard hyphen: remove hyphen+newline
    return text


def is_boilerplate(line: str) -> bool:
    return any(p.search(line) for p in BOILERPLATE_PATTERNS)


def collapse_spaced_word(line: str) -> str:
    """'T E X T B O O K S' → 'TEXTBOOKS'"""
    if RE_SPACED_WORD.match(line.strip()):
        return line.strip().replace(" ", "")
    return line


def clean_lines(lines: list[str]) -> list[str]:
    cleaned = []
    i = 0
    n = len(lines)

    # First pass: detect runs of single-char lines (cover art) and skip them
    # A "run" is 3+ consecutive single-char lines
    single_char_run = []
    run_start = None

    # Build a mask of which lines are part of a single-char run
    in_run = [False] * n
    j = 0
    while j < n:
        if RE_SINGLE_CHAR.match(lines[j]):
            run_start = j
            k = j
            while k < n and RE_SINGLE_CHAR.match(lines[k]):
                k += 1
            if k - j >= 3:  # 3+ consecutive single chars = artifact
                for idx in range(j, k):
                    in_run[idx] = True
            j = k
        else:
            j += 1

    for i, line in enumerate(lines):
        # Skip single-char run lines
        if in_run[i]:
            continue

        stripped = line.strip()

        # Skip blank lines for now (we'll re-add paragraph breaks later)
        if not stripped:
            cleaned.append("")
            continue

        # Skip PDF internal file refs
        if RE_INDD.match(stripped):
            continue

        # Skip timestamps
        if RE_TIMESTAMP.match(stripped):
            continue

        # Skip standalone page numbers
        if RE_PAGE_NUM.match(stripped):
            continue

        # Skip boilerplate
        if is_boilerplate(stripped):
            continue

        # Collapse spaced-out letter words → normal word (keep as header)
        stripped = collapse_spaced_word(stripped)

        # Replace tabs with spaces
        stripped = stripped.replace("\t", " ")

        # Strip inline URLs embedded in content lines
        stripped = RE_INLINE_URL.sub("", stripped).strip()
        # Handle "www. domain.org" (space after dot — PDF artifact)
        stripped = re.sub(r'www\.\s+\S+', "", stripped, flags=re.IGNORECASE).strip()
        # Strip dangling "https://" or "http://" left at end of line when
        # the URL body was on the next line (PDF line-break artifact)
        stripped = re.sub(r"\s*https?://\s*$", "", stripped).strip()
        # Strip "See https://" / "at www." sentence fragments
        stripped = re.sub(r"\.\s+See\s+https?://\s*$", ".", stripped).strip()
        stripped = re.sub(r"\s+(at|from|via|see)\s+https?://\s*$", "", stripped, flags=re.IGNORECASE).strip()

        # Collapse multiple spaces → single space (re-run after URL removal)
        stripped = re.sub(r"  +", " ", stripped)

        # Skip lines that became empty after URL removal
        if not stripped:
            cleaned.append("")
            continue

        cleaned.append(stripped)

    return cleaned


def collapse_blank_lines(lines: list[str]) -> list[str]:
    """Replace runs of 3+ blank lines with 2 blank lines."""
    result = []
    blank_count = 0
    for line in lines:
        if line == "":
            blank_count += 1
        else:
            # Emit at most 2 blank lines
            result.extend([""] * min(blank_count, 2))
            blank_count = 0
            result.append(line)
    return result


def clean_file(src: str, dst: str) -> dict:
    with open(src, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    original_chars = len(text)
    original_lines = text.count("\n")

    # Step 1: fix ligatures (whole-text pass)
    text = fix_ligatures(text)

    # Step 2: fix hyphenated line breaks (whole-text pass)
    text = fix_hyphenated_breaks(text)

    # Step 3: split into lines and clean line-by-line
    lines = text.splitlines()
    lines = clean_lines(lines)

    # Step 4: collapse excessive blank lines
    lines = collapse_blank_lines(lines)

    # Step 5: strip leading/trailing blank lines from the whole file
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()

    cleaned_text = "\n".join(lines) + "\n"
    cleaned_chars = len(cleaned_text)
    cleaned_lines = cleaned_text.count("\n")

    with open(dst, "w", encoding="utf-8") as f:
        f.write(cleaned_text)

    return {
        "original_lines": original_lines,
        "cleaned_lines": cleaned_lines,
        "original_chars": original_chars,
        "cleaned_chars": cleaned_chars,
        "reduction_pct": round(100 * (1 - cleaned_chars / original_chars), 1),
    }


# ── main ───────────────────────────────────────────────────────────────────
print(f"{'File':<30} {'Orig lines':>12} {'Clean lines':>12} {'Orig chars':>12} {'Clean chars':>12} {'Reduced':>8}")
print("-" * 90)

total_orig = 0
total_clean = 0

for fname in sorted(os.listdir(INPUT_DIR)):
    if not fname.endswith(".txt"):
        continue
    src = os.path.join(INPUT_DIR, fname)
    dst = os.path.join(OUTPUT_DIR, fname)
    stats = clean_file(src, dst)
    total_orig  += stats["original_chars"]
    total_clean += stats["cleaned_chars"]
    print(f"{fname:<30} {stats['original_lines']:>12,} {stats['cleaned_lines']:>12,} "
          f"{stats['original_chars']:>12,} {stats['cleaned_chars']:>12,} "
          f"{stats['reduction_pct']:>7.1f}%")

overall_reduction = round(100 * (1 - total_clean / total_orig), 1)
print("-" * 90)
print(f"{'TOTAL':<30} {'':>12} {'':>12} {total_orig:>12,} {total_clean:>12,} {overall_reduction:>7.1f}%")
print(f"\nCleaned files written to: {OUTPUT_DIR}")
