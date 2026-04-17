"""
format_paragraphs.py
--------------------
Second-pass cleaner for GPT-2 corpus.

Removes:
  - ALL-CAPS header lines
  - Numbered section headers (e.g. "1.2 Good and Poor Design")
  - Spaced-letter headers (e.g. "G O O D A N D P O O R D E S I G N")
  - TLFeBOOK watermarks
  - Figure / Table labels (e.g. "FIGURE 1.2")
  - Single-letter figure labels (e.g. "A.", "B.")
  - Roman-numeral-only lines
  - "pag." reference lines
  - Chapter opener patterns ("one: ...", "CHAPTER ONE")
  - Common single-word section titles when isolated by blank lines
    (Objectives, Summary, Introduction, Contents, etc.)

Converts to flowing paragraphs:
  - Bullet lists (•  ●  ▪  ◦  ■  –  *)  → joined prose
  - Numbered lists (1. 2. 3. ...)         → joined prose
"""

import re
import os

INPUT_DIR  = "/sessions/gifted-dazzling-curie/mnt/txt files/cleaned"
OUTPUT_DIR = "/sessions/gifted-dazzling-curie/mnt/txt files/cleaned"   # overwrite in-place

# ── bullet characters ───────────────────────────────────────────────────────
BULLET_RE = re.compile(r"^[•●▪◦■\-\–\—\*]\s+")
# Standalone bullet-only line  (just the symbol, no text)
BULLET_ALONE_RE = re.compile(r"^[•●▪◦■]\s*$")

# ── numbered list item  "1. "  "12. " ──────────────────────────────────────
NUMLIST_RE = re.compile(r"^\d{1,2}\.\s+\S")

# ── section number prefix  "1.2 Title"  "1.2.1 Title"  "1.1" alone ─────────
SECTION_NUM_RE = re.compile(r"^\d+[\.\d]*\.?\s+[A-Z]|^\d+[\.\d]+\.?\s*$")

# ── chapter opener  "one: The Psychology …"  "CHAPTER ONE" ─────────────────
CHAPTER_RE = re.compile(
    r"^(one|two|three|four|five|six|seven|eight|nine|ten)\s*:",
    re.IGNORECASE
)
CHAPTER_WORD_RE = re.compile(r"^CHAPTER\s+(ONE|TWO|THREE|\d+)", re.IGNORECASE)

# ── spaced-letter line: e.g. "G O O D A N D P O O R" ───────────────────────
# At least 4 tokens, >55 % are single uppercase letters
def is_alternating_case_header(s: str) -> bool:
    """
    Detect running page headers styled with alternating case,
    e.g. 'HoW to USe tHiS BooK' — short lines where multiple words
    have uppercase letters in non-initial positions.
    """
    if len(s) > 70:
        return False
    if s.endswith(".") or s.endswith(","):
        return False
    words = [w for w in s.split() if len(w) >= 3]
    if len(words) < 2:
        return False
    odd_case = sum(
        1 for w in words
        if any(c.isupper() for c in w[1:])   # uppercase after first char
        and any(c.islower() for c in w)        # also has lowercase
    )
    return odd_case >= 2


def is_spaced_letter_line(s: str) -> bool:
    tokens = s.split()
    if len(tokens) < 4:
        return False
    single_upper = sum(1 for t in tokens if len(t) == 1 and t.isupper())
    return single_upper / len(tokens) >= 0.55

# ── pure ALL-CAPS line  (uppercase, digits, spaces, punctuation only) ────────
ALL_CAPS_RE = re.compile(r"^[A-Z0-9\s\.\,\:\;\-\!\?\&\'\"/\(\)]{3,}$")
def is_all_caps(s: str) -> bool:
    if not s:
        return False
    if not ALL_CAPS_RE.match(s):
        return False
    # Must contain at least one uppercase letter
    return any(c.isupper() for c in s) and not any(c.islower() for c in s)

# ── standalone section-title words ─────────────────────────────────────────
SECTION_TITLES = {
    "Objectives", "Summary", "Introduction", "Conclusion", "Conclusions",
    "References", "Contents", "Index", "Preface", "Foreword", "Appendix",
    "Acknowledgments", "Acknowledgements", "Abstract", "Overview",
    "Background", "Discussion", "Methods", "Method", "Results", "Exercises",
    "Activities", "Keywords", "Further Reading", "Key Points", "Case Study",
    "Checklist", "Review Questions", "Interview Questions",
}

# ── figure / table caption labels ──────────────────────────────────────────
FIG_RE = re.compile(r"^(FIGURE|Figure|TABLE|Table|Box|BOX|Exhibit|Chart)\s+[\d\.]+", re.IGNORECASE)

# ── inline cross-references to strip from within text ───────────────────────
# e.g. "(see Figure 2)", "(Figure 3-15)", "(see Chapter 2)", "(for instance; see Figure 3-15)"
CROSS_REF_RE = re.compile(
    r'\(\s*(?:for instance[,;]\s*)?(?:see\s+)?'
    r'(?:Figure|Fig\.|Table|Tbl\.|Chart|Chapter|Ch\.|Appendix|App\.|Exhibit|Box|Section|Sec\.)\s*'
    r'[\d][^\)]{0,30}\)',
    re.IGNORECASE
)

# ── inline page/paragraph citations ─────────────────────────────────────────
# e.g. "(p. 45)", "(p., 45)", "(pp. 45-46)", "(p 45)"
PAGE_CITE_RE = re.compile(
    r'\(\s*pp?\.,?\s*\d+(?:\s*[-–]\s*\d+)?\s*\)',
    re.IGNORECASE
)

# ── "accessed" date strings from citations ──────────────────────────────────
# e.g. "(accessed August 20)", "(accessed August 20, 2019)"
ACCESSED_RE = re.compile(
    r'\(\s*accessed\s+\w+\.?\s*\d+(?:[,\s]+\d{4})?\s*\)',
    re.IGNORECASE
)

# ── residual -- em-dash artifacts ───────────────────────────────────────────
# clean_corpus.py converts \u2014 to ", " but some books may have --
# in plain ASCII already; normalise them to ", "
DOUBLE_DASH_RE = re.compile(r'\s*--\s*')

# ── single letter label  "A."  "B." ────────────────────────────────────────
SINGLE_LETTER_RE = re.compile(r"^[A-Z]\.\s*$")

# ── roman numerals only ─────────────────────────────────────────────────────
ROMAN_RE = re.compile(r"^[ivxlcdmIVXLCDM]{1,6}\s*$")


def is_blank_page_line(s: str) -> bool:
    return bool(re.search(r"(intentionally|deliberately)\s+left\s+blank", s, re.IGNORECASE))


def is_header(line: str, prev_blank: bool, next_blank: bool) -> bool:
    s = line.strip()
    if not s:
        return False

    # TLFeBOOK watermark
    if "TLFeBOOK" in s:
        return True

    # "This page intentionally left blank"
    if is_blank_page_line(s):
        return True

    # "pag." — Italian page reference
    if re.match(r"^pag\.\s*$", s, re.IGNORECASE):
        return True

    # Pure ALL-CAPS
    if is_all_caps(s):
        return True

    # Spaced-letter header
    if is_spaced_letter_line(s):
        return True

    # Alternating-case running page header (e.g. "HoW to USe tHiS BooK")
    if is_alternating_case_header(s):
        return True

    # Numbered section header
    if SECTION_NUM_RE.match(s):
        return True

    # Chapter opener
    if CHAPTER_RE.match(s) or CHAPTER_WORD_RE.match(s):
        return True

    # Figure/table label
    if FIG_RE.match(s):
        return True

    # Single-letter label
    if SINGLE_LETTER_RE.match(s):
        return True

    # Roman numeral
    if ROMAN_RE.match(s) and not s.strip().lower() in {"a", "i"}:
        return True

    # Standalone known section-title word(s)
    if s in SECTION_TITLES and (prev_blank or next_blank):
        return True

    return False


def ends_sentence(text: str) -> bool:
    t = text.rstrip()
    return t.endswith(".") or t.endswith("?") or t.endswith("!")


def join_items(items: list[str]) -> str:
    """Join a list of text items into a single paragraph."""
    result_parts = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        if result_parts and not ends_sentence(result_parts[-1]):
            result_parts[-1] += "."
        result_parts.append(item)
    return " ".join(result_parts)


def is_continuation(line: str) -> bool:
    """
    A line is a 'continuation' of a list item if it doesn't start a new
    bullet/number, doesn't look like a header, and starts lowercase or
    continues mid-sentence.
    """
    s = line.strip()
    if not s:
        return False
    if BULLET_RE.match(s):
        return False
    if NUMLIST_RE.match(s):
        return False
    # Starts with lowercase → continuation
    if s[0].islower():
        return True
    # Starts with lowercase-suggestive tokens (articles, conjunctions run-on)
    return False


def process_lists_and_headers(lines: list[str]) -> list[str]:
    # Pre-compute blank-line context for header detection
    n = len(lines)
    blanks = [l.strip() == "" for l in lines]

    # Mark headers
    header_mask = [False] * n
    for i, line in enumerate(lines):
        prev_blank = blanks[i - 1] if i > 0 else True
        next_blank = blanks[i + 1] if i < n - 1 else True
        if is_header(line, prev_blank, next_blank):
            header_mask[i] = True

    result = []
    i = 0
    while i < n:
        # Skip header lines
        if header_mask[i]:
            i += 1
            continue

        s = lines[i].strip()

        # ── standalone bullet (•  on its own line, text follows) ────────
        if BULLET_ALONE_RE.match(s):
            # Treat next non-blank line as the bullet text, then look for
            # more standalone bullets in the same block.
            items = []
            i += 1
            current = ""
            while i < n:
                ns = lines[i].strip()
                if not ns:
                    break
                if header_mask[i]:
                    break
                if BULLET_ALONE_RE.match(ns):
                    # Flush current item, start new one
                    if current:
                        items.append(current)
                    current = ""
                    i += 1
                elif BULLET_RE.match(ns):
                    if current:
                        items.append(current)
                    current = BULLET_RE.sub("", ns).strip()
                    i += 1
                else:
                    # Text line — continuation or first line of this item
                    current = (current + " " + ns).strip() if current else ns
                    i += 1
            if current:
                items.append(current)
            para = join_items(items)
            if para:
                result.append(para)
            continue

        # ── bullet list ──────────────────────────────────────────────────
        if BULLET_RE.match(s):
            items = []
            current = BULLET_RE.sub("", s).strip()
            i += 1
            # Collect this item's continuation lines and subsequent bullets
            while i < n:
                ns = lines[i].strip()
                if not ns:
                    break
                if header_mask[i]:
                    break
                if BULLET_ALONE_RE.match(ns):
                    # Standalone bullet starts next item (text on line after)
                    items.append(current)
                    current = ""
                    i += 1
                    # consume the text line
                    if i < n and lines[i].strip() and not header_mask[i]:
                        current = lines[i].strip()
                        i += 1
                elif BULLET_RE.match(ns):
                    # New bullet item
                    items.append(current)
                    current = BULLET_RE.sub("", ns).strip()
                    i += 1
                elif is_continuation(lines[i]):
                    current += " " + ns
                    i += 1
                else:
                    break
            items.append(current)
            para = join_items(items)
            if para:
                result.append(para)
            continue

        # ── numbered list ────────────────────────────────────────────────
        if NUMLIST_RE.match(s):
            items = []
            current = re.sub(r"^\d+\.\s+", "", s).strip()
            i += 1
            while i < n:
                ns = lines[i].strip()
                if not ns:
                    break
                if header_mask[i]:
                    break
                if NUMLIST_RE.match(ns):
                    items.append(current)
                    current = re.sub(r"^\d+\.\s+", "", ns).strip()
                    i += 1
                elif is_continuation(lines[i]):
                    current += " " + ns
                    i += 1
                else:
                    break
            items.append(current)
            para = join_items(items)
            if para:
                result.append(para)
            continue

        # ── normal line ──────────────────────────────────────────────────
        result.append(lines[i])
        i += 1

    return result


def collapse_blank_lines(lines: list[str], max_blank: int = 2) -> list[str]:
    result = []
    blank_count = 0
    for line in lines:
        if line.strip() == "":
            blank_count += 1
        else:
            result.extend([""] * min(blank_count, max_blank))
            blank_count = 0
            result.append(line)
    return result


def strip_inline_references(line: str) -> str:
    """
    Remove inline cross-references, page citations, and accessed-date strings
    that are artifacts of academic/design books and pollute the LM corpus.
    Also normalise residual '--' em-dash sequences to ', '.
    """
    line = CROSS_REF_RE.sub("", line)
    line = PAGE_CITE_RE.sub("", line)
    line = ACCESSED_RE.sub("", line)
    line = DOUBLE_DASH_RE.sub(", ", line)
    # Tidy up any double spaces or lone commas left behind
    line = re.sub(r",\s*,", ",", line)          # ",  ," → ","
    line = re.sub(r"\(\s*\)", "", line)          # empty parens "()" left over
    line = re.sub(r"\s{2,}", " ", line)          # multiple spaces → single
    line = re.sub(r"\s+([,\.\;\:])", r"\1", line)  # space before punctuation
    return line.strip()


def strip_inline_bullets(line: str) -> str:
    """
    Remove '•' that appears inline as a footnote/endnote marker
    (directly attached to a word, e.g. 'Things•' or '•and'),
    but leave '•' that is surrounded by spaces (math dot-product notation).
    """
    # Inline: letter immediately before or after bullet with no space → strip
    line = re.sub(r"(\w)•", r"\1", line)
    line = re.sub(r"•(\w)", r"\1", line)
    # Any remaining standalone '•' on a content line → strip
    line = re.sub(r"\s*•\s*", " ", line)
    return line


def process_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    # Strip trailing newlines per line but preserve blank lines
    lines = [l.rstrip("\n") for l in lines]

    original_lines = len(lines)

    lines = process_lists_and_headers(lines)

    # Strip any remaining inline bullet/dot markers from non-math lines
    # (skip lines that look like math equations)
    # Also strip inline cross-references, page citations, and em-dash artifacts.
    cleaned = []
    for line in lines:
        if "•" in line:
            # If line has math-like context (=, R =, N•L etc.) leave it
            if not re.search(r"[A-Z]\s*•\s*[A-Z]|=\s*\d", line):
                line = strip_inline_bullets(line)
        # Strip cross-refs, page cites, accessed dates, -- artifacts
        if line.strip():
            line = strip_inline_references(line)
        cleaned.append(line)
    lines = cleaned

    lines = collapse_blank_lines(lines)

    # Strip leading/trailing blank lines
    while lines and lines[0].strip() == "":
        lines.pop(0)
    while lines and lines[-1].strip() == "":
        lines.pop()

    cleaned_lines = len(lines)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {"original": original_lines, "cleaned": cleaned_lines}


# ── main ────────────────────────────────────────────────────────────────────
print(f"{'File':<35} {'Before':>8} {'After':>8} {'Removed':>8}")
print("-" * 65)

for fname in sorted(os.listdir(INPUT_DIR)):
    if not fname.endswith(".txt"):
        continue
    fpath = os.path.join(INPUT_DIR, fname)
    stats = process_file(fpath)
    removed = stats["original"] - stats["cleaned"]
    pct = round(100 * removed / max(stats["original"], 1), 1)
    print(f"{fname:<35} {stats['original']:>8,} {stats['cleaned']:>8,} {pct:>7.1f}%")

print("\nDone — files updated in place.")
