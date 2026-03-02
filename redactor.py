# redactor.py – Local PII redaction layer (Step 1 of 3)
#
# Extracts text from PDF bank statements and Excel sheets, then:
#   1. Uses regex to find structured PII (account numbers, routing numbers, SSNs,
#      phone numbers, email addresses, card numbers, and specific dates).
#   2. Uses the local Qwen3 model (via Ollama) to identify unstructured PII
#      (full names, street addresses, bank / branch names).
#   3. Returns (anonymised_text, placeholder_map) so Step 3 can re-link everything.
#
# Nothing sensitive leaves this machine during this step.

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import httpx

# ── Optional heavy deps ────────────────────────────────────────────────────────
try:
    import pdfplumber  # type: ignore
    _HAS_PDF = True
except ImportError:
    _HAS_PDF = False

try:
    import openpyxl  # type: ignore
    _HAS_XLSX = True
except ImportError:
    _HAS_XLSX = False

# ── Ollama config (inherits the same env-vars as agent.py) ────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_URL: str = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_MODEL: str = os.getenv(
    "OLLAMA_MODEL", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M"
)

# ── Regex patterns for structured / deterministic PII ─────────────────────────
# Each tuple: (pattern, placeholder_type_prefix)
# Ordered carefully: longer / more-specific patterns first to avoid
# a short pattern eating part of a longer match.
_REGEX_PATTERNS: List[Tuple[str, str]] = [
    # Credit / debit card numbers (13-19 digits, optionally space/dash separated)
    (r"\b(?:\d[ \-]?){13,18}\d\b", "CARD"),
    # US SSN / ITIN  e.g. 123-45-6789
    (r"\b\d{3}[- ]\d{2}[- ]\d{4}\b", "TAX_ID"),
    # EIN  e.g. 12-3456789
    (r"\b\d{2}-\d{7}\b", "TAX_ID"),
    # IBAN  e.g. GB29NWBK60161331926819
    (r"\b[A-Z]{2}\d{2}[A-Z0-9]{4,30}\b", "IBAN"),
    # US routing / ABA (exactly 9 digits surrounded by word-boundaries)
    (r"\b\d{9}\b", "ROUTING"),
    # Email addresses
    (r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", "EMAIL"),
    # Phone numbers  (+1 800-555-0100, (800) 555-0100, 800.555.0100, etc.)
    (
        r"\b(?:\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\b",
        "PHONE",
    ),
    # Long-form dates  e.g. "January 15, 2024" / "Jan 15 2024"
    (
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\.?\s+\d{1,2},?\s+\d{4}\b",
        "DATE",
    ),
    # Numeric dates  e.g. 01/15/2024, 2024-01-15, 15-01-2024
    (r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b", "DATE"),
    (r"\b\d{4}[/\-]\d{1,2}[/\-]\d{1,2}\b", "DATE"),
    # Dollar / currency amounts  e.g. $1,234.56 or 1,234.56 USD
    (r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?", "AMOUNT"),
    (r"\b\d{1,3}(?:,\d{3})+(?:\.\d{2})?\s?(?:USD|EUR|GBP|CAD|AUD)\b", "AMOUNT"),
]

# ── System prompt for LLM-based unstructured PII detection ────────────────────
_DETECT_SYSTEM = """\
You are a financial-data privacy expert.

Your ONLY task: identify ALL personally-identifiable information (PII) in the text that
regex rules would miss, such as:
  • Full names of people or businesses
  • Street addresses, city, state, zip/postal code
  • Bank or credit-union names and branch names

Return a JSON array only, no other text, no markdown fences.
Each element must be: {"original": "<exact substring to redact>", "type": "<NAME|ADDRESS|BANK|OTHER>"}
If nothing is found, return: []
"""


# ── Text extraction ────────────────────────────────────────────────────────────

def extract_text_from_pdf(path: str | Path) -> str:
    """Extract all text from a PDF using pdfplumber."""
    if not _HAS_PDF:
        raise ImportError(
            "pdfplumber is required to read PDFs.  Run: pip install pdfplumber"
        )
    parts: List[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
    return "\n".join(parts)


def extract_text_from_excel(path: str | Path) -> str:
    """Extract all cell values from an Excel workbook using openpyxl."""
    if not _HAS_XLSX:
        raise ImportError(
            "openpyxl is required to read Excel files.  Run: pip install openpyxl"
        )
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    rows: List[str] = []
    for sheet in wb.worksheets:
        rows.append(f"=== Sheet: {sheet.title} ===")
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            rows.append("\t".join(cells))
    return "\n".join(rows)


def extract_text(path: str | Path) -> str:
    """Auto-detect file type and extract raw text."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(p)
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return extract_text_from_excel(p)
    if suffix in (".txt", ".csv"):
        return p.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix!r}")


# ── Internal helpers ───────────────────────────────────────────────────────────

def _regex_redact(
    text: str,
    counter: Dict[str, int],
    mapping: Dict[str, str],
) -> str:
    """Apply all regex patterns; update counter and mapping in-place."""

    def _replacer(m: re.Match, ptype: str) -> str:
        original = m.group(0)
        # If we've seen this exact value before, reuse its placeholder.
        for ph, val in mapping.items():
            if val == original:
                return ph
        counter[ptype] = counter.get(ptype, 0) + 1
        ph = f"[{ptype}_{counter[ptype]}]"
        mapping[ph] = original
        return ph

    for pattern, ptype in _REGEX_PATTERNS:
        text = re.sub(
            pattern,
            lambda m, pt=ptype: _replacer(m, pt),
            text,
            flags=re.IGNORECASE,
        )
    return text


async def _llm_detect_pii(text: str) -> List[Dict[str, str]]:
    """Ask the local Qwen3 model to detect unstructured PII in *text*."""
    messages = [
        {"role": "system", "content": _DETECT_SYSTEM},
        # Cap to avoid context overflow on small models.
        {"role": "user", "content": text[:6000]},
    ]
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(OLLAMA_CHAT_URL, json=payload)
        r.raise_for_status()

    raw = (r.json().get("message") or {}).get("content", "").strip()
    # Strip <think>…</think> blocks emitted by Qwen3's chain-of-thought.
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Pull out the JSON array.
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


def _llm_redact(
    text: str,
    pii_list: List[Dict[str, str]],
    counter: Dict[str, int],
    mapping: Dict[str, str],
) -> str:
    """Apply LLM-detected PII items into *text* and update mapping."""
    # Longest match first to avoid partial replacement.
    for item in sorted(pii_list, key=lambda x: len(x.get("original", "")), reverse=True):
        original = item.get("original", "").strip()
        ptype = item.get("type", "ENTITY").upper()
        if not original or len(original) < 2:
            continue
        # Reuse existing placeholder for identical values.
        existing = next((ph for ph, v in mapping.items() if v == original), None)
        if existing:
            text = text.replace(original, existing)
            continue
        counter[ptype] = counter.get(ptype, 0) + 1
        ph = f"[{ptype}_{counter[ptype]}]"
        mapping[ph] = original
        text = text.replace(original, ph)
    return text


# ── Public API ────────────────────────────────────────────────────────────────

async def redact(
    raw_text: str,
    use_llm: bool = True,
) -> Tuple[str, Dict[str, str]]:
    """
    Full two-stage redaction pipeline.

    Stage 1 – Regex: catches structured PII deterministically.
    Stage 2 – Qwen3 (local): catches names, addresses, bank names.

    Parameters
    ----------
    raw_text : str
        The raw text extracted from the user's financial document(s).
    use_llm : bool
        If True (default), Stage 2 LLM redaction is also applied.

    Returns
    -------
    anonymised_text : str
        The text with all detected PII replaced by ``[TYPE_N]`` placeholders.
    placeholder_map : Dict[str, str]
        ``{"[TYPE_N]": "original_value", ...}`` for later re-linking.
    """
    counter: Dict[str, int] = {}
    mapping: Dict[str, str] = {}

    # Stage 1 – deterministic regex
    text = _regex_redact(raw_text, counter, mapping)

    # Stage 2 – LLM-assisted unstructured PII
    if use_llm:
        pii_list = await _llm_detect_pii(text)
        text = _llm_redact(text, pii_list, counter, mapping)

    return text, mapping
