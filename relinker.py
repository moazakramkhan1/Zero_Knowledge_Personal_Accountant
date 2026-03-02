# relinker.py – Local re-linking & report-polishing layer (Step 3 of 3)
#
# Takes the cloud advisor's response (which still contains placeholders
# like [NAME_1], [ACCOUNT_1]) and applies the placeholder→real-value map
# that was built during redaction.  Optionally, a Qwen3 pass then polishes
# the prose so the final report reads naturally.
#
# The polishing step is entirely local – no personal data leaves the machine.

from __future__ import annotations

import os
import re
from typing import Dict

import httpx

# ── Ollama config ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_URL: str = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_MODEL: str = os.getenv(
    "OLLAMA_MODEL", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M"
)

# ── System prompt ─────────────────────────────────────────────────────────────
_POLISH_SYSTEM = """\
You are a professional financial report editor.

The report you receive has already had all placeholder tokens (like [NAME_1],
[ACCOUNT_1], [DATE_2], etc.) substituted back with the real values.

Your job is ONLY to:
1. Fix any grammatically awkward phrasing that resulted from the substitution.
2. Ensure the report flows naturally as a personalised document.

You must NOT:
• Change any numbers, monetary amounts, percentages, or dates.
• Add, remove, or alter any factual statements or recommendations.
• Remove or rename any section headers.
• Output anything other than the polished report.
"""


# ── Public API ────────────────────────────────────────────────────────────────

def simple_relink(advice: str, placeholder_map: Dict[str, str]) -> str:
    """
    Fast string-substitution pass.

    Replaces every placeholder in *advice* with its original value from
    *placeholder_map*.  Processes longest placeholders first to prevent a
    shorter key from partially matching a longer one (e.g. ``[NAME_1]``
    matching inside ``[NAME_10]``).

    Parameters
    ----------
    advice : str
        Text from the cloud advisor, still containing ``[TYPE_N]`` tokens.
    placeholder_map : Dict[str, str]
        ``{"[TYPE_N]": "real_value", ...}`` as produced by ``redactor.redact()``.

    Returns
    -------
    str
        Advice text with all placeholders substituted.
    """
    for ph in sorted(placeholder_map, key=len, reverse=True):
        advice = advice.replace(ph, placeholder_map[ph])
    return advice


async def relink_and_polish(
    advice: str,
    placeholder_map: Dict[str, str],
) -> str:
    """
    Full re-linking pipeline.

    1. Substitute all placeholders with real values (``simple_relink``).
    2. Ask the local Qwen3 model to polish the prose.

    Falls back to the plain ``simple_relink`` result if the LLM call fails.

    Parameters
    ----------
    advice : str
        Raw advice from ``cloud_advisor.get_financial_advice()``.
    placeholder_map : Dict[str, str]
        ``{"[TYPE_N]": "real_value", ...}`` as produced by ``redactor.redact()``.

    Returns
    -------
    str
        A personalised, naturally-phrased financial report.
    """
    # Step A – substitute placeholders
    relinked = simple_relink(advice, placeholder_map)

    # Step B – polishing pass with local Qwen3
    messages = [
        {"role": "system", "content": _POLISH_SYSTEM},
        {"role": "user", "content": relinked},
    ]
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.3},
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            r = await client.post(OLLAMA_CHAT_URL, json=payload)
            r.raise_for_status()

        content: str = (r.json().get("message") or {}).get("content", "").strip()
        # Strip <think>…</think> chain-of-thought blocks emitted by Qwen3.
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content if content else relinked

    except Exception:
        # If Ollama is unreachable or times out, return the simply-relinked text.
        return relinked
