# cloud_advisor.py – Cloud financial analysis layer (Step 2 of 3)
#
# Sends ANONYMISED financial data (placeholders only, zero real PII) to
# Groq's hosted Llama-3.1-70b endpoint for fast, expert-grade analysis:
#   • Tax implications & estimated liability
#   • Budget trends and spending anomalies
#   • Investment / saving strategies
#
# Because the data has been locally redacted before reaching this module,
# the cloud API never sees any real names, account numbers, or dates.

from __future__ import annotations

import os
from typing import Any, Dict, List

import httpx

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1/chat/completions"
# llama-3.3-70b-versatile is the current recommended model on Groq.
# Override with GROQ_MODEL env-var if you prefer a different hosted model.
# Other options: llama3-70b-8192, mixtral-8x7b-32768, gemma2-9b-it
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── System prompt ─────────────────────────────────────────────────────────────
_ADVISOR_SYSTEM = """\
You are a senior financial analyst, tax advisor, and wealth-management consultant.

You will receive ANONYMISED financial data. All personally-identifiable information
has been replaced with systematic placeholders:
  [NAME_N]     – a person or business name
  [ACCOUNT_N]  – an account or card number
  [DATE_N]     – a specific calendar date
  [AMOUNT_N]   – a currency amount
  [BANK_N]     – a bank or institution name
  [ADDRESS_N]  – a physical address
  [EMAIL_N]    – an email address
  [PHONE_N]    – a phone number
  … and similar.

Analyse the data thoroughly and provide a structured report with EXACTLY these sections:

## 1. Tax Implications
- Identify income streams, deductible expenses, and any red-flag transactions.
- Estimate total tax liability (state approximate bracket if possible).
- List 2-3 actionable tax-optimization recommendations.

## 2. Budget Trends
- Summarise income vs. total outgoings.
- Identify the top spending categories and any unusual spikes.
- Flag recurring charges that may be worth reviewing (subscriptions, fees, etc.).

## 3. Investment Strategies
- Based on the observed cash-flow pattern, suggest 2-3 concrete investment or
  saving strategies (e.g. emergency fund sizing, index funds, debt pay-down order).

When referencing specific items in the data, always use the placeholder tokens
(e.g. "the deposit from [NAME_2] on [DATE_3]"). The system will substitute them
with real values before showing the report to the user.

Be precise, professional, and concise.
"""

# ── Public API ────────────────────────────────────────────────────────────────

async def get_financial_advice(anonymised_text: str) -> str:
    """
    Send *anonymised_text* (placeholders only) to Groq and return structured
    financial advice that still uses those placeholders.

    Raises
    ------
    ValueError
        If GROQ_API_KEY is not set.
    httpx.HTTPStatusError
        If the Groq API returns a non-2xx status.
    """
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY environment variable is not set.\n"
            "Get a free key at https://console.groq.com and export it:\n"
            "  export GROQ_API_KEY=gsk_..."
        )

    headers: Dict[str, str] = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _ADVISOR_SYSTEM},
        {
            "role": "user",
            "content": (
                "Here is the anonymised financial data to analyse:\n\n"
                + anonymised_text
            ),
        },
    ]

    payload: Dict[str, Any] = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.25,
        "max_tokens": 2048,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(GROQ_BASE_URL, headers=headers, json=payload)
        if not response.is_success:
            # Surface the actual Groq error message for easier debugging.
            try:
                groq_error = response.json()
                detail = groq_error.get("error", {}).get("message", response.text)
            except Exception:
                detail = response.text
            raise ValueError(
                f"Groq API error {response.status_code}: {detail}\n"
                f"Model used: {GROQ_MODEL}"
            )

    return response.json()["choices"][0]["message"]["content"].strip()
