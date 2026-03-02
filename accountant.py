from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from cloud_advisor import get_financial_advice
from redactor import extract_text, redact
from relinker import relink_and_polish, simple_relink


class AccountantResult:
    """
    Holds every artefact produced by the pipeline.

    Attributes
    ----------
    raw_text : str
        The original, unaltered text extracted from the user's documents.
        Stays local – never sent anywhere.
    anonymised_text : str
        PII-redacted version of raw_text sent to the cloud.
    cloud_advice : str
        Raw response from Groq / Llama (still contains placeholders).
    final_report : str
        Personalised, polished report with real values restored.
    placeholder_map : Dict[str, str]
        ``{"[TYPE_N]": "real_value", ...}`` for audit / debugging.
    """

    def __init__(
        self,
        raw_text: str,
        anonymised_text: str,
        cloud_advice: str,
        final_report: str,
        placeholder_map: Dict[str, str],
    ) -> None:
        self.raw_text = raw_text
        self.anonymised_text = anonymised_text
        self.cloud_advice = cloud_advice
        self.final_report = final_report
        self.placeholder_map = placeholder_map

    def __repr__(self) -> str:  # pragma: no cover
        n = len(self.placeholder_map)
        return (
            f"<AccountantResult "
            f"placeholders={n} "
            f"report_chars={len(self.final_report)}>"
        )


# ── Public API ────────────────────────────────────────────────────────────────

async def process_files(
    file_paths: List[str],
    use_llm_redaction: bool = True,
    polish_report: bool = True,
) -> AccountantResult:
    """
    Run the full zero-knowledge pipeline on one or more financial documents.

    Parameters
    ----------
    file_paths : List[str]
        Paths to PDF (.pdf), Excel (.xlsx / .xls / .xlsm), CSV (.csv), or
        plain-text (.txt) files containing bank statements / financial records.
    use_llm_redaction : bool
        If True (default), the local Qwen3 model is used for a second-pass to
        catch unstructured PII (names, addresses, bank names) that regex misses.
        Set False for a faster, regex-only redaction.
    polish_report : bool
        If True (default), the local Qwen3 model polishes the final report so
        re-linked values read naturally.  Set False to skip this Ollama call.

    Returns
    -------
    AccountantResult
        Contains raw_text, anonymised_text, cloud_advice, final_report,
        and placeholder_map.

    Raises
    ------
    ValueError
        If GROQ_API_KEY is not set.
    ImportError
        If pdfplumber / openpyxl is missing for the requested file type.
    """
    raw_parts: List[str] = []
    for fp in file_paths:
        try:
            raw_parts.append(extract_text(fp))
        except Exception as exc:
            # Don't abort the whole run for a single bad file.
            raw_parts.append(f"[Could not read {Path(fp).name}: {exc}]")

    raw_text = "\n\n---\n\n".join(raw_parts)

    # ── Step 2: Local redaction (Qwen3 + regex) ────────────────────────────
    anonymised_text, placeholder_map = await redact(raw_text, use_llm=use_llm_redaction)

    # ── Step 3: Cloud analysis (Groq / Llama-3.1) ─────────────────────────
    cloud_advice = await get_financial_advice(anonymised_text)

    # ── Step 4: Local re-linking (Qwen3 Polish) ────────────────────────────
    if polish_report:
        final_report = await relink_and_polish(cloud_advice, placeholder_map)
    else:
        final_report = simple_relink(cloud_advice, placeholder_map)

    return AccountantResult(
        raw_text=raw_text,
        anonymised_text=anonymised_text,
        cloud_advice=cloud_advice,
        final_report=final_report,
        placeholder_map=placeholder_map,
    )


async def process_text(
    raw_text: str,
    use_llm_redaction: bool = True,
    polish_report: bool = True,
) -> AccountantResult:
    """
    Same as ``process_files`` but accepts pre-extracted raw text directly.

    Useful for testing or when the caller has already read the document.
    """
    anonymised_text, placeholder_map = await redact(raw_text, use_llm=use_llm_redaction)
    cloud_advice = await get_financial_advice(anonymised_text)

    if polish_report:
        final_report = await relink_and_polish(cloud_advice, placeholder_map)
    else:
        final_report = simple_relink(cloud_advice, placeholder_map)

    return AccountantResult(
        raw_text=raw_text,
        anonymised_text=anonymised_text,
        cloud_advice=cloud_advice,
        final_report=final_report,
        placeholder_map=placeholder_map,
    )
