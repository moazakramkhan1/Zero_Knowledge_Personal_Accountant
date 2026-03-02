# app.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

# Load .env before any other local imports so env-vars are available.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent import run_agent
from accountant import process_files, process_text

app = FastAPI(
    title="Zero-Knowledge Personal Accountant",
    description=(
        "Hybrid local/cloud financial analysis pipeline.\n\n"
        "**Step 1** – Local Qwen3 (Ollama): redacts PII from your documents.\n"
        "**Step 2** – Groq / Llama-3.1: analyses anonymised data in milliseconds.\n"
        "**Step 3** – Local Qwen3 (Ollama): re-links placeholders into a personal report.\n\n"
        "Your real financial data never reaches the cloud."
    ),
    version="2.0.0",
)


# ─── Original chat endpoint (kept for backward-compatibility) ─────────────────

class ChatIn(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = None


class ChatOut(BaseModel):
    reply: str
    history: List[Dict[str, Any]]


@app.post("/chat", response_model=ChatOut, tags=["General Chat"])
async def chat(payload: ChatIn) -> ChatOut:
    """Send a free-form message to the local Qwen3 agent."""
    reply, new_history = await run_agent(payload.message, payload.history)
    return ChatOut(reply=reply, history=new_history)


# ─── Accountant: analyse local files ─────────────────────────────────────────

class AnalyzeFilesIn(BaseModel):
    file_paths: List[str]
    use_llm_redaction: bool = True
    polish_report: bool = True


class AnalyzeOut(BaseModel):
    final_report: str
    anonymised_text: str
    placeholder_map: Dict[str, str]
    placeholder_count: int


@app.post("/accountant/analyze-files", response_model=AnalyzeOut, tags=["Accountant"])
async def analyze_files(payload: AnalyzeFilesIn) -> AnalyzeOut:
    """
    Run the full zero-knowledge pipeline on local PDF / Excel / CSV / TXT files.

    - `file_paths`: absolute paths to your financial documents.
    - `use_llm_redaction`: also use local Qwen3 for name / address detection (slower but more thorough).
    - `polish_report`: use local Qwen3 to make the final report read naturally.
    """
    try:
        result = await process_files(
            payload.file_paths,
            use_llm_redaction=payload.use_llm_redaction,
            polish_report=payload.polish_report,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return AnalyzeOut(
        final_report=result.final_report,
        anonymised_text=result.anonymised_text,
        placeholder_map=result.placeholder_map,
        placeholder_count=len(result.placeholder_map),
    )


# ─── Accountant: analyse raw pasted text ─────────────────────────────────────

class AnalyzeTextIn(BaseModel):
    raw_text: str
    use_llm_redaction: bool = True
    polish_report: bool = True


@app.post("/accountant/analyze-text", response_model=AnalyzeOut, tags=["Accountant"])
async def analyze_text(payload: AnalyzeTextIn) -> AnalyzeOut:
    """
    Run the full pipeline on text you paste directly (e.g. copied from a bank statement).
    """
    try:
        result = await process_text(
            payload.raw_text,
            use_llm_redaction=payload.use_llm_redaction,
            polish_report=payload.polish_report,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return AnalyzeOut(
        final_report=result.final_report,
        anonymised_text=result.anonymised_text,
        placeholder_map=result.placeholder_map,
        placeholder_count=len(result.placeholder_map),
    )


# ─── Accountant: redact-only (for inspection / debugging) ────────────────────

class RedactIn(BaseModel):
    raw_text: str
    use_llm_redaction: bool = True


class RedactOut(BaseModel):
    anonymised_text: str
    placeholder_map: Dict[str, str]
    placeholder_count: int


@app.post("/accountant/redact", response_model=RedactOut, tags=["Accountant"])
async def redact_only(payload: RedactIn) -> RedactOut:
    """
    Perform ONLY the local PII-redaction step (no cloud call).
    Useful for inspecting what gets masked before sending anything to Groq.
    """
    from redactor import redact as do_redact

    try:
        anonymised, mapping = await do_redact(
            payload.raw_text, use_llm=payload.use_llm_redaction
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return RedactOut(
        anonymised_text=anonymised,
        placeholder_map=mapping,
        placeholder_count=len(mapping),
    )
