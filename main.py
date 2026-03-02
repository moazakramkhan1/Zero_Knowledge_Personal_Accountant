#!/usr/bin/env python
"""main.py – Command-line interface for the Zero-Knowledge Personal Accountant.

Usage examples
--------------
# Analyse one or more local financial documents:
  python main.py analyze path/to/statement.pdf path/to/transactions.xlsx

# Analyse and save the final report to a file:
  python main.py analyze statement.pdf --output report.md

# Redact only (no Groq call) – inspect what gets masked:
  python main.py redact statement.pdf

# Start the FastAPI server:
  python main.py serve
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ── Subcommand: analyze ───────────────────────────────────────────────────────

async def _cmd_analyze(args: argparse.Namespace) -> None:
    from accountant import process_files

    print(f"\n[1/3] Extracting text and redacting PII locally …")
    print(f"      Files: {', '.join(args.files)}")
    print(f"      LLM redaction: {'on' if args.llm_redact else 'off (regex only)'}")

    try:
        result = await process_files(
            args.files,
            use_llm_redaction=args.llm_redact,
            polish_report=args.polish,
        )
    except ValueError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    n = len(result.placeholder_map)
    print(f"\n[2/3] Cloud analysis complete.")
    print(f"      {n} item(s) were redacted before the cloud call.\n")
    print(f"[3/3] Report assembled locally.\n")
    print("=" * 72)
    print(result.final_report)
    print("=" * 72)

    if args.output:
        Path(args.output).write_text(result.final_report, encoding="utf-8")
        print(f"\nReport saved to: {args.output}")

    if args.show_map:
        print("\n── Placeholder map (for audit) ──")
        print(json.dumps(result.placeholder_map, indent=2))


# ── Subcommand: redact ────────────────────────────────────────────────────────

async def _cmd_redact(args: argparse.Namespace) -> None:
    from redactor import extract_text, redact

    print(f"\n[1/1] Redacting PII from {', '.join(args.files)} …")

    parts = []
    for fp in args.files:
        try:
            parts.append(extract_text(fp))
        except Exception as exc:
            parts.append(f"[Could not read {fp}: {exc}]")

    raw = "\n\n---\n\n".join(parts)
    anonymised, mapping = await redact(raw, use_llm=args.llm_redact)

    print(f"\n{len(mapping)} item(s) redacted.\n")
    print("── Anonymised text ──")
    print(anonymised)
    print("\n── Placeholder map ──")
    print(json.dumps(mapping, indent=2))

    if args.output:
        Path(args.output).write_text(anonymised, encoding="utf-8")
        print(f"\nAnonymised text saved to: {args.output}")


# ── Subcommand: serve ─────────────────────────────────────────────────────────

def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


# ── Argument parser ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="accountant",
        description="Zero-Knowledge Personal Accountant – hybrid local/cloud pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── analyze ──
    p_analyze = sub.add_parser(
        "analyze",
        help="Full pipeline: redact → cloud analysis → personalised report",
    )
    p_analyze.add_argument(
        "files",
        nargs="+",
        metavar="FILE",
        help="PDF, Excel (.xlsx), CSV, or TXT financial documents",
    )
    p_analyze.add_argument(
        "--no-llm-redact",
        dest="llm_redact",
        action="store_false",
        default=True,
        help="Skip LLM-based PII detection (regex only – faster but less thorough)",
    )
    p_analyze.add_argument(
        "--no-polish",
        dest="polish",
        action="store_false",
        default=True,
        help="Skip the local Qwen3 polishing step",
    )
    p_analyze.add_argument(
        "--output", "-o",
        metavar="FILE",
        default=None,
        help="Save final report to this file",
    )
    p_analyze.add_argument(
        "--show-map",
        action="store_true",
        default=False,
        help="Print the placeholder→real-value map after the report",
    )

    # ── redact ──
    p_redact = sub.add_parser(
        "redact",
        help="Redaction only – inspect what gets masked before any cloud call",
    )
    p_redact.add_argument(
        "files",
        nargs="+",
        metavar="FILE",
        help="PDF, Excel (.xlsx), CSV, or TXT financial documents",
    )
    p_redact.add_argument(
        "--no-llm-redact",
        dest="llm_redact",
        action="store_false",
        default=True,
    )
    p_redact.add_argument(
        "--output", "-o",
        metavar="FILE",
        default=None,
        help="Save anonymised text to this file",
    )

    # ── serve ──
    p_serve = sub.add_parser("serve", help="Start the FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true", default=False)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "analyze":
        asyncio.run(_cmd_analyze(args))
    elif args.command == "redact":
        asyncio.run(_cmd_redact(args))
    elif args.command == "serve":
        _cmd_serve(args)


if __name__ == "__main__":
    main()
