# agent.py
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"


OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M")


def tool_get_time(_: Dict[str, Any]) -> Dict[str, Any]:
    return {"now": "2026-03-02T00:00:00Z"}


TOOLS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "get_time": tool_get_time,
}



SYSTEM_PROMPT = """You are a helpful assistant.

If you need to use a tool, respond with ONLY a single JSON object and nothing else:
{"action":"tool","name":"<tool_name>","args":{...}}

If no tool is needed, respond normally in plain text.

Available tools:
- get_time: returns a time payload (stub).
"""


def _try_parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """
    Find and parse a tool-call JSON object anywhere inside the model output.
    Accepts:
      - pure JSON
      - fenced JSON
      - JSON preceded by <think>...</think> or other text
    """
    if not text:
        return None

    raw = text.strip()

    # If fenced, try to pull the content inside fences
    if "```" in raw:
        parts = raw.split("```")
        # try each fenced chunk
        for i in range(1, len(parts), 2):
            chunk = parts[i].strip()
            if chunk.lower().startswith("json"):
                chunk = chunk[4:].strip()
            try:
                obj = json.loads(chunk)
                if isinstance(obj, dict) and obj.get("action") == "tool" and isinstance(obj.get("name"), str):
                    if "args" not in obj or isinstance(obj["args"], dict) or obj["args"] is None:
                        obj["args"] = obj.get("args") or {}
                        return obj
            except Exception:
                pass

    # Otherwise, find the first JSON object that looks like a tool call
    # We scan for a substring starting at '{' and ending at a matching '}'.
    start_positions = [i for i, ch in enumerate(raw) if ch == "{"]

    for start in start_positions:
        depth = 0
        for end in range(start, len(raw)):
            ch = raw[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = raw[start : end + 1]
                    try:
                        obj = json.loads(candidate)
                    except Exception:
                        break  # malformed candidate, stop this start and try next

                    if (
                        isinstance(obj, dict)
                        and obj.get("action") == "tool"
                        and isinstance(obj.get("name"), str)
                    ):
                        if "args" not in obj or obj["args"] is None:
                            obj["args"] = {}
                        if not isinstance(obj["args"], dict):
                            break
                        return obj
                    break

    return None


async def _call_ollama(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    POST /api/chat
    Request:
      {"model": "...", "messages": [...], "stream": false, "options": {...}}
    Response:
      {"message": {"role":"assistant","content":"..."}, ...}
    """
    payload: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.4},
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(OLLAMA_CHAT_URL, json=payload)
        r.raise_for_status()
        return r.json()


async def run_agent(
    user_message: str,
    history: Optional[List[Dict[str, Any]]] = None,
    max_tool_hops: int = 3,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    A minimal agent loop:
      1) Send system + history + user message
      2) If assistant returns tool-call JSON => execute tool => send TOOL_RESULT back
      3) Otherwise return plain-text response

    history is Ollama-style messages:
      [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]

    Returns: (reply_text, updated_history_without_system)
    """
    history = history or []

    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    for _ in range(max_tool_hops):
        resp = await _call_ollama(messages)
        assistant_msg = (resp.get("message") or {})
        content = (assistant_msg.get("content") or "").strip()

        tool_call = _try_parse_tool_call(content)
        if not tool_call:
            # normal answer path
            messages.append({"role": "assistant", "content": content})
            return content, messages[1:]  # exclude system

        # tool execution path
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {}) or {}
        fn = TOOLS.get(tool_name)

        result = fn(tool_args) if fn else {"error": f"Unknown tool: {tool_name}"}

        # keep the tool-call in the conversation
        messages.append({"role": "assistant", "content": json.dumps(tool_call)})

        # Ollama doesn't universally support a "tool" role, so we add a tagged assistant message
        messages.append(
            {
                "role": "assistant",
                "content": f"TOOL_RESULT {tool_name}: {json.dumps(result)}",
            }
        )

    # max hops reached (safety)
    fallback = "I couldn't complete the tool workflow. Please try again."
    messages.append({"role": "assistant", "content": fallback})
    return fallback, messages[1:]  # exclude system