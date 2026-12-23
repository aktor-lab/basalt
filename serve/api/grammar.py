"""The `grammar` key of an engine request: what the engine builds its constraint from.

Sent only for a request with tools or a JSON response format, and only when the server option is on (`--grammar`,
default; `--no-grammar` disables grammar on all requests, including `strict: true`). A JSON format with tools offered
(tool_choice auto) holds the answer to tool calls or the JSON value; a forced call keeps the tools grammar alone. For a
model that thinks in blocks of its reply, a request whose thinking is off also says "think": false (Service.run): it
answers at once. Without any grammar that request sends {"kind": "text", "calls": <tools offered>, "think": false}."""
from __future__ import annotations

import json

from serve.frontend import tool_choice_of

REQUEST_KEY = "_grammar"        # in the request dict handed to the engine
GPROMPT_KEY = "_gprompt"        # token count of the original prompt when generated/forced tokens follow it


def _as_function(tool: dict) -> dict:
    """A tool in the OpenAI function-object shape."""
    return tool if tool.get("type") == "function" and isinstance(tool.get("function"), dict) \
        else {"type": "function", "function": tool}


def grammar_spec(enabled: bool, tools, tool_choice, raw_tools, response_format) -> dict | None:
    """The `grammar` value for a request, or None. `tools`: the tools offered (None when there are none or
    tool_choice is none); `raw_tools`: the request's tools as received; `response_format`: the chat path's shape
    ({"type": "json_schema", "json_schema": {...}} or {"type": "json_object"}), None for text.
    When `enabled` is False (--no-grammar), returns None for every request including `strict: true`.
    A JSON format with tools under tool_choice auto: the answer is tool calls or the JSON value."""
    del raw_tools
    if not enabled:
        return None
    answer = None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_schema":
        spec = response_format.get("json_schema") or {}
        answer = {"kind": "json_schema", "schema": spec["schema"]}
    elif kind == "json_object":
        answer = {"kind": "json_object"}
    if not tools:
        return answer
    calls = [_as_function(t) for t in tools]
    kind_tc, forced_name = tool_choice_of(tool_choice)
    if answer and kind_tc == "auto":
        return dict(answer, tools=calls)
    tc = "auto" if tool_choice is None else tool_choice
    if kind_tc == "named" and isinstance(tool_choice, dict) and tool_choice.get("namespace"):
        tc = {"type": "function", "function": {"name": forced_name}}
    return {"kind": "tools", "tools": calls, "tool_choice": tc}


def unenforced(enabled: bool, response_format) -> bool:
    """True when response_format asks for JSON output but the request would get no grammar key."""
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    return kind in ("json_schema", "json_object") and grammar_spec(enabled, None, None, None, response_format) is None


def engine_key(spec: dict | None) -> str:
    """The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the line is split at spaces)."""
    if not spec:
        return ""
    text = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return " grammar=" + text.replace(" ", "\\u0020")


def gprompt_key(gprompt) -> str:
    """The engine protocol's ` gprompt=<N>` when generated or forced tokens already follow the prompt."""
    return f" gprompt={int(gprompt)}" if gprompt is not None and int(gprompt) > 0 else ""

