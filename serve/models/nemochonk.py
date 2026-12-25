"""The NemoChonk (Mistral Large 5 / NemoChonk-Nano-95B) dialect: tekken v15 special tokens,
[THINK]...[/THINK] reasoning, [TOOL_CALLS]name[ARGS]{...} tool calls, and per-request
reasoning_effort (`low` | `high` | `max`) via [MODEL_SETTINGS]...[/MODEL_SETTINGS].

Recommended default sampling: temperature=1.0, top_p=1.0, min_p=0.005.
"""
from __future__ import annotations

import json
import math

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
SYS, SYS_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
AVAIL_TOOLS, AVAIL_TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
TOOL_RES, TOOL_RES_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
TOOL_CONTENT = "[TOOL_CONTENT]"
CALL, ARGS, CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"
THINK, THINK_END = "[THINK]", "[/THINK]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
IMG, IMG_BREAK, IMG_END = "[IMG]", "[IMG_BREAK]", "[IMG_END]"
IMG_TOKEN_ID, IMG_BREAK_TOKEN_ID, IMG_END_TOKEN_ID = 10, 12, 13
VISION_PATCH_SIZE = 14
VISION_SPATIAL_MERGE = 2
VISION_CELL_SIZE = VISION_PATCH_SIZE * VISION_SPATIAL_MERGE
VISION_MAX_IMAGE_SIZE = 1540

DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
VALID_EFFORTS = ("low", "high", "max")

HOLD = (CALL, ARGS, CALL_ID, THINK, THINK_END, EOS, INST, INST_END)


def plan_image_grid(width: int, height: int, max_image_size: int = VISION_MAX_IMAGE_SIZE) -> tuple[int, int]:
    """Pixtral merged token grid (mw, mh) matching src/models/nemochonk/vision/plan.cpp."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if max_image_size < VISION_CELL_SIZE:
        raise ValueError(f"max_image_size must be at least {VISION_CELL_SIZE}, got {max_image_size}")
    max_edge = (max_image_size // VISION_CELL_SIZE) * VISION_CELL_SIZE
    ratio = max(width / max_edge, height / max_edge)
    rw, rh = width, height
    if ratio > 1.0:
        rw = max(1, math.floor(width / ratio))
        rh = max(1, math.floor(height / ratio))
    mw = (rw - 1) // VISION_CELL_SIZE + 1
    mh = (rh - 1) // VISION_CELL_SIZE + 1
    return mw, mh


def tekken_image_tokens(mw: int, mh: int) -> list[int]:
    """Tekken v15 placeholder token IDs for a (mw, mh) merged grid:
    ([IMG] * mw, [IMG_BREAK]) * (mh - 1) + ([IMG] * mw, [IMG_END])."""
    if mw <= 0 or mh <= 0:
        return []
    out: list[int] = []
    for r in range(mh):
        out.extend([IMG_TOKEN_ID] * mw)
        out.append(IMG_BREAK_TOKEN_ID if r + 1 < mh else IMG_END_TOKEN_ID)
    return out


def tekken_image_text(mw: int, mh: int) -> str:
    """Tekken v15 placeholder token string for a (mw, mh) merged grid."""
    if mw <= 0 or mh <= 0:
        return ""
    rows = []
    for r in range(mh):
        rows.append(IMG * mw + (IMG_BREAK if r + 1 < mh else IMG_END))
    return "".join(rows)


class NemoChonkTemplate:
    """Prompt renderer for Mistral Tekken v15 chat, tools, reasoning_effort, and images."""

    def __init__(self, source: str = ""):
        self.source = source

    @staticmethod
    def _format_tools(tools: list[dict] | None) -> str:
        if not tools:
            return ""
        formatted = []
        for t in tools:
            if "function" in t and isinstance(t["function"], dict):
                formatted.append({"type": "function", "function": t["function"]})
            else:
                formatted.append({"type": "function", "function": t})
        return f"{AVAIL_TOOLS}{json.dumps(formatted, ensure_ascii=False)}{AVAIL_TOOLS_END}"

    @staticmethod
    def _render_content(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "image":
                    chunks.append(IMG)
                elif item.get("type") == "text":
                    chunks.append(item.get("text") or "")
            return "".join(chunks)
        return "" if content is None else str(content)

    def render(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> str:
        effort = kwargs.get("reasoning_effort", "high")
        if effort is not None and effort not in VALID_EFFORTS:
            raise ValueError(f"unsupported reasoning_effort {effort!r}; expected one of {VALID_EFFORTS}")
        enable_thinking = kwargs.get("enable_thinking", True)
        preserve_thinking = kwargs.get("preserve_thinking", False)

        parts: list[str] = [BOS]

        # Extract optional leading system message
        idx = 0
        if messages and messages[0].get("role") == "system":
            sys_text = self._render_content(messages[0].get("content"))
            parts.append(f"{SYS}{sys_text}{SYS_END}")
            idx = 1

        # Model settings block (reasoning_effort: low | high | max)
        if effort is not None:
            settings_obj = {"reasoning_effort": effort}
            parts.append(f"{SETTINGS}{json.dumps(settings_obj, ensure_ascii=False)}{SETTINGS_END}")

        if tools:
            parts.append(self._format_tools(tools))

        last_user_idx = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user_idx = i

        while idx < len(messages):
            m = messages[idx]
            role = m.get("role", "")
            content = self._render_content(m.get("content"))
            if role == "user":
                parts.append(f"{INST}{content}{INST_END}")
            elif role == "assistant":
                reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                if reasoning and (preserve_thinking or idx > last_user_idx):
                    parts.append(f"{THINK}{reasoning}{THINK_END}")
                if content:
                    parts.append(content)
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", tc)
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", {})
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    cid = tc.get("id")
                    if cid:
                        parts.append(f"{CALL}{name}{CALL_ID}{cid}{ARGS}{args_str}")
                    else:
                        parts.append(f"{CALL}{name}{ARGS}{args_str}")
                parts.append(EOS)
            elif role == "tool":
                cid = m.get("tool_call_id") or ""
                body = f"{CALL_ID}{cid}{TOOL_CONTENT}{content}" if cid else f"{TOOL_CONTENT}{content}"
                parts.append(f"{TOOL_RES}{body}{TOOL_RES_END}")
            idx += 1

        if add_generation_prompt and not enable_thinking:
            parts.append(f"{THINK}{THINK_END}")
        return "".join(parts)


def _invalid_constant(value: str):
    """The Python decoder also accepts NaN and infinities by default."""
    raise ValueError(f"invalid JSON constant {value}")


def _argument_end(buf: str) -> int | None:
    """End of a JSON object or the start of a new call outside a string. None while incomplete."""
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(buf):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
            elif ch == "[" and buf.startswith(CALL, i):
                return i
    return None


class NemoChonkParser:
    """Incremental streaming parser for NemoChonk replies:
      [THINK]reasoning[/THINK]answer[TOOL_CALLS]fn_name[ARGS]{"k": "v"}[TOOL_CALLS]...
    Handles arbitrary chunk splits (down to 1 char) across markers and JSON arguments.
    """

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"
        self.thinking_enabled = thinking
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = tools or []
        self.call: ToolCall | None = None
        self._call_stage = ""          # "name" | "args"
        self._call_id: str | None = None
        self._streamed_args_len = 0
        self.calls_seen = False

    def _emit(self, out: list[Event], kind: str, upto: int) -> None:
        if upto > 0:
            out.append(Event(kind, self.buf[:upto]))
            self.buf = self.buf[upto:]

    def _reasoning(self, out: list[Event]) -> bool:
        end = self.buf.find(THINK_END)
        if end >= 0:
            self._emit(out, "reasoning", end)
            self.buf = self.buf[len(THINK_END):]
            self.state = "content"
            return True
        keep = frontend.hold_back(self.buf, HOLD)
        self._emit(out, "reasoning", len(self.buf) - keep)
        return False

    def _content(self, out: list[Event]) -> bool:
        think_at = self.buf.find(THINK)
        call_at = self.buf.find(CALL)

        if think_at >= 0 and (call_at < 0 or think_at < call_at):
            self._emit(out, "content", think_at)
            self.buf = self.buf[len(THINK):]
            self.state = "reasoning"
            return True

        if call_at >= 0:
            self._emit(out, "content", call_at)
            self.buf = self.buf[len(CALL):]
            self.state = "call"
            self._call_stage = "name"
            self._call_id = None
            self.call = None
            self._streamed_args_len = 0
            self.calls_seen = True
            return True

        keep = frontend.hold_back(self.buf, HOLD)
        self._emit(out, "content", len(self.buf) - keep)
        return False

    def _call(self, out: list[Event]) -> bool:
        if self._call_stage == "name":
            args_at = self.buf.find(ARGS)
            again = self.buf.find(CALL)
            if again >= 0 and (args_at < 0 or again < args_at):
                self.buf = self.buf[again:]
                self.state = "content"
                return True
            if args_at < 0:
                return False
            header = self.buf[:args_at]
            self.buf = self.buf[args_at + len(ARGS):]
            name, marker, cid = header.partition(CALL_ID)
            name, cid = name.strip(), cid.strip()
            if not name or (marker and not cid):
                self.state = "content"
                return True
            self.call = ToolCall(name, {}, cid) if cid else ToolCall(name, {})
            self._call_stage = "args"
            return True

        # The next object belongs to this call only if it immediately follows [ARGS].
        assert self.call is not None
        self.buf = self.buf.lstrip()
        if not self.buf:
            return False
        if not self.buf.startswith("{"):
            self.call = None
            self.state = "content"
            return True
        if self.stream_tools and not self._streamed_args_len:
            out.append(Event("tool_start", call=self.call))
        end = _argument_end(self.buf)
        if end is None:
            if self.stream_tools:
                safe = len(self.buf) - frontend.hold_back(self.buf, HOLD)
                if safe > self._streamed_args_len:
                    out.append(Event("tool_args", self.buf[self._streamed_args_len:safe], call=self.call))
                    self._streamed_args_len = safe
            return False

        raw_json = self.buf[:end]
        try:
            parsed = json.loads(raw_json, parse_constant=_invalid_constant)
        except (ValueError, RecursionError):
            # Leave any streamed prefix unfinished. An invalid object is not a call with empty arguments.
            pass
        else:
            if self.stream_tools and len(raw_json) > self._streamed_args_len:
                out.append(Event("tool_args", raw_json[self._streamed_args_len:], call=self.call))
            out.append(Event("tool_call", call=ToolCall(self.call.name, parsed, self.call.id)))
        self.buf = self.buf[end:]
        self.call = None
        self._call_stage = ""
        self._streamed_args_len = 0
        self.state = "content"
        return True

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            moved = {"reasoning": self._reasoning, "content": self._content, "call": self._call}[self.state](out)
            if not moved:
                return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        while self.state == "call" and self._call(out):
            pass
        if self.state == "call":
            # Drop incomplete trailing tool call
            self.call = None
            self._call_stage = ""
            self.buf = ""
            self.state = "content"
        if self.buf:
            self._emit(out, self.state, len(self.buf))
        return out


class NemoChonk(Dialect):
    name = "nemochonk"
    stop_texts = (EOS,)
    reasoning_close = THINK_END
    call_newlines = 0
    in_engine_vision = True
    vision_section = "vision/pixtral"
    image_pad = IMG
    image_start = ""
    default_sampling = dict(DEFAULT_SAMPLING)
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": True,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def effort_level(self, level):
        if isinstance(level, int):
            if level <= 2048:
                return "low"
            if level <= 8192:
                return "high"
            return "max"
        mapping = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "max": "max"}
        if level not in mapping:
            raise ValueError(f"unknown reasoning effort {level!r}: use low, high or max")
        return mapping[level]

    def template(self, source: str = ""):
        return NemoChonkTemplate(source)

    def parser(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        return NemoChonkParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name: str | None) -> str:
        return CALL + (f"{name}{ARGS}" if name else "")
