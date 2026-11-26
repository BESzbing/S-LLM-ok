"""Adapters for the three wire protocols we care about.

Every adapter takes the same logical conversation (a list of {role, content}
dicts) and renders it in its own protocol, then normalises the answer back to
plain text + tool calls.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

ANTHROPIC_VERSION = "2023-06-01"


class ToolCall:
    def __init__(self, call_id: str, name: str, arguments: dict, raw: str = ""):
        self.call_id = call_id
        self.name = name
        self.arguments = arguments
        self.raw = raw

    def __repr__(self):
        return "ToolCall(%s, %s, %s)" % (self.name, self.arguments, self.call_id)


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw or "{}")
        return val if isinstance(val, dict) else {}
    except ValueError:
        return {}


class Protocol:
    name = "base"
    path = ""
    supports_tools = True
    supports_stream = True

    def __init__(self, api_key: str = "", extra_headers: Optional[dict] = None):
        self.api_key = api_key
        self.extra_headers = extra_headers or {}

    def headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer %s" % self.api_key
        h.update(self.extra_headers)
        return h

    # --- request building -------------------------------------------------
    def text_payload(self, model: str, messages: List[dict], max_tokens: int,
                     stream: bool = False, tools: Optional[List[dict]] = None) -> dict:
        raise NotImplementedError

    # --- response normalisation -------------------------------------------
    def extract_text(self, obj: dict) -> str:
        raise NotImplementedError

    def extract_tool_calls(self, obj: dict) -> List[ToolCall]:
        return []

    def delta_text(self, event: str, obj: dict) -> Optional[str]:
        return None

    def tool_turn(self, messages: List[dict], assistant_obj: dict,
                  calls: List[ToolCall], results: List[str]) -> List[dict]:
        """Return the message list for the follow-up turn after a tool call."""
        raise NotImplementedError


class ChatProtocol(Protocol):
    name = "chat"
    path = "/v1/chat/completions"

    def text_payload(self, model, messages, max_tokens, stream=False, tools=None):
        p = {"model": model, "messages": messages, "max_tokens": max_tokens,
             "temperature": 0, "stream": stream}
        if tools:
            p["tools"] = [{"type": "function", "function": t} for t in tools]
        return p

    def extract_text(self, obj):
        try:
            msg = obj["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return ""
        return msg.get("content") or ""

    def extract_tool_calls(self, obj):
        out = []
        try:
            msg = obj["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return out
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            out.append(ToolCall(tc.get("id", ""), fn.get("name", ""),
                                _parse_args(fn.get("arguments")), fn.get("arguments", "")))
        return out

    def delta_text(self, event, obj):
        try:
            return obj["choices"][0]["delta"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            return ""

    def tool_turn(self, messages, assistant_obj, calls, results):
        msg = assistant_obj["choices"][0]["message"]
        out = list(messages) + [{"role": "assistant",
                                 "content": msg.get("content") or "",
                                 "tool_calls": msg.get("tool_calls") or []}]
        for call, res in zip(calls, results):
            out.append({"role": "tool", "tool_call_id": call.call_id, "content": res})
        return out


class ResponsesProtocol(Protocol):
    name = "responses"
    path = "/v1/responses"

    def text_payload(self, model, messages, max_tokens, stream=False, tools=None):
        instructions = None
        items = []
        for m in messages:
            if m.get("role") == "system":
                instructions = m.get("content")
            else:
                items.append(m)
        p = {"model": model, "input": items, "max_output_tokens": max_tokens,
             "temperature": 0, "stream": stream}
        if instructions:
            p["instructions"] = instructions
        if tools:
            p["tools"] = [{"type": "function", "name": t["name"],
                           "description": t.get("description", ""),
                           "parameters": t.get("parameters", {"type": "object", "properties": {}})}
                          for t in tools]
        return p

    def extract_text(self, obj):
        parts = []
        for item in obj.get("output") or []:
            if item.get("type") != "message":
                continue
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text") or "")
        return "".join(parts)

    def extract_tool_calls(self, obj):
        out = []
        for item in obj.get("output") or []:
            if item.get("type") != "function_call":
                continue
            out.append(ToolCall(item.get("call_id") or item.get("id", ""),
                                item.get("name", ""),
                                _parse_args(item.get("arguments")),
                                item.get("arguments", "")))
        return out

    def delta_text(self, event, obj):
        if event in ("response.output_text.delta", "response.text.delta"):
            return obj.get("delta") or ""
        return ""

    def tool_turn(self, messages, assistant_obj, calls, results):
        out = list(messages)
        for item in assistant_obj.get("output") or []:
            if item.get("type") == "function_call":
                out.append({"type": "function_call", "call_id": item.get("call_id"),
                            "name": item.get("name"), "arguments": item.get("arguments")})
        for call, res in zip(calls, results):
            out.append({"type": "function_call_output", "call_id": call.call_id, "output": res})
        return out


class MessagesProtocol(Protocol):
    name = "messages"
    path = "/v1/messages"

    def headers(self):
        h = super().headers()
        h.setdefault("anthropic-version", ANTHROPIC_VERSION)
        if self.api_key:
            h["x-api-key"] = self.api_key
        return h

    def text_payload(self, model, messages, max_tokens, stream=False, tools=None):
        system = None
        msgs = []
        for m in messages:
            if m.get("role") == "system":
                system = m.get("content")
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        p = {"model": model, "messages": msgs, "max_tokens": max_tokens,
             "temperature": 0, "stream": stream}
        if system:
            p["system"] = system
        if tools:
            p["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                           "input_schema": t.get("parameters", {"type": "object", "properties": {}})}
                          for t in tools]
        return p

    def extract_text(self, obj):
        return "".join(b.get("text") or "" for b in obj.get("content") or []
                       if b.get("type") == "text")

    def extract_tool_calls(self, obj):
        out = []
        for b in obj.get("content") or []:
            if b.get("type") == "tool_use":
                out.append(ToolCall(b.get("id", ""), b.get("name", ""),
                                    b.get("input") or {}, json.dumps(b.get("input") or {})))
        return out

    def delta_text(self, event, obj):
        if obj.get("type") == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("type") == "text_delta":
                return d.get("text") or ""
        return ""

    def tool_turn(self, messages, assistant_obj, calls, results):
        blocks = []
        for b in assistant_obj.get("content") or []:
            if b.get("type") == "text":
                blocks.append({"type": "text", "text": b.get("text") or ""})
            elif b.get("type") == "tool_use":
                blocks.append({"type": "tool_use", "id": b.get("id"), "name": b.get("name"),
                               "input": b.get("input") or {}})
        out = list(messages) + [{"role": "assistant", "content": blocks}]
        out.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.call_id, "content": r}
            for c, r in zip(calls, results)]})
        return out


PROTOCOLS = {
    "chat": ChatProtocol,
    "responses": ResponsesProtocol,
    "messages": MessagesProtocol,
}

TOOL_SCHEMA = {
    "list_dir": {
        "name": "list_dir",
        "description": "List file names in a directory on the host running the tool.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string",
                                                                 "description": "absolute directory path"}},
                       "required": ["path"]},
    },
    "read_file": {
        "name": "read_file",
        "description": "Read a UTF-8 text file and return its content.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]},
    },
}