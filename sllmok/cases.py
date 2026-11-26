"""The actual test cases. Each returns (ok, detail)."""
from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Tuple

from .protocols import TOOL_SCHEMA
from .session import Session

CASES: Dict[str, Callable[[Session, dict], Tuple[bool, str]]] = {}


def case(name: str):
    def deco(fn):
        CASES[name] = fn
        return fn
    return deco


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


@case("basic")
def basic(session: Session, ctx: dict) -> Tuple[bool, str]:
    _, text, _ = session.complete(
        [{"role": "user", "content": "Reply with exactly one word: PONG. No other text."}],
        max_tokens=ctx["max_tokens"])
    if "pong" in _norm(text):
        return True, "text=%r" % text[:80]
    return False, "expected PONG, got %r" % text[:160]


@case("system_prompt")
def system_prompt(session: Session, ctx: dict) -> Tuple[bool, str]:
    _, text, _ = session.complete(
        [{"role": "system", "content": "You are a terse health probe. Answer with exactly: READY"},
         {"role": "user", "content": "status?"}],
        max_tokens=ctx["max_tokens"])
    if "ready" in _norm(text):
        return True, "text=%r" % text[:80]
    return False, "system prompt not honoured, got %r" % text[:160]


@case("multi_turn")
def multi_turn(session: Session, ctx: dict) -> Tuple[bool, str]:
    history = [{"role": "user", "content": "Remember this codename: ZEPHYR-42."}]
    _, t1, _ = session.complete(history, max_tokens=ctx["max_tokens"])
    history += [{"role": "assistant", "content": t1},
                {"role": "user", "content": "What codename did I ask you to remember? "
                                            "Answer with just the codename."}]
    _, t2, _ = session.complete(history, max_tokens=ctx["max_tokens"])
    if "zephyr42" in _norm(t2):
        return True, "recalled in turn 2 (%d+%d chars)" % (len(t1), len(t2))
    return False, "history lost, turn2=%r" % t2[:160]


@case("tool_call")
def tool_call(session: Session, ctx: dict) -> Tuple[bool, str]:
    tools = [TOOL_SCHEMA["list_dir"], TOOL_SCHEMA["read_file"]]
    messages = [{"role": "user",
                 "content": "Use the list_dir tool exactly once on the directory %s. "
                            "Do not guess the contents." % ctx["sandbox"]}]
    obj, text, calls = session.complete(messages, max_tokens=ctx["max_tokens"], tools=tools)
    if not calls:
        return False, "model produced no tool_calls (text=%r); check server --tool-call-parser" % text[:120]
    target = [c for c in calls if c.name == "list_dir"]
    if not target:
        return False, "expected list_dir, got %s" % [c.name for c in calls]
    path = str(target[0].arguments.get("path", ""))
    if os.path.normpath(path) != os.path.normpath(ctx["sandbox"]):
        return False, "list_dir called with %r (expected %r)" % (path, ctx["sandbox"])

    results = session.run_tools(calls)
    followup = session.protocol.tool_turn(messages, obj, calls, results)
    followup.append({"role": "user", "content": "From that listing, reply with the file name "
                                                "that ends with .log and nothing else."})
    _, text2, _ = session.complete(followup, max_tokens=ctx["max_tokens"], tools=tools)
    if "beta.log" in (text2 or "").lower():
        return True, "tool round-trip ok (%d call(s))" % len(calls)
    return False, "tool result not used, final=%r" % text2[:160]


@case("stream")
def stream(session: Session, ctx: dict) -> Tuple[bool, str]:
    text, events = session.stream(
        [{"role": "user", "content": "Count from 1 to 5, separated by spaces."}],
        max_tokens=ctx["max_tokens"])
    ttft = session.last_ttft_ms
    if not text.strip():
        return False, "empty stream (%d events)" % events
    if events < 2:
        return False, "only %d SSE event(s), content=%r" % (events, text[:120])
    return True, "%d events, %d chars, TTFT=%.0fms" % (events, len(text), ttft or -1)


ALL_CASES: List[str] = ["basic", "system_prompt", "multi_turn", "tool_call", "stream"]
