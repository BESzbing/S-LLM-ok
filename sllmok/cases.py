"""Test cases: positive capability checks + negative error-handling checks.

Every case returns (ok, detail) where ok may be None, meaning "not applicable /
cannot be judged on this server" and the runner records SKIP.

Negative cases follow one rule: a *graceful* rejection is PASS (4xx with a JSON
body), a 5xx or a dropped connection is FAIL, and a 2xx is PASS only when the
server is documented to be lenient (otherwise SKIP with an explanation).
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

from .protocols import TOOL_SCHEMA
from .session import Session

CASES: Dict[str, dict] = {}

ALL_PROTOCOLS = ("chat", "responses", "messages")


def case(name: str, kind: str = "positive", protocols=ALL_PROTOCOLS, desc: str = ""):
    def deco(fn):
        CASES[name] = {"fn": fn, "kind": kind, "protocols": tuple(protocols), "desc": desc}
        return fn
    return deco


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _jsonish(body: str) -> bool:
    b = (body or "").lstrip()
    if not (b.startswith("{") or b.startswith("[")):
        return False
    try:
        json.loads(b)
        return True
    except ValueError:
        return False


def _reject(status: int, body: str, allow_2xx: str = "skip") -> Tuple[Optional[bool], str]:
    """Judge a request that *should* be refused."""
    if status == 0:
        return False, "transport failure: %s" % (body or "")[:120]
    if status >= 500:
        return False, "server error HTTP %d (should be 4xx): %s" % (status, body[:160])
    if 400 <= status < 500:
        if not _jsonish(body):
            return False, "HTTP %d but body is not JSON (HTML/stack leak): %r" % (status, body[:100])
        return True, "HTTP %d rejected cleanly" % status
    if allow_2xx == "pass":
        return True, "HTTP %d accepted (lenient server)" % status
    return None, "HTTP %d accepted, server does not validate this" % status


def _accept(status: int, body: str) -> Tuple[Optional[bool], str]:
    if status == 0:
        return False, "transport failure: %s" % (body or "")[:120]
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    if 200 <= status < 300:
        return True, "HTTP %d accepted" % status
    return None, "HTTP %d rejected, cannot exercise this path" % status


def _first_user_text(session: Session) -> dict:
    return {"role": "user", "content": "hi"}


# --------------------------------------------------------------------------
# positive cases
# --------------------------------------------------------------------------
@case("basic", desc="single-turn answer")
def basic(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    _, text, _ = session.complete(
        [{"role": "user", "content": "Reply with exactly one word: PONG. No other text."}],
        max_tokens=ctx["max_tokens"])
    if "pong" in _norm(text):
        return True, "text=%r" % text[:80]
    return False, "expected PONG, got %r" % text[:160]


@case("system_prompt", desc="system / instructions honoured")
def system_prompt(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    _, text, _ = session.complete(
        [{"role": "system", "content": "You are a terse health probe. Answer with exactly: READY"},
         {"role": "user", "content": "status?"}],
        max_tokens=ctx["max_tokens"])
    if "ready" in _norm(text):
        return True, "text=%r" % text[:80]
    return False, "system prompt not honoured, got %r" % text[:160]


@case("multi_turn", desc="history carried across turns")
def multi_turn(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    history = [{"role": "user", "content": "Remember this codename: ZEPHYR-42."}]
    _, t1, _ = session.complete(history, max_tokens=ctx["max_tokens"])
    history += [{"role": "assistant", "content": t1},
                {"role": "user", "content": "What codename did I ask you to remember? "
                                            "Answer with just the codename."}]
    _, t2, _ = session.complete(history, max_tokens=ctx["max_tokens"])
    if "zephyr42" in _norm(t2):
        return True, "recalled in turn 2 (%d+%d chars)" % (len(t1), len(t2))
    return False, "history lost, turn2=%r" % t2[:160]


@case("tool_call", desc="tool call + local execution + result round-trip")
def tool_call(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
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


@case("stream", desc="real SSE streaming + TTFT")
def stream(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    text, events = session.stream(
        [{"role": "user", "content": "Count from 1 to 5, separated by spaces."}],
        max_tokens=ctx["max_tokens"])
    ttft = session.last_ttft_ms
    if not text.strip():
        return False, "empty stream (%d events)" % events
    if events < 2:
        return False, "only %d SSE event(s), content=%r" % (events, text[:120])
    return True, "%d events, %d chars, TTFT=%.0fms" % (events, len(text), ttft or -1)


# --------------------------------------------------------------------------
# negative cases: request validation
# --------------------------------------------------------------------------
@case("bad_api_key", kind="negative", desc="wrong credentials -> 401/403 (SKIP if auth disabled)")
def bad_api_key(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    headers = session.protocol.headers()
    headers["Authorization"] = "Bearer sllmok-wrong-key"
    if "x-api-key" in headers:
        headers["x-api-key"] = "sllmok-wrong-key"
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": "hi"}], 8)
    status, body, _ = session.raw(payload, headers=headers)
    if status in (401, 403):
        return True, "HTTP %d rejected cleanly" % status
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    if status == 0:
        return False, "transport failure: %s" % body[:120]
    return None, "HTTP %d accepted: auth is not enforced on this endpoint" % status


@case("empty_body", kind="negative", desc="zero-length body")
def empty_body(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    status, body, _ = session.raw(body=b"", headers=session.protocol.headers())
    return _reject(status, body, allow_2xx="skip")


@case("invalid_utf8", kind="negative", desc="body is not valid UTF-8")
def invalid_utf8(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    status, body, _ = session.raw(body=b'{"messages": "\xff\xfe"}',
                                  headers=session.protocol.headers())
    return _reject(status, body, allow_2xx="skip")


@case("bad_model", kind="negative", desc="unknown model name must be rejected, not 5xx")
def bad_model(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    payload = session.protocol.text_payload("__sllmok_no_such_model__",
                                            [{"role": "user", "content": "hi"}], 8)
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("malformed_json", kind="negative", desc="broken JSON body -> 4xx, not 5xx")
def malformed_json(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    status, body, _ = session.raw(body=b'{"messages": [', headers=session.protocol.headers())
    return _reject(status, body, allow_2xx="skip")


@case("wrong_content_type", kind="negative", desc="JSON body with text/plain content-type")
def wrong_content_type(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    headers = session.protocol.headers()
    headers["Content-Type"] = "text/plain"
    body = json.dumps(session.protocol.text_payload(
        session.model, [{"role": "user", "content": "hi"}], 8)).encode()
    status, text, _ = session.raw(body=body, headers=headers)
    return _reject(status, text, allow_2xx="pass")


@case("empty_messages", kind="negative", desc="empty message list")
def empty_messages(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    payload = session.protocol.text_payload(session.model, [], 8)
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("missing_required_field", kind="negative", desc="required field omitted")
def missing_required_field(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    name = session.protocol.name
    if name == "chat":
        payload = {"model": session.model, "max_tokens": 8}
    elif name == "responses":
        payload = {"model": session.model, "max_output_tokens": 8}
    else:
        payload = {"model": session.model,
                   "messages": [{"role": "user", "content": "hi"}]}  # no max_tokens
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("bad_role", kind="negative", protocols=("chat", "messages"), desc="unknown message role")
def bad_role(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    payload = session.protocol.text_payload(
        session.model, [{"role": "wizard", "content": "hi"}], 8)
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("negative_max_tokens", kind="negative", protocols=("chat", "messages"), desc="max_tokens <= 0")
def negative_max_tokens(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": "hi"}], -5)
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("huge_max_tokens", kind="negative", protocols=("chat", "messages"), desc="max_tokens beyond model limit")
def huge_max_tokens(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    # keep this bounded: a service that honours max_tokens would otherwise generate
    # for minutes, and the point is only "large value is clamped or rejected"
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": "hi"}],
                                            ctx.get("huge_max_tokens", 8192))
    payload["stream"] = False
    status, body, _ = session.raw(payload)
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    if status == 0:
        return False, "transport failure: %s" % body[:120]
    return True, "HTTP %d (clamped or rejected, both fine)" % status


@case("oversize_input", kind="negative", desc="prompt far beyond the context window")
def oversize_input(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    limit = ctx.get("max_model_len") or 0
    # ~4 chars per token; when the window is unknown, use a comfortably absurd prompt
    reps = max(20000, int(limit * 4 / 12) + 2048) if limit else 40000
    text = "hello world " * reps
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": text}], 16)
    payload["stream"] = False
    try:
        status, body, _ = session.raw(payload, timeout=ctx.get("oversize_timeout", 60))
    except Exception as e:  # noqa: BLE001
        return None, "aborted after %.0fs (%s); server accepts prompts far beyond its window" % (
            ctx.get("oversize_timeout", 60), type(e).__name__)
    return _reject(status, body, allow_2xx="skip")


@case("bad_tools_schema", kind="negative", desc="tools with an invalid parameters field")
def bad_tools_schema(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    bad = {"name": "broken", "description": "broken schema", "parameters": "not-an-object"}
    payload = session.protocol.text_payload(
        session.model, [{"role": "user", "content": "hi"}], 8, tools=[bad])
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("unknown_tool_result", kind="negative", desc="tool_result for an id the server never issued")
def unknown_tool_result(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    name = session.protocol.name
    if name == "chat":
        payload = {"model": session.model, "max_tokens": 16, "messages": [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_sllmok_nope", "content": "x"}]}
    elif name == "responses":
        payload = {"model": session.model, "max_output_tokens": 16, "input": [
            {"role": "user", "content": "hi"},
            {"type": "function_call_output", "call_id": "call_sllmok_nope", "output": "x"}]}
    else:
        payload = {"model": session.model, "max_tokens": 16, "messages": [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [{"type": "tool_result",
                                          "tool_use_id": "toolu_sllmok_nope", "content": "x"}]}]}
    status, body, _ = session.raw(payload)
    return _reject(status, body, allow_2xx="skip")


@case("missing_anthropic_version", kind="negative", protocols=("messages",),
      desc="Anthropic requires the anthropic-version header")
def missing_anthropic_version(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    headers = session.protocol.headers()
    headers.pop("anthropic-version", None)
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": "hi"}], 8)
    status, body, _ = session.raw(payload, headers=headers)
    return _reject(status, body, allow_2xx="skip")


@case("responses_input_wrong_type", kind="negative", protocols=("responses",),
      desc="input must be a string or an item list")
def responses_input_wrong_type(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    status, body, _ = session.raw({"model": session.model, "input": 12345,
                                   "max_output_tokens": 8})
    return _reject(status, body, allow_2xx="skip")


# --------------------------------------------------------------------------
# negative cases: routing / transport resilience
# --------------------------------------------------------------------------
@case("mixed_load", kind="negative", desc="concurrent load with malformed requests mixed in")
def mixed_load(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    from .load import run_mixed
    report = run_mixed(
        session.base_url, session.protocol, session.model, session.protocol.api_key,
        requests_total=ctx.get("load_requests", 48),
        concurrency=ctx.get("load_concurrency", 8),
        bad_ratio=ctx.get("bad_ratio", 0.25),
        max_tokens=32, timeout=ctx.get("timeout", 120.0))
    ctx["_last_metrics"] = report
    session.requests += report["good_requests"] + report["total"]
    if report["error_5xx"] or report["transport_errors"]:
        return False, report["detail"]
    if not report["healthy_after"]:
        return False, "service unhealthy after the burst: " + report["detail"]
    if report["ok_2xx"] < report["good_requests"]:
        return False, "healthy requests lost under load: " + report["detail"]
    limit = ctx.get("max_slowdown") or 0
    if limit and report["slowdown"] > limit:
        return False, "p95 slowdown x%.2f > limit x%.2f: %s" % (
            report["slowdown"], limit, report["detail"])
    return True, report["detail"]


@case("unknown_endpoint", kind="negative", desc="unknown path must 404, not 5xx")
def unknown_endpoint(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    status, body, _ = session.raw({"model": session.model}, path="/v1/sllmok-does-not-exist")
    if status in (404, 405):
        return True, "HTTP %d" % status
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    return None, "HTTP %d for an unknown path" % status


@case("wrong_method", kind="negative", desc="GET on a POST-only endpoint")
def wrong_method(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    status, body, _ = session.raw(payload=None, method="GET")
    if status in (404, 405):
        return True, "HTTP %d" % status
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    return None, "HTTP %d for GET (endpoint accepts it?)" % status


@case("unicode_payload", kind="negative", desc="CJK + emoji + RTL payload")
def unicode_payload(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    text = "请只回答：好 😀 مرحبا \\n {\"not\": \"json\"}"
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": text}], 32)
    status, body, _ = session.raw(payload)
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    if status == 0:
        return False, "transport failure: %s" % body[:120]
    if 200 <= status < 300:
        return True, "HTTP 200 with non-ASCII input"
    return None, "HTTP %d for non-ASCII input" % status


@case("special_chars", kind="negative", desc="quotes/newlines/angle brackets must not break the parser")
def special_chars(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    text = 'line1\nline2 "quoted" \\backslash\\ </script> <|im_end|> {{ 1+1 }}'
    payload = session.protocol.text_payload(session.model, [{"role": "user", "content": text}], 32)
    status, body, _ = session.raw(payload)
    if status >= 500:
        return False, "server error HTTP %d: %s" % (status, body[:160])
    if status == 0:
        return False, "transport failure: %s" % body[:120]
    if 200 <= status < 300:
        return True, "HTTP 200 with control characters"
    return None, "HTTP %d for control characters" % status


@case("stream_abort_recovery", kind="negative", desc="client disconnect mid-stream must not wedge the server")
def stream_abort_recovery(session: Session, ctx: dict) -> Tuple[Optional[bool], str]:
    payload = session.protocol.text_payload(
        session.model, [{"role": "user", "content": "Count from 1 to 100 slowly."}],
        256, True, None)
    seen = session.abort_stream(payload)
    if seen < 2:
        return False, "stream produced no data before abort"
    _, text, _ = session.complete(
        [{"role": "user", "content": "Reply with exactly one word: PONG."}],
        max_tokens=ctx["max_tokens"])
    if "pong" in _norm(text):
        return True, "aborted after %d chunks, server still healthy" % seen
    return False, "server unhealthy after aborted stream, got %r" % text[:120]


ALL_CASES: List[str] = [n for n, m in CASES.items() if m["kind"] == "positive"] + \
                       [n for n, m in CASES.items() if m["kind"] == "negative"]