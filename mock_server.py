#!/usr/bin/env python3
"""Deterministic reference implementation of chat / responses / messages.

It also implements the *validation* a real service is expected to do, so the
negative test cases have something meaningful to assert against:

    python mock_server.py --port 18099
    sllmok --url http://127.0.0.1:18099        # 23 cases, all pass
"""
from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "mock-1"
MAX_TOKENS = 4096
MAX_CHARS = 200000


def _answer(text: str) -> str:
    t = (text or "").lower()
    if "zephyr-42" in t:
        return "ZEPHYR-42"
    if "pong" in t:
        return "PONG"
    if "ready" in t:
        return "READY"
    if "count from 1 to 5" in t:
        return "1 2 3 4 5"
    return "ok"


def _dir_arg(text: str) -> str:
    m = re.search(r"(/[\w./-]+)", text or "")
    return m.group(1).rstrip(".") if m else "/tmp"


def _tools_bad(tools) -> bool:
    for t in tools or []:
        if not isinstance(t, dict):
            return True
        fn = t.get("function") if isinstance(t.get("function"), dict) else {}
        params = t.get("parameters", t.get("input_schema", fn.get("parameters")))
        if params is not None and not isinstance(params, dict):
            return True
    return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # -- helpers ----------------------------------------------------------
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._json(code, {"error": {"message": msg, "type": "invalid_request_error"}})

    def _sse(self, items):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for name, obj in items:
            chunk = (("event: %s\n" % name) if name else "") + "data: " + json.dumps(obj) + "\n\n"
            data = chunk.encode()
            self.wfile.write(("%x\r\n" % len(data)).encode() + data + b"\r\n")
            self.wfile.flush()

    def _finish(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            return self._json(200, {"object": "list", "data": [
                {"id": MODEL, "object": "model", "max_model_len": 262144}]})
        if self.path.startswith("/v1/chat/completions") or self.path.startswith("/v1/responses") \
                or self.path.startswith("/v1/messages"):
            return self._err(405, "method not allowed")
        self._err(404, "not found")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            req = json.loads(raw or b"{}")
        except (ValueError, UnicodeDecodeError):
            return self._err(400, "invalid JSON body")
        if not isinstance(req, dict):
            return self._err(400, "body must be a JSON object")

        if self.path.startswith("/v1/chat/completions"):
            return self._chat(req)
        if self.path.startswith("/v1/responses"):
            return self._responses(req)
        if self.path.startswith("/v1/messages"):
            return self._messages(req)
        return self._err(404, "not found")

    # -- validation shared by all three -----------------------------------
    def _check_common(self, req):
        if req.get("model") != MODEL:
            return "unknown model: %r" % req.get("model")
        if _tools_bad(req.get("tools")):
            return "tools[].parameters must be an object"
        if "max_tokens" in req and req["max_tokens"] is not None and req["max_tokens"] <= 0:
            return "max_tokens must be > 0"
        return None

    def _too_big(self, text: str) -> bool:
        return len(text or "") > MAX_CHARS

    # -- chat -------------------------------------------------------------
    def _chat(self, req):
        err = self._check_common(req)
        if err:
            return self._err(400, err)
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return self._err(400, "messages must be a non-empty array")
        called_ids = set()
        for i, m in enumerate(msgs):
            role = m.get("role")
            if role not in ("user", "assistant", "system", "tool"):
                return self._err(400, "invalid role %r at index %d" % (role, i))
            if role == "assistant":
                for tc in m.get("tool_calls") or []:
                    called_ids.add(tc.get("id"))
            if role == "tool":
                if m.get("tool_call_id") not in called_ids:
                    return self._err(400, "tool_call_id %r was never issued" % m.get("tool_call_id"))
        if self._too_big(json.dumps(msgs)):
            return self._err(413, "request too large")

        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        last_user = ""
        for m in msgs:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                last_user = m["content"]
        tools = req.get("tools") or []
        max_tokens = min(int(req.get("max_tokens") or 256), MAX_TOKENS)

        if tools and "list_dir" in json.dumps(tools) and "list_dir" in last_user.lower() and not has_tool_result:
            call = {"id": "call_mock_1", "type": "function",
                    "function": {"name": "list_dir", "arguments": json.dumps({"path": _dir_arg(last_user)})}}
            msg = {"role": "assistant", "content": "", "tool_calls": [call]}
        elif has_tool_result:
            msg = {"role": "assistant", "content": "beta.log"}
        else:
            msg = {"role": "assistant", "content": _answer(last_user + " " + json.dumps(msgs))}

        if not req.get("stream"):
            return self._json(200, {"id": "chatcmpl-mock", "object": "chat.completion", "model": MODEL,
                                    "choices": [{"index": 0, "message": msg,
                                                 "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}})

        chunks = []
        if msg.get("tool_calls"):
            chunks.append({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "model": MODEL,
                           "choices": [{"index": 0, "delta": {"tool_calls": [
                               {"index": 0, "id": "call_mock_1", "type": "function",
                                "function": {"name": "list_dir", "arguments": json.dumps({"path": _dir_arg(last_user)})}}]},
                               "finish_reason": None}]})
        else:
            for tok in (msg.get("content") or "").split(" "):
                chunks.append({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "model": MODEL,
                               "choices": [{"index": 0, "delta": {"content": tok + " "}, "finish_reason": None}]})
        chunks.append({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "model": MODEL,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        self._sse([("", c) for c in chunks])
        self._finish()

    # -- responses --------------------------------------------------------
    def _responses(self, req):
        err = self._check_common(req)
        if err:
            return self._err(400, err)
        inp = req.get("input")
        if inp is None:
            return self._err(400, "input is required")
        if isinstance(inp, str):
            items = [{"role": "user", "content": inp}]
        elif isinstance(inp, list):
            items = inp
            if not items:
                return self._err(400, "input must not be empty")
        else:
            return self._err(400, "input must be a string or an array of items")

        issued = set()
        has_out = False
        for it in items:
            if not isinstance(it, dict):
                return self._err(400, "input items must be objects")
            t = it.get("type")
            if t == "function_call":
                issued.add(it.get("call_id"))
            elif t == "function_call_output":
                if it.get("call_id") not in issued:
                    return self._err(400, "call_id %r was never issued" % it.get("call_id"))
                has_out = True
        last_user = ""
        for it in items:
            if it.get("role") == "user":
                c = it.get("content")
                last_user = c if isinstance(c, str) else json.dumps(c)
        if req.get("instructions"):
            last_user += " " + str(req["instructions"])
        if self._too_big(json.dumps(items)):
            return self._err(413, "request too large")

        out = []
        if req.get("tools") and "list_dir" in last_user.lower() and not has_out:
            out.append({"type": "function_call", "id": "fc_1", "call_id": "call_mock_1",
                        "name": "list_dir", "arguments": json.dumps({"path": _dir_arg(last_user)})})
        else:
            text = "beta.log" if has_out else _answer(last_user + " " + json.dumps(items))
            out.append({"type": "message", "id": "msg_mock", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}]})

        if not req.get("stream"):
            return self._json(200, {"id": "resp_mock", "object": "response", "model": MODEL,
                                    "status": "completed", "output": out,
                                    "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}})

        events = [("response.created", {"type": "response.created", "response": {"id": "resp_mock"}})]
        for item in out:
            if item["type"] == "message":
                for piece in item["content"][0]["text"].split(" "):
                    events.append(("response.output_text.delta",
                                   {"type": "response.output_text.delta", "delta": piece + " "}))
            else:
                events.append(("response.output_item.added", {"type": "response.output_item.added", "item": item}))
        events.append(("response.completed", {"type": "response.completed"}))
        self._sse(events)
        self._finish()

    # -- messages ---------------------------------------------------------
    def _messages(self, req):
        if not self.headers.get("anthropic-version"):
            return self._err(400, "anthropic-version header is required")
        err = self._check_common(req)
        if err:
            return self._err(400, err)
        if "max_tokens" not in req:
            return self._err(400, "max_tokens is required")
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return self._err(400, "messages must be a non-empty array")

        issued = set()
        has_result = False
        for m in msgs:
            role = m.get("role")
            if role not in ("user", "assistant"):
                return self._err(400, "invalid role %r" % role)
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        return self._err(400, "content blocks must be objects")
                    if b.get("type") == "tool_use":
                        issued.add(b.get("id"))
                    if b.get("type") == "tool_result":
                        if b.get("tool_use_id") not in issued:
                            return self._err(400, "tool_use_id %r was never issued" % b.get("tool_use_id"))
                        has_result = True
        last_user = ""
        for m in msgs:
            c = m.get("content")
            if m.get("role") == "user" and isinstance(c, str):
                last_user = c
        if req.get("system"):
            last_user += " " + str(req["system"])
        if self._too_big(json.dumps(msgs)):
            return self._err(413, "request too large")

        content = []
        if req.get("tools") and "list_dir" in last_user.lower() and not has_result:
            content.append({"type": "tool_use", "id": "toolu_mock_1", "name": "list_dir",
                            "input": {"path": _dir_arg(last_user)}})
            stop = "tool_use"
        else:
            text = "beta.log" if has_result else _answer(last_user + " " + json.dumps(msgs))
            content.append({"type": "text", "text": text})
            stop = "end_turn"

        if not req.get("stream"):
            return self._json(200, {"id": "msg_mock", "type": "message", "role": "assistant",
                                    "model": MODEL, "content": content, "stop_reason": stop,
                                    "usage": {"input_tokens": 10, "output_tokens": 3}})

        events = [("message_start", {"type": "message_start", "message": {"id": "msg_mock", "content": []}}),
                  ("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": ""}})]
        text = content[0].get("text", "")
        for piece in text.split(" "):
            events.append(("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                   "delta": {"type": "text_delta", "text": piece + " "}}))
        events += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
                   ("message_stop", {"type": "message_stop"})]
        self._sse(events)
        self._finish()


def serve(port: int = 18099) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18099)
    a = ap.parse_args()
    srv = serve(a.port)
    print("mock server on http://127.0.0.1:%d (model %s)" % (a.port, MODEL))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass