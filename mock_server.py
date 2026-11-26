#!/usr/bin/env python3
"""A deterministic mock that speaks chat / responses / messages, incl. SSE + tool calls.

Used by the unit tests and for demos without a GPU:

    python mock_server.py --port 18099
    sllmok --url http://127.0.0.1:18099 --json-out /tmp/report.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "mock-1"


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
        self._json(404, {"error": "not found"})

    # -- protocol handlers ------------------------------------------------
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        if self.path.startswith("/v1/chat/completions"):
            return self._chat(req)
        if self.path.startswith("/v1/responses"):
            return self._responses(req)
        if self.path.startswith("/v1/messages"):
            return self._messages(req)
        self._json(404, {"error": "not found"})

    def _chat(self, req):
        msgs = req.get("messages") or []
        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        last_user = ""
        for m in msgs:
            if m.get("role") == "user":
                last_user = m.get("content") or ""
        tools = req.get("tools") or []

        if tools and "list_dir" in json.dumps(tools) and "list_dir" in last_user.lower() and not has_tool_result:
            call = {"id": "call_mock_1", "type": "function",
                    "function": {"name": "list_dir", "arguments": json.dumps({"path": _dir_arg(last_user)})}}
            msg = {"role": "assistant", "content": "", "tool_calls": [call]}
            reply = "beta.log" if has_tool_result else ""
        elif has_tool_result:
            msg = {"role": "assistant", "content": "beta.log"}
            reply = "beta.log"
        else:
            reply = _answer(last_user + " " + json.dumps(msgs))
            msg = {"role": "assistant", "content": reply}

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

    def _responses(self, req):
        inp = req.get("input")
        if isinstance(inp, str):
            items = [{"role": "user", "content": inp}]
        else:
            items = inp or []
        last_user = ""
        has_out = False
        for it in items:
            if it.get("type") == "function_call_output":
                has_out = True
            elif it.get("role") == "user":
                last_user = it.get("content") if isinstance(it.get("content"), str) else str(it.get("content"))

        if req.get("instructions"):
            last_user += " " + str(req["instructions"])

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

    def _messages(self, req):
        msgs = req.get("messages") or []
        last_user = ""
        has_result = False
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        has_result = True
            if m.get("role") == "user" and isinstance(c, str):
                last_user = c
        if req.get("system"):
            last_user += " " + str(req["system"])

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
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return srv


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