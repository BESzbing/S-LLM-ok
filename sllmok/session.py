"""One protocol connection: request, streaming, tool execution and bookkeeping."""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

from .httpclient import HTTPError, iter_sse, request_json, request_raw
from .protocols import Protocol, ToolCall
from .tools import ToolBox


class Session:
    def __init__(self, base_url: str, protocol: Protocol, model: str,
                 toolbox: ToolBox, timeout: float = 120.0, verbose: bool = False):
        self.base_url = base_url.rstrip("/")
        self.protocol = protocol
        self.model = model
        self.toolbox = toolbox
        self.timeout = timeout
        self.verbose = verbose
        self.requests = 0
        self.last_ttft_ms: Optional[float] = None

    def _log(self, msg: str) -> None:
        if self.verbose:
            print("[sllmok] %s" % msg, flush=True)

    def url(self, path: str) -> str:
        return self.base_url + path

    def complete(self, messages: List[dict], max_tokens: int = 512,
                 tools: Optional[List[dict]] = None) -> Tuple[dict, str, List[ToolCall]]:
        payload = self.protocol.text_payload(self.model, messages, max_tokens, False, tools)
        self._log("POST %s (%d msgs, tools=%d)" % (self.protocol.path, len(messages), len(tools or [])))
        self.requests += 1
        obj = request_json(self.url(self.protocol.path), payload,
                           self.protocol.headers(), self.timeout)
        text = self.protocol.extract_text(obj)
        calls = self.protocol.extract_tool_calls(obj)
        self._log("<- %d chars, %d tool call(s)" % (len(text), len(calls)))
        return obj, text, calls

    def stream(self, messages: List[dict], max_tokens: int = 256) -> Tuple[str, int]:
        payload = self.protocol.text_payload(self.model, messages, max_tokens, True, None)
        self.requests += 1
        start = time.time()
        self.last_ttft_ms = None
        pieces: List[str] = []
        events = 0
        for event, obj in iter_sse(self.url(self.protocol.path), payload,
                                   self.protocol.headers(), self.timeout):
            events += 1
            delta = self.protocol.delta_text(event, obj)
            if delta:
                if self.last_ttft_ms is None:
                    self.last_ttft_ms = (time.time() - start) * 1000.0
                pieces.append(delta)
        return "".join(pieces), events

    # --- raw / negative-test helpers --------------------------------------
    def raw(self, payload=None, path: Optional[str] = None, headers: Optional[dict] = None,
            timeout: Optional[float] = None, method: str = "POST",
            body: Optional[bytes] = None):
        self.requests += 1
        return request_raw(self.url(path or self.protocol.path), payload,
                           headers if headers is not None else self.protocol.headers(),
                           timeout or self.timeout, method=method, body=body)

    def abort_stream(self, payload: dict) -> int:
        """Open a stream, read the first event, then drop the connection."""
        from .httpclient import _open
        self.requests += 1
        resp = _open(self.url(self.protocol.path), payload, self.protocol.headers(), self.timeout)
        seen = 0
        try:
            for _line in resp:
                seen += 1
                if seen >= 2:
                    break
        finally:
            resp.close()
        return seen

    def run_tools(self, calls: List[ToolCall]) -> List[str]:
        results = []
        for c in calls:
            self._log("tool %s(%s)" % (c.name, c.arguments))
            results.append(self.toolbox.call(c.name, c.arguments))
        return results


def probe_protocol(base_url: str, protocol: Protocol, model: str,
                   timeout: float = 20.0) -> Tuple[bool, str]:
    """Return (supported, detail) by sending one tiny completion."""
    try:
        payload = protocol.text_payload(model, [{"role": "user", "content": "hi"}], 1)
        request_json(base_url.rstrip("/") + protocol.path, payload, protocol.headers(), timeout)
        return True, "ok"
    except HTTPError as e:
        if e.status in (404, 405, 501):
            return False, "HTTP %d (endpoint not implemented)" % e.status
        return True, "HTTP %d on probe, will still try" % e.status