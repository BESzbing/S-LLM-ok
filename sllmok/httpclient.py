"""Minimal stdlib HTTP client with SSE support (no third-party deps)."""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Dict, Iterator, List, Optional, Tuple


class HTTPError(Exception):
    def __init__(self, status: int, body: str, url: str):
        self.status = status
        self.body = body
        self.url = url
        super().__init__("%s -> HTTP %s: %s" % (url, status, body[:400]))


def _open(url: str, payload: Optional[dict], headers: Dict[str, str], timeout: float):
    data = None
    hdrs = dict(headers)
    hdrs.setdefault("Content-Type", "application/json")
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data else "GET")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise HTTPError(e.code, body, url)
    except socket.timeout:
        raise HTTPError(0, "timeout after %.0fs" % timeout, url)


def request_json(url: str, payload: Optional[dict], headers: Dict[str, str] = None,
                 timeout: float = 120.0) -> dict:
    resp = _open(url, payload, headers or {}, timeout)
    raw = resp.read().decode("utf-8", "replace")
    try:
        return json.loads(raw)
    except ValueError:
        raise HTTPError(resp.status, raw, url)


def request_raw(url: str, payload, headers: Dict[str, str] = None,
                timeout: float = 60.0, method: str = "POST",
                body: Optional[bytes] = None) -> Tuple[int, str, Dict[str, str]]:
    """Like request_json but never raises on HTTP status: returns (status, text, headers)."""
    data = body
    hdrs = dict(headers or {})
    if data is None and payload is not None:
        hdrs.setdefault("Content-Type", "application/json")
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        return resp.status, resp.read().decode("utf-8", "replace"), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), dict(e.headers)
    except socket.timeout:
        return 0, "timeout after %.0fs" % timeout, {}
    except urllib.error.URLError as e:
        return 0, "connection error: %s" % e, {}


def request_text(url: str, headers: Dict[str, str] = None, timeout: float = 30.0) -> str:
    resp = _open(url, None, headers or {}, timeout)
    return resp.read().decode("utf-8", "replace")


def iter_sse(url: str, payload: dict, headers: Dict[str, str] = None,
             timeout: float = 120.0) -> Iterator[Tuple[str, dict]]:
    """Yield (event_name, parsed_data) pairs; stops at [DONE]."""
    resp = _open(url, payload, headers or {}, timeout)
    event = ""
    for raw_line in resp:
        line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            event = ""
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        yield (obj.get("type") or event), obj