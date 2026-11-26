"""Concurrent mixed-load test: valid traffic plus a share of malformed requests.

Purpose: catch the failure mode that per-request tests miss -- one bad request
(or a burst of them) taking the service down, wedging a worker, or pushing the
tail latency of healthy traffic through the roof.
"""
from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Tuple

from .httpclient import request_raw

PONG_PROMPT = "Reply with exactly one word: PONG. No other text."


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return s[idx]


def _bad_builders(protocol, model: str, tools_url: str) -> List[Callable]:
    """Each builder returns (path, payload, headers, body) for one malformed request."""

    def broken_json():
        return (protocol.path, None, protocol.headers(), b'{"messages": [')

    def empty_body():
        return (protocol.path, None, protocol.headers(), b"")

    def empty_messages():
        return (protocol.path, protocol.text_payload(model, [], 16), protocol.headers(), None)

    def bad_role():
        return (protocol.path, protocol.text_payload(model, [{"role": "wizard", "content": "x"}], 16),
                protocol.headers(), None)

    def negative_tokens():
        return (protocol.path, protocol.text_payload(model, [{"role": "user", "content": "x"}], -3),
                protocol.headers(), None)

    def unknown_model():
        return (protocol.path, protocol.text_payload("__sllmok_load_missing__",
                                                     [{"role": "user", "content": "x"}], 16),
                protocol.headers(), None)

    def bad_tools():
        return (protocol.path, protocol.text_payload(
            model, [{"role": "user", "content": "x"}], 16,
            tools=[{"name": "broken", "description": "d", "parameters": "nope"}],
        ), protocol.headers(), None)

    def unknown_path():
        return ("/v1/sllmok-load-nope", {"model": model}, protocol.headers(), None)

    return [broken_json, empty_body, empty_messages, bad_role, negative_tokens,
            unknown_model, bad_tools, unknown_path]


def _one(url: str, spec: Tuple[str, dict, dict, bytes], timeout: float) -> Tuple[int, float, str]:
    path, payload, headers, body = spec
    t0 = time.time()
    status, text, _ = request_raw(url.rstrip("/") + path, payload, headers, timeout, body=body)
    return status, (time.time() - t0) * 1000.0, text[:200]


def run_mixed(base_url: str, protocol, model: str, api_key: str = "",
              requests_total: int = 48, concurrency: int = 8, bad_ratio: float = 0.25,
              max_tokens: int = 32, timeout: float = 120.0, seed: int = 7) -> dict:
    rng = random.Random(seed)
    n_bad = max(1, int(round(requests_total * bad_ratio))) if bad_ratio > 0 else 0
    n_good = max(1, requests_total - n_bad)

    good_payload = protocol.text_payload(
        model, [{"role": "user", "content": PONG_PROMPT}], max_tokens)
    good_payload["stream"] = False
    good_spec = (protocol.path, good_payload, protocol.headers(), None)
    bad_specs = [b() for b in _bad_builders(protocol, model, base_url)]

    # baseline: healthy traffic alone, same concurrency
    base_lat: List[float] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for status, lat, _ in pool.map(lambda _: _one(base_url, good_spec, timeout), range(n_good)):
            if 200 <= status < 300:
                base_lat.append(lat)

    tasks = [("good", good_spec)] * n_good + [("bad", rng.choice(bad_specs))] * n_bad
    rng.shuffle(tasks)

    ok2xx = reject4xx = err5xx = transport = 0
    good_lat: List[float] = []
    bad_codes: Dict[str, int] = {}
    lock = threading.Lock()

    def worker(task):
        nonlocal ok2xx, reject4xx, err5xx, transport
        kind, spec = task
        status, lat, body = _one(base_url, spec, timeout)
        with lock:
            if status == 0:
                transport += 1
            elif status >= 500:
                err5xx += 1
                bad_codes["5xx:%d" % status] = bad_codes.get("5xx:%d" % status, 0) + 1
            elif 200 <= status < 300:
                ok2xx += 1
                if kind == "good":
                    good_lat.append(lat)
            else:
                reject4xx += 1
                bad_codes[str(status)] = bad_codes.get(str(status), 0) + 1

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(worker, tasks))
    wall = time.time() - t0

    # post-check: is the service still healthy after the burst?
    status, _, _ = _one(base_url, good_spec, timeout)
    healthy_after = 200 <= status < 300

    base_p95 = _p95(base_lat)
    mixed_p95 = _p95(good_lat)
    slowdown = (mixed_p95 / base_p95) if base_p95 > 0 else 0.0
    lenient = max(0, ok2xx - n_good)

    ok = (err5xx == 0 and transport == 0 and healthy_after and ok2xx >= n_good)
    detail = ("%d req @ c=%d (%.0f%% bad): ok=%d reject=%d 5xx=%d transport=%d "
              "lenient=%d p95 %.0f->%.0fms x%.2f rps=%.1f health=%s" % (
                  requests_total, concurrency, bad_ratio * 100, ok2xx, reject4xx,
                  err5xx, transport, lenient, base_p95, mixed_p95, slowdown,
                  requests_total / wall if wall else 0, "ok" if healthy_after else "DOWN"))
    return {
        "ok": ok,
        "detail": detail,
        "total": requests_total,
        "concurrency": concurrency,
        "bad_ratio": bad_ratio,
        "good_requests": n_good,
        "bad_requests": n_bad,
        "ok_2xx": ok2xx,
        "reject_4xx": reject4xx,
        "error_5xx": err5xx,
        "transport_errors": transport,
        "lenient_2xx": lenient,
        "status_codes": bad_codes,
        "baseline_p95_ms": round(base_p95, 1),
        "mixed_p95_ms": round(mixed_p95, 1),
        "slowdown": round(slowdown, 2),
        "wall_s": round(wall, 2),
        "healthy_after": healthy_after,
    }