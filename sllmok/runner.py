"""Orchestration + reporting."""
from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Dict, List

from .cases import ALL_CASES, CASES
from .httpclient import HTTPError
from .protocols import PROTOCOLS
from .session import Session, probe_protocol
from .tools import ToolBox


def _make_sandbox() -> str:
    d = tempfile.mkdtemp(prefix="sllmok-")
    with open(os.path.join(d, "alpha.txt"), "w") as f:
        f.write("alpha\n")
    with open(os.path.join(d, "beta.log"), "w") as f:
        f.write("beta log line\n")
    with open(os.path.join(d, "notes.md"), "w") as f:
        f.write("notes\n")
    return d


def run(base_url: str, model: str, protocols: List[str], cases: List[str],
        api_key: str = "", timeout: float = 120.0, max_tokens: int = 512,
        verbose: bool = False) -> dict:
    sandbox = _make_sandbox()
    toolbox = ToolBox(sandbox)
    ctx = {"sandbox": sandbox, "max_tokens": max_tokens}
    started = time.time()
    results: List[dict] = []

    for pname in protocols:
        cls = PROTOCOLS[pname]
        proto = cls(api_key=api_key)
        supported, why = probe_protocol(base_url, proto, model, timeout=min(timeout, 30))
        session = Session(base_url, proto, model, toolbox, timeout=timeout, verbose=verbose)
        for cname in cases:
            rec = {"protocol": pname, "case": cname, "status": "FAIL",
                   "latency_ms": 0, "detail": "", "requests": 0}
            if not supported:
                rec.update(status="SKIP", detail=why)
                results.append(rec)
                continue
            t0 = time.time()
            try:
                before = session.requests
                ok, detail = CASES[cname](session, ctx)
                rec.update(status="PASS" if ok else "FAIL", detail=detail,
                           requests=session.requests - before)
            except HTTPError as e:
                rec.update(status="ERROR", detail="HTTP %d: %s" % (e.status, e.body[:200]))
            except Exception as e:  # noqa: BLE001 - report, never crash the sweep
                rec.update(status="ERROR", detail="%s: %s" % (type(e).__name__, str(e)[:200]))
            rec["latency_ms"] = int((time.time() - t0) * 1000)
            results.append(rec)

    summary = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
    for r in results:
        summary[r["status"].lower()] = summary.get(r["status"].lower(), 0) + 1

    report = {
        "tool": "sllmok",
        "url": base_url,
        "model": model,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_s": round(time.time() - started, 1),
        "sandbox": sandbox,
        "summary": summary,
        "results": results,
    }
    return report


def print_table(report: dict) -> None:
    rows = report["results"]
    w = max([len(r["protocol"]) for r in rows] + [8])
    c = max([len(r["case"]) for r in rows] + [4])
    line = "+" + "-" * (w + 2) + "+" + "-" * (c + 2) + "+--------+----------+-------+" + "-" * 60 + "+"
    print(line)
    print("| %-*s | %-*s | %-6s | %8s | %5s | %-58s |" % (w, "PROTOCOL", c, "CASE", "RESULT",
                                                         "LATENCY", "REQ", "DETAIL"))
    print(line)
    for r in rows:
        detail = (r["detail"] or "").replace("\n", " ")[:58]
        print("| %-*s | %-*s | %-6s | %7dms | %5d | %-58s |" % (
            w, r["protocol"], c, r["case"], r["status"], r["latency_ms"],
            r["requests"], detail))
    print(line)
    s = report["summary"]
    print("summary: %d pass, %d fail, %d skip, %d error  (%.1fs)" % (
        s.get("pass", 0), s.get("fail", 0), s.get("skip", 0), s.get("error", 0),
        report["duration_s"]))


def dump(report: dict, path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)