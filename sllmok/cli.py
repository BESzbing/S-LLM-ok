"""Command line entry point."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .cases import ALL_CASES, CASES
from .httpclient import HTTPError, request_json
from .protocols import PROTOCOLS
from .runner import dump, print_table, run


def _detect(base_url: str, api_key: str, timeout: float):
    """Return (model_id, max_model_len)."""
    last = None
    for pname in ("chat", "messages"):
        proto = PROTOCOLS[pname](api_key=api_key)
        try:
            obj = request_json(base_url.rstrip("/") + "/v1/models", None, proto.headers(), timeout)
            data = obj.get("data") or []
            if data:
                m = data[0]
                return (m.get("id") or "",
                        int(m.get("max_model_len") or m.get("context_length") or 0))
        except HTTPError as e:
            last = e
    if last:
        raise SystemExit("cannot query /v1/models (HTTP %d); pass --model explicitly" % last.status)
    raise SystemExit("no model returned by /v1/models; pass --model explicitly")


def resolve_cases(expr: str):
    out = []
    for token in [x.strip() for x in expr.split(",") if x.strip()]:
        if token == "all":
            out.extend(ALL_CASES)
        elif token == "positive":
            out.extend([n for n, m in CASES.items() if m["kind"] == "positive"])
        elif token == "negative":
            out.extend([n for n, m in CASES.items() if m["kind"] == "negative"])
        elif token in CASES:
            out.append(token)
        else:
            raise SystemExit("error: unknown case %r (use --list)" % token)
    seen, uniq = set(), []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sllmok",
        description="Protocol conformance + capability/error-handling checks for LLM services.")
    p.add_argument("--url", help="base url, e.g. http://127.0.0.1:8000")
    p.add_argument("--api-key", default="", help="bearer token / x-api-key (or SLLMOK_API_KEY)")
    p.add_argument("--model", default="", help="served model name (auto-detected from /v1/models)")
    p.add_argument("--protocols", default="chat,responses,messages",
                   help="comma separated: chat,responses,messages")
    p.add_argument("--cases", default="all",
                   help="all | positive | negative | comma separated case names")
    p.add_argument("--timeout", type=float, default=120.0, help="per-request timeout seconds")
    p.add_argument("--max-tokens", type=int, default=512, help="max tokens per completion")
    p.add_argument("--load-requests", type=int, default=48,
                   help="mixed_load: total requests per protocol (default 48)")
    p.add_argument("--load-concurrency", type=int, default=8,
                   help="mixed_load: in-flight requests (default 8)")
    p.add_argument("--bad-ratio", type=float, default=0.25,
                   help="mixed_load: share of malformed requests (default 0.25)")
    p.add_argument("--max-slowdown", type=float, default=0.0,
                   help="mixed_load: fail if p95 slows down more than this factor (0 = report only)")
    p.add_argument("--json-out", default="", help="write the full report to this path")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--list", action="store_true", help="list protocols and cases, then exit")
    p.add_argument("--version", action="version", version="sllmok " + __version__)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        print("protocols: " + ", ".join(PROTOCOLS))
        print("cases (%d):" % len(ALL_CASES))
        for name in ALL_CASES:
            m = CASES[name]
            print("  %-24s %-8s %s" % (name, m["kind"], m["desc"]))
        return 0
    if not args.url:
        print("error: --url is required (or use --list)", file=sys.stderr)
        return 2

    api_key = args.api_key or ""
    protocols = [x.strip() for x in args.protocols.split(",") if x.strip()]
    for name in protocols:
        if name not in PROTOCOLS:
            print("error: unknown protocol %r" % name, file=sys.stderr)
            return 2
    cases = resolve_cases(args.cases)

    model, ctx_len = (args.model, 0) if args.model else _detect(args.url, api_key, args.timeout)
    if args.model and not ctx_len:
        try:
            ctx_len = _detect(args.url, api_key, args.timeout)[1]
        except SystemExit:
            ctx_len = 0
    print("target: %s  model=%s  ctx=%s  protocols=%s  cases=%d" % (
        args.url, model, ctx_len or "?", ",".join(protocols), len(cases)))

    report = run(args.url, model, protocols, cases, api_key=api_key,
                 timeout=args.timeout, max_tokens=args.max_tokens, verbose=args.verbose,
                 max_model_len=ctx_len, load_requests=args.load_requests,
                 load_concurrency=args.load_concurrency, bad_ratio=args.bad_ratio,
                 max_slowdown=args.max_slowdown)
    print_table(report)

    if args.json_out:
        dump(report, args.json_out)
        print("report: %s" % args.json_out)

    bad = report["summary"].get("fail", 0) + report["summary"].get("error", 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())