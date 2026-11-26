"""Command line entry point."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .cases import ALL_CASES
from .httpclient import HTTPError, request_json
from .protocols import PROTOCOLS
from .runner import dump, print_table, run


def _detect_model(base_url: str, api_key: str, timeout: float) -> str:
    last = None
    for pname in ("chat", "messages"):
        proto = PROTOCOLS[pname](api_key=api_key)
        try:
            obj = request_json(base_url.rstrip("/") + "/v1/models", None, proto.headers(), timeout)
            data = obj.get("data") or []
            if data:
                return data[0].get("id") or ""
        except HTTPError as e:
            last = e
    if last:
        raise SystemExit("cannot query /v1/models (HTTP %d); pass --model explicitly" % last.status)
    raise SystemExit("no model returned by /v1/models; pass --model explicitly")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sllmok",
        description="Protocol conformance + capability checks for OpenAI/Anthropic style LLM services.")
    p.add_argument("--url", required=False, help="base url, e.g. http://127.0.0.1:8000")
    p.add_argument("--api-key", default="", help="bearer token / x-api-key (or SLLMOK_API_KEY)")
    p.add_argument("--model", default="", help="served model name (auto-detected from /v1/models)")
    p.add_argument("--protocols", default="chat,responses,messages",
                   help="comma separated: chat,responses,messages")
    p.add_argument("--cases", default=",".join(ALL_CASES),
                   help="comma separated: %s" % ",".join(ALL_CASES))
    p.add_argument("--timeout", type=float, default=120.0, help="per-request timeout seconds")
    p.add_argument("--max-tokens", type=int, default=512, help="max tokens per completion")
    p.add_argument("--json-out", default="", help="write the full report to this path")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--list", action="store_true", help="list protocols and cases, then exit")
    p.add_argument("--version", action="version", version="sllmok " + __version__)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        print("protocols: " + ", ".join(PROTOCOLS))
        print("cases:     " + ", ".join(ALL_CASES))
        return 0
    if not args.url:
        print("error: --url is required (or use --list)", file=sys.stderr)
        return 2

    api_key = args.api_key or ""
    protocols = [x.strip() for x in args.protocols.split(",") if x.strip()]
    cases = [x.strip() for x in args.cases.split(",") if x.strip()]
    for name in protocols:
        if name not in PROTOCOLS:
            print("error: unknown protocol %r" % name, file=sys.stderr)
            return 2
    for name in cases:
        if name not in ALL_CASES:
            print("error: unknown case %r" % name, file=sys.stderr)
            return 2

    model = args.model or _detect_model(args.url, api_key, args.timeout)
    print("target: %s  model=%s  protocols=%s" % (args.url, model, ",".join(protocols)))

    report = run(args.url, model, protocols, cases, api_key=api_key,
                 timeout=args.timeout, max_tokens=args.max_tokens, verbose=args.verbose)
    print_table(report)

    if args.json_out:
        dump(report, args.json_out)
        print("report: %s" % args.json_out)

    bad = report["summary"].get("fail", 0) + report["summary"].get("error", 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
