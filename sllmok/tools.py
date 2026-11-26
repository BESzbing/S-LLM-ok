"""Local, offline tools so the tool-call tests work without internet access."""
from __future__ import annotations

import json
import os
from typing import Iterable, List


class ToolBox:
    """Executes a tiny allow-listed tool set rooted at a sandbox directory."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)

    def _resolve(self, path: str) -> str:
        p = os.path.abspath(path or self.root)
        if os.path.commonpath([p, self.root]) != self.root:
            raise ValueError("path outside sandbox: %s" % p)
        return p

    def list_dir(self, path: str = "") -> str:
        p = self._resolve(path)
        names: List[str] = sorted(os.listdir(p))
        return json.dumps({"path": p, "entries": names[:200], "count": len(names)})

    def read_file(self, path: str) -> str:
        p = self._resolve(path)
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(8192)

    def call(self, name: str, arguments: dict) -> str:
        if name == "list_dir":
            return self.list_dir(arguments.get("path", ""))
        if name == "read_file":
            return self.read_file(arguments.get("path", ""))
        return json.dumps({"error": "unknown tool: %s" % name})
