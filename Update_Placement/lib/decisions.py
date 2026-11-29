"""decisions.json: the only channel through which notebooks pass decisions to each other."""

from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Any


class MissingDecision(RuntimeError):
    pass


class Decisions:
    def __init__(self, path: str):
        self.path = path
        if os.path.exists(path):
            with open(path) as f:
                self.data = json.load(f)
        else:
            self.data = {"_log": []}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        if key not in self.data:
            raise MissingDecision(key)
        return self.data[key]

    def require(self, *keys: str) -> None:
        """Stop the notebook if an upstream decision is missing."""
        missing = [k for k in keys if k not in self.data]
        if missing:
            raise MissingDecision(f"run the upstream notebook first; missing: {missing}")

    def decide(self, key: str, value: Any, evidence: str, nb: str) -> None:
        """Record a decision with its evidence, and save immediately. The file is re-read first and only
        this key and its log entry are merged in, so decisions written meanwhile by another notebook survive."""
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.data = json.load(f)
        self.data.setdefault("_log", [])
        self.data[key] = value
        self.data["_log"].append({"nb": nb, "key": key, "value": value, "evidence": evidence,
                                  "date": _dt.datetime.now().isoformat(timespec="seconds")})
        self.save()

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2, default=str)
        os.replace(tmp, self.path)


def load(path: str) -> Decisions:
    return Decisions(path)
