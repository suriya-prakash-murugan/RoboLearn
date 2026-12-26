"""Structured event log: one JSON line per thing that happened, easy for machines to search."""

import json
import time
from collections import Counter
from pathlib import Path


class EventLog:
    def __init__(self, path: Path | None = None) -> None:
        self.counts: Counter[str] = Counter()
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a")

    def emit(self, event: str, **fields: object) -> None:
        self.counts[event] += 1
        if self._file is not None:
            record = {"ts": round(time.time(), 3), "event": event, **fields}
            self._file.write(json.dumps(record, default=str) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
