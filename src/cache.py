"""Per-course JSONL cache for generated questions.

Lives at `<course>/.cache/generated_cache.jsonl`. Each line is one entry:

    {"key": [seed_id, mode, model, temperature], "value": <Question dict>}

The cache is keyed by `(seed_id, mode, model, temperature)` so swapping
models or tuning temperature invalidates the entry — the brief is
explicit that mixing cached outputs across profiles defeats the point
of having profiles.

Caching is scoped to **generated questions**: MCQ rephrase/synthesise,
SHORT variations, programming-bug snippets, rubrics. Grading results
are NEVER cached (they depend on the student's answer).

Cache misses fall back to an LLM call. The caller is responsible for
calling `cache.put()` after a successful generation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Round temperature to two decimals so 0.30000001 and 0.3 hit the same row.
_TEMP_DIGITS = 2


CacheKey = tuple[str, str, str, float]  # (seed_id, mode, model, temperature)


@dataclass
class GenerationCache:
    """JSONL-backed key→dict store, append-only on disk, dict-backed in memory."""

    path: Path
    _entries: dict[CacheKey, dict] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def for_course(cls, course_path: Path) -> "GenerationCache":
        cache_dir = course_path / ".cache"
        return cls.load(cache_dir / "generated_cache.jsonl")

    @classmethod
    def load(cls, path: Path) -> "GenerationCache":
        cache = cls(path=path)
        if not path.is_file():
            return cache
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    key = cls._tuple_key(entry["key"])
                    cache._entries[key] = entry["value"]
                except (json.JSONDecodeError, KeyError, TypeError) as e:
                    # Corrupt line — skip and continue. Cache is best-effort.
                    print(f"[cache] skipping corrupt line {line_no} in {path}: {e}")
        return cache

    # --- key helpers ----------------------------------------------------
    @staticmethod
    def _tuple_key(raw: Any) -> CacheKey:
        seed_id, mode, model, temperature = raw
        return (str(seed_id), str(mode), str(model), round(float(temperature), _TEMP_DIGITS))

    @staticmethod
    def build_key(*, seed_id: str, mode: str, model: str, temperature: float) -> CacheKey:
        return (seed_id, mode, model, round(temperature, _TEMP_DIGITS))

    # --- access ---------------------------------------------------------
    def get(self, key: CacheKey) -> dict | None:
        return self._entries.get(key)

    def put(self, key: CacheKey, value: dict) -> None:
        self._entries[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": list(key), "value": value}, ensure_ascii=False))
            f.write("\n")

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: CacheKey) -> bool:
        return key in self._entries

    def clear(self) -> None:
        """Wipe in-memory + on-disk cache. Used by `--rebuild-cache`."""
        self._entries.clear()
        if self.path.exists():
            self.path.unlink()
