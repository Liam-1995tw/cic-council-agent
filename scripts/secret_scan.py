"""Scan a folder for secrets and personal data before committing or submitting.

Usage: python scripts/secret_scan.py [PATH ...]   (default: repository root)
Exit code 1 when anything is found.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PATTERNS = {
    "openai-style key": re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    "perplexity-style key": re.compile(r"pplx-[A-Za-z0-9]{20,}"),
    "anthropic-style key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "bearer token": re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{20,}"),
    "key assignment": re.compile(r"(API_KEY|API_SECRET|PASSPHRASE|TOKEN)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{16,}"),
    "windows user path": re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s\"']+", re.I),
    "absolute drive path": re.compile(r"\b[A-Za-z]:\\+[^\s\"'<>|]{3,}"),
    "email address": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "request id": re.compile(r"req_[A-Za-z0-9]{16,}"),
    "student id": re.compile(r"\bCWID\b|\b20\d{6}\b"),
    "cjk text": re.compile(r"[\u4e00-\u9fff]{2,}"),
}
ALLOW = re.compile(r"noreply@|example\.com|@wustl\.edu")   # wustl.edu: maintainer contact inside the public NeurIPS style file
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules"}
TEXT_EXT = {".py", ".ps1", ".sty", ".log", ".md", ".txt", ".yaml", ".yml", ".json", ".jsonl", ".csv", ".tex", ".bib", ".html", ".js", ".toml", ".cfg", ".example", ""}


def scan(root: Path) -> list[tuple[Path, int, str, str]]:
    hits = []
    for p in root.rglob("*"):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.parts) or p.suffix.lower() not in TEXT_EXT:
            continue
        if p.name == "secret_scan.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for name, rx in PATTERNS.items():
                m = rx.search(line)
                if m and not ALLOW.search(m.group(0)):
                    hits.append((p, n, name, m.group(0)[:60]))
    return hits


def main():
    roots = [Path(a) for a in sys.argv[1:]] or [Path(__file__).resolve().parents[1]]
    hits = [h for r in roots for h in scan(r)]
    for p, n, name, snippet in hits:
        print(f"{p}:{n}: {name}: {snippet}")
    print(f"{len(hits)} finding(s)")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
