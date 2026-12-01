#!/usr/bin/env python3
"""Scan the project for committed secrets (spec section 21).

Usage:  python scripts/scan_secrets.py        (exit code 1 if anything suspicious is found)

Checks: provider-key shapes, JWTs, private keys, hard-coded secret assignments, a tracked .env file,
and that .env.example holds variable names only. Lines containing SENTINEL are test canaries.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", "data", "venv", ".venv", "node_modules", "__pycache__", ".pytest_cache", "chroma"}
TEXT_SUFFIXES = {".py", ".js", ".html", ".css", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".example", ""}
PROVIDER_PATTERNS = {
    "OpenAI/Anthropic-style key": re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    "Google Vertex/AI Studio key": re.compile(r"AQ\.[0-9A-Za-z_\-]{20,}"),
    "JWT": re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    "Private key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "Supabase/Service-role style token": re.compile(r"service_role[\"']?\s*[:=]\s*[\"'][A-Za-z0-9._\-]{20,}"),
}
ASSIGNMENT = re.compile(r"""(?i)\b(api[_-]?key|secret|password|token)\b\s*[=:]\s*["'][^"'\s]{12,}["']""")


def _files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file() or (set(path.relative_to(root).parts) & SKIP_DIRS):
            continue
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            continue  # local untracked env files; git-ignore enforcement happens below
        if path.suffix in TEXT_SUFFIXES:
            yield path


def scan(root: Path) -> list[str]:
    findings: list[str] = []
    for path in _files(root):
        rel = path.relative_to(root)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        in_tests = rel.parts and rel.parts[0] in ("tests", "scripts")
        for no, line in enumerate(lines, 1):
            if "SENTINEL" in line:
                continue
            for label, pattern in PROVIDER_PATTERNS.items():
                if pattern.search(line):
                    findings.append(f"{rel}:{no}: {label}")
            if not in_tests and ASSIGNMENT.search(line):
                findings.append(f"{rel}:{no}: hard-coded secret assignment")
    if (root / ".env").exists() and not (root / ".gitignore").read_text().count(".env"):
        findings.append(".env exists but is not git-ignored")
    gitignore = (root / ".gitignore").read_text() if (root / ".gitignore").exists() else ""
    if ".env" not in gitignore.splitlines():
        findings.append(".gitignore does not ignore .env")
    example = root / ".env.example"
    if example.exists():
        for no, line in enumerate(example.read_text().splitlines(), 1):
            name, sep, rest = line.partition("=")
            if sep and re.search(r"KEY|SECRET|PASSWORD|TOKEN", name) and rest.split("#")[0].strip():
                findings.append(f".env.example:{no}: {name.strip()} must be empty")
    return findings


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    problems = scan(base)
    for p in problems:
        print("FOUND:", p)
    print("secret scan:", "FAILED" if problems else "clean (no secrets found)")
    sys.exit(1 if problems else 0)
