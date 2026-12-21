#!/usr/bin/env python3
"""Scan the artifact tree for identity leaks.

Identity terms are discovered at run time: author, affiliation, location and
e-mail fields of the LaTeX front matter (if the manuscript sits next to the
artifact), the current account name and home directory. Generic patterns cover
e-mail addresses, personal paths, repository owner URLs, ORCID identifiers and
placeholder markers. Nothing identity-bearing is stored in this script.
"""
from __future__ import annotations

import getpass
import os
import re
from pathlib import Path

ARTIFACT_DIR = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "cache", "runs"}
BINARY_SUFFIXES = {".pyc", ".npz", ".pkl", ".png", ".pdf"}

GENERIC = [
    ("email_address", re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("personal_path", re.compile(rb"/(Users|home)/[A-Za-z0-9._-]+")),
    ("repository_owner_url", re.compile(rb"(github|gitlab|bitbucket)\.(com|org)/[A-Za-z0-9_.-]+", re.I)),
    ("orcid", re.compile(rb"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")),
    ("placeholder", re.compile(rb"\b(TO" rb"DO|FIX" rb"ME|XX" rb"X)\b")),
    ("absolute_scratch_path", re.compile(rb"/scratch/[A-Za-z0-9_./-]+")),
]


def manuscript_terms() -> list[str]:
    tex = ARTIFACT_DIR.parent / "main.tex"
    if not tex.exists():
        return []
    src = tex.read_text(errors="ignore")
    terms = []
    for macro in ("author", "institution", "email", "city", "state", "affiliation", "orcid"):
        for m in re.finditer(r"\\" + macro + r"\{([^{}]*)\}", src):
            val = m.group(1).strip()
            if len(val) >= 3:
                terms.append(val)
    for m in re.finditer(r"\\(?:thanks|acks)\{([^{}]*)\}", src):
        terms.append(m.group(1).strip())
    out = set()
    for t in terms:
        out.add(t)
        if "@" in t:
            out.add(t.split("@")[1])
            out.add(t.split("@")[0])
        for part in re.split(r"[\s,]+", t):
            if len(part) >= 4 and part[0].isupper() and part.lower() not in {"united", "states", "america"}:
                out.add(part)
    return sorted(out)


def account_terms() -> list[str]:
    terms = []
    try:
        user = getpass.getuser()
        if len(user) >= 3:
            terms.append(user)
    except Exception:
        pass
    home = os.path.expanduser("~")
    if home not in ("/", "~"):
        terms.append(home)
    return terms


def files():
    for p in ARTIFACT_DIR.rglob("*"):
        if not p.is_file() or p.suffix in BINARY_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ARTIFACT_DIR).parts):
            continue
        yield p


def main() -> None:
    terms = [(t, re.compile(re.escape(t.encode()), re.I)) for t in manuscript_terms() + account_terms()]
    issues, n = [], 0
    for path in files():
        n += 1
        data = path.read_bytes()
        rel = str(path.relative_to(ARTIFACT_DIR))
        for name, pat in GENERIC:
            if pat.search(data):
                issues.append({"file": rel, "issue": name})
        for i, (_, pat) in enumerate(terms):
            if pat.search(data):
                issues.append({"file": rel, "issue": f"identity_term_{i}"})
    status = "passed" if not issues else "failed"
    for it in issues:
        print(f"{it['file']}: {it['issue']}")
    print(f"sanitize: {status} ({n} files, {len(terms)} discovered identity terms)")
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
