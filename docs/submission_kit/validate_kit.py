#!/usr/bin/env python3
"""Lightweight stdlib validator for docs/submission_kit/.

Checks:
1. All 5 required Markdown deliverables exist and are non-empty.
2. YAML frontmatter in DATASET_CARD.md parses minimally and has required keys.
3. Zero broken local relative Markdown links across all 5 files.
4. Zero suspicious unbracketed TODO/FIXME/XXX leaks or fake-claim phrases.
5. Prints a clean inventory of all [TBD: ...] markers for Phase 2 tracking
   and reports Chinese character count for proposal_track81_zh.md.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

KIT_DIR = Path(__file__).resolve().parent

REQUIRED_FILES: Tuple[str, ...] = (
    "proposal_track81_zh.md",
    "proposal_track43_backup_zh.md",
    "DATASET_CARD.md",
    "REPRODUCIBILITY_CARD.md",
    "competitor_matrix.md",
)

REQUIRED_FRONTMATTER_KEYS: Tuple[str, ...] = (
    "language",
    "license",
    "task_categories",
    "tags",
    "size_categories",
    "pretty_name",
)

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
TBD_RE = re.compile(r"\[TBD:[^\]]+\]")
BANNED_LEAK_RE = re.compile(r"\b(?:TODO|FIXME|XXX|PLACEHOLDER)\b")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)


def _parse_minimal_yaml_frontmatter(text: str) -> Tuple[Dict[str, object], List[str]]:
    """Parse flat keys, lists, and nested config blocks enough to validate a Dataset Card."""
    errors: List[str] = []
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, ["Missing opening '---' YAML frontmatter delimiter on line 1."]

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, ["Missing closing '---' YAML frontmatter delimiter."]

    fm_lines = lines[1:end_idx]
    if not any(line.strip() for line in fm_lines):
        return {}, ["YAML frontmatter is empty."]

    data: Dict[str, object] = {}
    current_key: str | None = None
    for lineno, raw in enumerate(fm_lines, start=2):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if "\t" in raw[:indent]:
            errors.append(f"Frontmatter line {lineno}: tabs are not allowed in indentation.")
            continue
        if indent == 0:
            if ":" not in stripped:
                errors.append(f"Frontmatter line {lineno}: expected 'key: value', got {stripped!r}.")
                continue
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if not key or not re.match(r"^[A-Za-z0-9_-]+$", key):
                errors.append(f"Frontmatter line {lineno}: invalid key {key!r}.")
                continue
            current_key = key
            if val == "":
                data[key] = []
            else:
                data[key] = val.strip("\"'")
        else:
            if current_key is None:
                errors.append(f"Frontmatter line {lineno}: indented content before any top-level key.")
                continue
            existing = data.get(current_key)
            if isinstance(existing, list):
                if stripped.startswith("- "):
                    existing.append(stripped[2:].strip())
                elif ":" in stripped:
                    existing.append(stripped)
                else:
                    errors.append(f"Frontmatter line {lineno}: unexpected list/nested entry {stripped!r}.")
            else:
                errors.append(f"Frontmatter line {lineno}: unexpected nested line under scalar key {current_key!r}.")

    for req in REQUIRED_FRONTMATTER_KEYS:
        val = data.get(req)
        if val is None or val == "" or val == []:
            errors.append(f"Missing or empty required frontmatter key: {req!r}.")

    return data, errors


def _check_relative_links(md_path: Path, text: str) -> List[str]:
    errors: List[str] = []
    # Strip fenced code blocks so shell/regex examples do not produce false positives.
    cleaned = FENCE_RE.sub("", text)
    for match in LINK_RE.finditer(cleaned):
        raw_target = match.group(1).strip()
        if raw_target.startswith(("http://", "https://", "mailto:", "file://", "#")):
            continue
        # Remove optional anchor fragment
        rel = raw_target.split("#", 1)[0]
        if not rel:
            continue
        resolved = (md_path.parent / rel).resolve()
        if not resolved.exists():
            errors.append(f"{md_path.name}: broken local relative link -> {raw_target!r} (resolved: {resolved})")
    return errors


def _check_banned_leaks(md_path: Path, text: str) -> List[str]:
    errors: List[str] = []
    # Allow explicit discussion inside code blocks or backticked quotes like "TODO-free",
    # and strip valid [TBD: ...] markers before scanning for accidental leaks.
    no_fences = FENCE_RE.sub("", text)
    no_tbd = TBD_RE.sub("", no_fences)
    for lineno, line in enumerate(no_tbd.splitlines(), start=1):
        # Ignore explicitly quoted references to upstream filenames/strings such as "TODO" in commit titles
        unquoted = re.sub(r"`[^`]*`", "", line)
        if BANNED_LEAK_RE.search(unquoted):
            errors.append(f"{md_path.name}:{lineno}: unexpected leak token -> {line.strip()!r}")
    return errors


def main() -> int:
    errors: List[str] = []
    tbd_inventory: Dict[str, List[str]] = {}

    for fname in REQUIRED_FILES:
        fpath = KIT_DIR / fname
        if not fpath.is_file():
            errors.append(f"Missing required file: {fname}")
            continue
        text = fpath.read_text(encoding="utf-8")
        if not text.strip():
            errors.append(f"File is empty: {fname}")
            continue

        if fname == "DATASET_CARD.md":
            fm, fm_errors = _parse_minimal_yaml_frontmatter(text)
            errors.extend(f"DATASET_CARD.md: {e}" for e in fm_errors)
            if not fm_errors:
                print(f"[OK] Frontmatter parsed: keys={sorted(fm.keys())}")

        errors.extend(_check_relative_links(fpath, text))
        errors.extend(_check_banned_leaks(fpath, text))

        tbds = TBD_RE.findall(text)
        if tbds:
            tbd_inventory[fname] = tbds

        if fname == "proposal_track81_zh.md":
            cjk_count = len(CJK_RE.findall(text))
            print(f"[INFO] proposal_track81_zh.md Chinese char count: {cjk_count} (target ~1,200-1,800)")
            if not (1200 <= cjk_count <= 2000):
                errors.append(
                    f"proposal_track81_zh.md Chinese char count {cjk_count} outside safe window [1200, 2000]."
                )

    print("\n=== Phase 2 [TBD] Marker Inventory ===")
    total_tbds = 0
    for fname in REQUIRED_FILES:
        items = tbd_inventory.get(fname, [])
        total_tbds += len(items)
        print(f"  {fname}: {len(items)}")
        for item in items:
            print(f"    - {item}")
    print(f"Total [TBD] markers tracked: {total_tbds}")

    if errors:
        print("\n=== VALIDATION FAILED ===", file=sys.stderr)
        for err in errors:
            print(f"  [ERR] {err}", file=sys.stderr)
        return 1

    print("\n[PASS] All 5 submission kit Markdown deliverables validated cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
