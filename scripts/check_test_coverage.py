#!/usr/bin/env python3
"""Validate scripts/test_coverage_map.json against SPEC test IDs and real Rust tests."""
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "SPEC" / "11-TESTING.html"
MAP = ROOT / "scripts" / "test_coverage_map.json"


class TestIdParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "data-test" in d:
            self.ids.append(d["data-test"])


def spec_test_ids():
    p = TestIdParser()
    p.feed(SPEC.read_text(encoding="utf-8"))
    return p.ids


def strip_rust(text):
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            j = n if j == -1 else j
            out.append(" " * (j - i))
            i = j
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth:
                if text[j:j + 2] == "/*":
                    depth += 1
                    j += 2
                elif text[j:j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            out.append(" " * (j - i))
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    break
                j += 1
            out.append(" " * (min(j + 1, n) - i))
            i = j + 1
            continue
        if c == "r" and i + 1 < n and text[i + 1] == "#":
            k = i + 2
            while k < n and text[k] == "#":
                k += 1
            if k < n and text[k] == '"':
                term = '"' + "#" * (k - (i + 2))
                j = text.find(term, k + 1)
                j = n if j == -1 else j
                out.append(" " * (j + len(term) - i))
                i = j + len(term)
                continue
        out.append(c)
        i += 1
    return "".join(out)


def rust_fns(path):
    cleaned = strip_rust(path.read_text(encoding="utf-8"))
    names = set()
    i = 0
    n = len(cleaned)
    while i < n:
        if cleaned[i] == "#" and i + 1 < n and cleaned[i + 1] == "[":
            depth = 1
            j = i + 2
            while j < n and depth:
                if cleaned[j] == "[":
                    depth += 1
                elif cleaned[j] == "]":
                    depth -= 1
                j += 1
            attr = cleaned[i + 2:j - 1].strip()
            head = attr.split("(")[0].strip()
            if head in ("test", "tokio::test"):
                k = j
                while k < n and cleaned[k].isspace():
                    k += 1
                changed = True
                while changed:
                    changed = False
                    for mod in ("pub", "async", "const", "unsafe", "extern"):
                        if cleaned.startswith(mod, k):
                            L = len(mod)
                            if k + L == n or not (cleaned[k + L].isalnum() or cleaned[k + L] == "_"):
                                k += L
                                while k < n and cleaned[k].isspace():
                                    k += 1
                                changed = True
                                break
                if cleaned.startswith("fn", k) and (k + 2 == n or not (cleaned[k + 2].isalnum() or cleaned[k + 2] == "_")):
                    k += 2
                    while k < n and cleaned[k].isspace():
                        k += 1
                start = k
                while k < n and (cleaned[k].isalnum() or cleaned[k] == "_"):
                    k += 1
                if k > start:
                    names.add(cleaned[start:k])
            i = j
            continue
        i += 1
    return names


def main():
    errors = []
    ids = spec_test_ids()
    if not MAP.exists():
        print("MISSING map file")
        return 1
    try:
        data = json.loads(MAP.read_text(encoding="utf-8"))
    except Exception as e:
        print("JSON parse error:", e)
        return 1
    if not isinstance(data, dict):
        errors.append("top-level must be object")
        print("\n".join(errors))
        return 1
    if data.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    tests = data.get("tests")
    if not isinstance(tests, dict):
        errors.append("'tests' must be object")
        print("\n".join(errors))
        return 1
    idset = set(ids)
    mapped_keys = set(tests.keys())
    missing = idset - mapped_keys
    unknown = mapped_keys - idset
    if missing:
        errors.append("UNCOVERED TEST ids: " + ", ".join(sorted(missing)))
    if unknown:
        errors.append("UNKNOWN TEST ids: " + ", ".join(sorted(unknown)))
    fn_cache = {}
    for tid, entries in tests.items():
        if not isinstance(entries, list) or not entries:
            errors.append(f"{tid}: empty or non-list mapping")
            continue
        seen = set()
        for e in entries:
            if not isinstance(e, str) or "::" not in e:
                errors.append(f"{tid}: bad entry {e!r}")
                continue
            if e in seen:
                errors.append(f"{tid}: duplicate entry {e}")
            seen.add(e)
            pathpart, fn = e.rsplit("::", 1)
            fpath = ROOT / pathpart
            if not fpath.exists():
                errors.append(f"{tid}: file not found {pathpart}")
                continue
            if pathpart not in fn_cache:
                fn_cache[pathpart] = rust_fns(fpath)
            if fn not in fn_cache[pathpart]:
                errors.append(f"{tid}: function {fn} not found in {pathpart}")
    if errors:
        print("FAIL:")
        for e in errors:
            print("  - " + e)
        return 1
    total = sum(len(v) for v in tests.values())
    print(f"{len(ids)}/{len(ids)} TEST covered ({total} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())