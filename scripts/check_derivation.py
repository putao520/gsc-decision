#!/usr/bin/env python3
"""PRD → SPEC → TEST 派生链一致性检查（gsc-decision）。

检查项：
  A. PRD-REQ 每条至少被 1 条 SPEC REQ 的 data-groundedin 引用（漏派生=0）
  B. SPEC REQ 的 data-groundedin 指向存活 PRD-REQ（孤儿/断链=0）
  C. SPEC REQ 每条至少被 1 条 TEST 的 data-req-ref 覆盖（漏测=0）
  D. TEST 的 data-req-ref 全部指向存活 SPEC REQ（断链=0）
  E. 每条 REQ 至少 1 条 AC（data-criterion-id 以 REQ-id-AC 开头）
  F. 内部 HTML 相对链接（./NN-XXX.html#anchor）目标文件存在
  G. SPEC 00-INDEX 声明的计数与实测一致（REQ/Entity/TEST/ALGO）
退出码 0 = 全绿；1 = 存在缺口（打印明细）。
"""
import re, sys, pathlib, json

ROOT = pathlib.Path(__file__).resolve().parent.parent
PRD = ROOT / "PRD"
SPEC = ROOT / "SPEC"

def read(p):
    return p.read_text(encoding="utf-8")

def main():
    errors = []
    prd_reqs = set()
    prd_decs = set()
    for f in sorted(PRD.glob("*.html")):
        t = read(f)
        prd_reqs |= set(re.findall(r'data-prd-req="([^"]+)"', t))
        prd_decs |= set(re.findall(r'data-prd-decision="([^"]+)"', t))

    spec_reqs = {}   # id -> (file, groundedin, ac_count)
    for f in sorted(SPEC.glob("*.html")):
        t = read(f)
        for m in re.finditer(r'<section[^>]*data-req="(REQ-[^"]+)"[^>]*>(.*?)</section>', t, re.S):
            rid, body = m.group(1), m.group(2)
            g = re.search(r'data-groundedin="([^"]+)"', m.group(0))
            acs = re.findall(r'data-criterion-id="(' + re.escape(rid) + r'-AC\d+)"', body)
            if rid in spec_reqs:
                errors.append(f"[dup-req] {rid} 在多个文件定义")
            spec_reqs[rid] = (f.name, g.group(1) if g else None, len(acs))

    tests = {}
    for f in sorted(SPEC.glob("*.html")):
        t = read(f)
        for m in re.finditer(r'<section[^>]*data-test="(TEST-[^"]+)"[^>]*>', t):
            tag = m.group(0)
            tid = m.group(1)
            raw = re.findall(r'data-req-ref="([^"]+)"', tag)
            refs = []
            for chunk in raw:
                refs.extend(x for x in chunk.split() if x)
            tests[tid] = refs

    # A/B
    grounded = {g for (_, g, _) in spec_reqs.values() if g}
    for r in sorted(prd_reqs):
        if r not in grounded:
            errors.append(f"[A 漏派生] PRD {r} 无 SPEC REQ 引用")
    for rid, (fn, g, acs) in sorted(spec_reqs.items()):
        if not g:
            errors.append(f"[B 断链] {rid} 缺 data-groundedin")
        elif g not in prd_reqs and g not in prd_decs:
            errors.append(f"[B 断链] {rid} groundedin={g} 不存在于 PRD")
        if acs == 0:
            errors.append(f"[E 无AC] {rid} 无 {rid}-ACxx 条目")

    # C/D
    tested = set()
    for tid, refs in sorted(tests.items()):
        if not refs:
            errors.append(f"[D 断链] {tid} 缺 data-req-ref")
        for r in refs:
            if r not in spec_reqs:
                errors.append(f"[D 断链] {tid} 引用不存在 REQ {r}")
            tested.add(r)
    for rid in sorted(spec_reqs):
        if rid not in tested:
            errors.append(f"[C 漏测] {rid} 无 TEST 覆盖")

    # F relative links
    for f in sorted(list(PRD.glob("*.html")) + list(SPEC.glob("*.html"))):
        t = read(f)
        for href in re.findall(r'href="\./([0-9A-Z\-]+\.html)(?:#([^"]+))?"', t):
            target = f.parent / href[0]
            if not target.exists():
                errors.append(f"[F 链接] {f.name} → {href[0]} 不存在")
            elif href[1]:
                if f'id="{href[1]}"' not in read(target):
                    errors.append(f"[F 锚点] {f.name} → {href[0]}#{href[1]} 锚点不存在")

    # G index counts
    idx = read(SPEC / "00-INDEX.html")
    m = re.search(r'"stats":\{([^}]*)\}', idx)
    if m:
        stats = dict(re.findall(r'"(\w+)":(\d+)', m.group(1)))
        actual = {
            "reqs": len(spec_reqs),
            "entities": len(set(re.findall(r'data-entity="([^"]+)"', "".join(read(p) for p in SPEC.glob("*.html"))))),
            "tests": len(tests),
            "algorithms": len(set(re.findall(r'data-algorithm="([^"]+)"', "".join(read(p) for p in SPEC.glob("*.html"))))),
        }
        for k, v in actual.items():
            if k in stats and int(stats[k]) != v:
                errors.append(f"[G 索引计数] {k} 声明 {stats[k]} 实测 {v}")

    print(f"PRD-REQ: {len(prd_reqs)} | SPEC REQ: {len(spec_reqs)} | TEST: {len(tests)} | PRD-DEC: {len(prd_decs)}")
    if errors:
        print(f"FAIL: {len(errors)} 项")
        for e in errors:
            print("  -", e)
        return 1
    print("PASS: 派生链全绿（漏派生=0 孤儿=0 断链=0 漏测=0 无AC=0 链接=OK 计数=一致）")
    return 0

if __name__ == "__main__":
    sys.exit(main())
