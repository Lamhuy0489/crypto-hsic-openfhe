#!/usr/bin/env python3
"""
Static LaTeX, BibTeX, Prose-Quality & Numeric-Lock Auditor for Academic Papers
Part of the `academic-paper-edit` skill (Python 3.11+ stdlib only; zero network/GPU).
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import re
import sys
import zipfile
from pathlib import Path

EN_CLICHES = [
    "delve", "pivotal", "underscore", "underscores", "leverage", "leveraging",
    "crucial", "seamless", "seamlessly", "comprehensive", "landscape",
    "holistic", "nuanced", "tapestry", "realm", "testament", "game-changer",
    "groundbreaking", "cutting-edge", "paradigm shift", "foster", "intricate",
]

VI_CLICHES = [
    "bước nhảy vọt", "đột phá toàn diện", "toàn diện vượt trội", "hoàn hảo",
    "không thể phủ nhận", "đóng vai trò then chốt", "bức tranh tổng thể",
    "mở ra kỷ nguyên", "tuyệt đối hoàn hảo", "vô cùng quan trọng",
    "không ngừng phát triển", "thời đại 4.0",
]

UK_US_PAIRS = [
    ("optimise", "optimize"), ("optimisation", "optimization"),
    ("generalise", "generalize"), ("generalisation", "generalization"),
    ("normalise", "normalize"), ("normalisation", "normalization"),
    ("characterise", "characterize"), ("analyse", "analyze"),
    ("behaviour", "behavior"), ("colour", "color"),
    ("modelling", "modeling"), ("labelled", "labeled"),
    ("centre", "center"), ("defence", "defense"),
]


def strip_comments(tex: str) -> str:
    lines = []
    for line in tex.splitlines():
        out = []
        escaped = False
        for ch in line:
            if ch == "\\" and not escaped:
                escaped = True
                out.append(ch)
            elif ch == "%" and not escaped:
                break
            else:
                escaped = False
                out.append(ch)
        lines.append("".join(out))
    return "\n".join(lines)


def read_latex_tree(latex_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    tex_files: dict[str, str] = {}
    bib_files: dict[str, str] = {}
    for p in sorted(latex_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(latex_dir))
        if p.suffix == ".tex":
            # Exclude pure tikz figure snippets from prose stats? Keep track separately
            tex_files[rel] = p.read_text(encoding="utf-8", errors="replace")
        elif p.suffix == ".bib":
            bib_files[rel] = p.read_text(encoding="utf-8", errors="replace")
    return tex_files, bib_files


def extract_prose(tex: str) -> str:
    s = strip_comments(tex)
    # Keep body after \maketitle (preferred) or \begin{document}
    if r"\maketitle" in s:
        s = s.split(r"\maketitle", 1)[1]
    elif r"\begin{document}" in s:
        s = s.split(r"\begin{document}", 1)[1]
    if r"\end{document}" in s:
        s = s.split(r"\end{document}", 1)[0]
    # Drop tables, figures, algorithms, equations, tikz
    for env in ["table*", "table", "figure*", "figure", "algorithm", "tikzpicture",
                "equation", "equation*", "align", "align*", "gather", "gather*"]:
        s = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", " ", s, flags=re.S)
    s = re.sub(r"\$\$.*?\$\$", " ", s, flags=re.S)
    # Replace inline math with placeholder token
    s = re.sub(r"\$[^$]+\$", " MATH ", s)
    # Unwrap common formatting commands
    for _ in range(4):
        s = re.sub(r"\\(?:textbf|textit|emph|texttt|underline|text|textrm|textnormal)\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\texorpdfstring\{([^{}]*)\}\{[^{}]*\}", r"\1", s)
    # Remove citations, refs, labels, section headings
    s = re.sub(r"\\(?:cite|ref|eqref|label|bibliography|bibliographystyle|input|include|caption)\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:section|subsection|subsubsection|paragraph)\*?(?:\[[^\]]*\])?\{[^}]*\}", "\n\n", s)
    s = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", "\n", s)
    s = re.sub(r"\\item\b", "\n", s)
    s = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}~]", " ", s)
    return s


def extract_abstract(tex: str) -> str:
    s = strip_comments(tex)
    m = re.search(r"\\abstract\{", s)
    if m:
        start = m.end()
        depth = 1
        i = start
        while i < len(s) and depth > 0:
            if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
                depth += 1
            elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
                depth -= 1
            i += 1
        raw = s[start:i - 1]
    else:
        m2 = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", s, flags=re.S)
        raw = m2.group(1) if m2 else ""
    raw = re.sub(r"\$[^$]+\$", " MATH ", raw)
    for _ in range(3):
        raw = re.sub(r"\\(?:textbf|textit|emph|texttt)\{([^{}]*)\}", r"\1", raw)
    raw = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?", " ", raw)
    raw = re.sub(r"[{}~]", " ", raw)
    return " ".join(raw.split())


def extract_numeric_tokens(text: str) -> collections.Counter:
    """Extract numeric tokens (decimals, percentages, integers >=2 digits, eps/depths)."""
    s = strip_comments(text)
    # Remove comments and LaTeX sizing like 0.95\textwidth, 4.5pt, 12mm
    s = re.sub(r"\b\d+(?:\.\d+)?\s*(?:pt|mm|cm|em|ex|in|\\textwidth|\\linewidth|\\columnwidth)\b", " ", s)
    s = re.sub(r"\\label\{[^}]*\}|\\ref\{[^}]*\}|\\cite\{[^}]*\}", " ", s)
    tokens = re.findall(r"(?<![A-Za-z_])\d+(?:[.,]\d+)?%?", s)
    # Filter trivial single-digit structural counters (0,1,2,3,4,5) only if standalone? Keep all >=2 chars or decimals/pct
    kept = [t for t in tokens if len(t) >= 2 or "." in t or "%" in t]
    return collections.Counter(kept)


def check_braces_and_envs(name: str, tex: str) -> list[str]:
    errs: list[str] = []
    s = strip_comments(tex)
    # Check environments
    stack: list[tuple[str, int]] = []
    for lineno, line in enumerate(s.splitlines(), 1):
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, lineno))
            else:
                if not stack:
                    errs.append(f"{name}:{lineno}: unmatched \\end{{{env}}}")
                elif stack[-1][0] != env:
                    errs.append(f"{name}:{lineno}: \\end{{{env}}} closes \\begin{{{stack[-1][0]}}} (line {stack[-1][1]})")
                else:
                    stack.pop()
    for env, lineno in stack:
        errs.append(f"{name}:{lineno}: unclosed \\begin{{{env}}}")

    # Check curly braces (ignoring escaped \{ \})
    depth = 0
    for lineno, line in enumerate(s.splitlines(), 1):
        i = 0
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "{":
                depth += 1
            elif line[i] == "}":
                depth -= 1
                if depth < 0:
                    errs.append(f"{name}:{lineno}: unmatched closing '}}'")
                    depth = 0
            i += 1
    if depth != 0:
        errs.append(f"{name}: unbalanced curly braces (net depth={depth})")
    return errs


def compute_prose_stats(prose: str, is_vietnamese: bool = False) -> dict:
    # Split paragraphs
    paras = [p.strip() for p in re.split(r"\n\s*\n", prose) if len(p.strip().split()) >= 12]
    long_paras = []
    for idx, p in enumerate(paras, 1):
        wc = len(p.split())
        est_lines = wc / 12.5
        if est_lines > 14:
            long_paras.append((idx, wc, round(est_lines, 1), p[:85] + "..."))

    # Split sentences cleanly
    flat = " ".join(prose.split())
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ(])", flat) if len(x.strip().split()) >= 4]
    lengths = [len(s.split()) for s in sents]
    n = len(lengths)
    mean = sum(lengths) / n if n else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in lengths) / n) if n else 0.0
    cv = (sd / mean) if mean else 0.0
    short_pct = 100.0 * sum(1 for x in lengths if x <= 14) / n if n else 0.0
    very_long = [(len(s.split()), s[:95] + "...") for s in sents if len(s.split()) >= 45]

    # Sentence openers
    openers = collections.Counter()
    for s in sents:
        toks = s.split()
        if toks:
            openers[toks[0].strip("([\"'")] += 1

    # Passive heuristic
    if is_vietnamese:
        passive_pat = re.compile(r"\b(?:được|bị)\s+[a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]+", re.I)
    else:
        passive_pat = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+(?:ed|en|wn|ht|pt|lt|nt)\b", re.I)
    passive_cnt = sum(1 for s in sents if passive_pat.search(s))
    passive_pct = 100.0 * passive_cnt / n if n else 0.0

    # Orphan-prone short ending check (paragraph word count mod ~12)
    return {
        "n_sentences": n,
        "mean_words": round(mean, 2),
        "sd_words": round(sd, 2),
        "cv": round(cv, 3),
        "short_sent_pct": round(short_pct, 1),
        "passive_pct": round(passive_pct, 1),
        "top_openers": openers.most_common(6),
        "long_paras": long_paras,
        "very_long_sents": very_long[:8],
        "total_words": len(flat.split()),
        "total_chars": len(flat),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Static LaTeX, Citation, Numeric-Lock & Prose Auditor")
    ap.add_argument("--latex-dir", required=True, help="Directory containing LaTeX manuscript")
    ap.add_argument("--r2r", default="", help="Optional Response-to-Reviewers .tex/.md file")
    ap.add_argument("--spelling", choices=["uk", "us", "none"], default="none")
    ap.add_argument("--vietnamese-macro", default="", help="Flag/mode for Vietnamese manuscript (e.g. 'vi')")
    ap.add_argument("--prose-stats", action="store_true")
    ap.add_argument("--check-cliches", action="store_true")
    ap.add_argument("--compare-zip", default="", help="Compare numeric tokens & size against previous .zip")
    ap.add_argument("--no-first-person", action="store_true")
    ap.add_argument("--no-semicolons", action="store_true")
    ap.add_argument("--abstract-min", type=int, default=150)
    ap.add_argument("--abstract-max", type=int, default=250)
    ap.add_argument("--fail-on-error", action="store_true")
    args = ap.parse_args()

    ldir = Path(args.latex_dir)
    tex_files, bib_files = read_latex_tree(ldir)
    if not tex_files:
        print(f"ERROR: No .tex files found in {ldir}", file=sys.stderr)
        return 1

    hard_errors: list[str] = []
    warnings: list[str] = []

    all_labels: set[str] = set()
    all_refs: list[tuple[str, int, str]] = []
    all_cites: list[tuple[str, int, str]] = []
    bib_keys: set[str] = set()
    main_tex_str = ""

    # Parse .bib files
    for bname, btxt in bib_files.items():
        for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", btxt):
            bib_keys.add(m.group(1).strip())
        # Check duplicate doi + url=https://doi.org
        for ent in btxt.split("\n\n"):
            if "doi = {" in ent and "url = {https://doi.org/" in ent:
                km = re.search(r"@\w+\s*\{\s*([^,\s]+)", ent)
                warnings.append(f"{bname}: entry `{km.group(1) if km else '?'}` has both doi and doi.org url (may print duplicate URL in sn-mathphys-num)")

    # Scan .tex files
    for tname, ttxt in tex_files.items():
        if r"\begin{document}" in ttxt:
            main_tex_str += "\n" + ttxt
        hard_errors.extend(check_braces_and_envs(tname, ttxt))
        clean = strip_comments(ttxt)
        for lineno, line in enumerate(clean.splitlines(), 1):
            for m in re.finditer(r"\\label\{([^}]+)\}", line):
                all_labels.add(m.group(1).strip())
            for m in re.finditer(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", line):
                all_refs.append((tname, lineno, m.group(1).strip()))
            for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", line):
                for k in m.group(1).split(","):
                    if k.strip():
                        all_cites.append((tname, lineno, k.strip()))
            if re.search(r"\\todo\b|\bTODO\b|\bFIXME\b|\bXXX\b", line):
                hard_errors.append(f"{tname}:{lineno}: unresolved TODO/FIXME marker")
            if re.search(r"\*\*[^*]+\*\*|`[^`]+`", line):
                hard_errors.append(f"{tname}:{lineno}: stray Markdown syntax (** or `) in LaTeX")
            if not args.vietnamese_macro and re.search(r"[^\x00-\x7F]", line):
                warnings.append(f"{tname}:{lineno}: non-ASCII character in English mode")

    # Verify refs & cites
    for tname, lineno, rkey in all_refs:
        if rkey not in all_labels:
            hard_errors.append(f"{tname}:{lineno}: undefined \\ref{{{rkey}}}")
    cited_set = set()
    for tname, lineno, ckey in all_cites:
        cited_set.add(ckey)
        if bib_keys and ckey not in bib_keys:
            hard_errors.append(f"{tname}:{lineno}: undefined \\cite{{{ckey}}}")
    unused_bib = sorted(bib_keys - cited_set)
    if unused_bib:
        warnings.append(f"Unused .bib keys ({len(unused_bib)}): {', '.join(unused_bib[:10])}")

    # Check figure/table reference order & unreferenced labels
    referenced_labels = {r[2] for r in all_refs}
    for lbl in sorted(all_labels):
        if lbl.startswith(("fig:", "tab:", "alg:", "thm:", "prop:")) and lbl not in referenced_labels:
            warnings.append(f"Unreferenced label: \\label{{{lbl}}}")

    # Abstract audit
    abs_text = extract_abstract(main_tex_str)
    abs_words = len(abs_text.split())
    if r"\cite" in (main_tex_str.split(r"\abstract{", 1)[1].split(r"\keywords", 1)[0] if r"\abstract{" in main_tex_str and r"\keywords" in main_tex_str else ""):
        hard_errors.append("Abstract contains \\cite{} (disallowed by Springer/LNCS)")
    if not (args.abstract_min <= abs_words <= args.abstract_max):
        warnings.append(f"Abstract length = {abs_words} tokens (recommended {args.abstract_min}--{args.abstract_max})")

    # Prose extraction & checks
    is_vi = bool(args.vietnamese_macro)
    prose = extract_prose(main_tex_str)

    if args.no_first_person:
        fp_pat = r"\b(?:chúng tôi|của chúng tôi)\b" if is_vi else r"\b(?:we|our|us)\b"
        fp_hits = len(re.findall(fp_pat, prose, flags=re.I))
        if fp_hits:
            warnings.append(f"First-person pronouns found: {fp_hits}")

    if args.no_semicolons:
        sc_hits = prose.count(";")
        if sc_hits:
            warnings.append(f"Semicolons in prose: {sc_hits}")

    if args.spelling != "none" and not is_vi:
        low = prose.lower()
        for uk, us in UK_US_PAIRS:
            has_uk = bool(re.search(rf"\b{uk}\b", low))
            has_us = bool(re.search(rf"\b{us}\b", low))
            if args.spelling == "uk" and has_us:
                warnings.append(f"US spelling `{us}` found under --spelling uk")
            elif args.spelling == "us" and has_uk:
                warnings.append(f"UK spelling `{uk}` found under --spelling us")

    cliche_hits = []
    if args.check_cliches:
        low = prose.lower()
        bank = VI_CLICHES + EN_CLICHES if is_vi else EN_CLICHES
        for phrase in bank:
            cnt = len(re.findall(rf"\b{re.escape(phrase)}\b", low))
            if cnt:
                cliche_hits.append((phrase, cnt))

    # Optional R2R check
    if args.r2r and Path(args.r2r).is_file():
        rtxt = Path(args.r2r).read_text(encoding="utf-8", errors="replace")
        if re.search(r"\bTODO\b|\bTBD\b|\\todo\b", rtxt):
            hard_errors.append(f"{args.r2r}: unresolved TODO/TBD in R2R")

    # Print structured report
    print("======================================================================")
    print(f"ACADEMIC PAPER STATIC AUDIT — {ldir}")
    print("======================================================================")
    print(f"Files scanned     : {len(tex_files)} .tex, {len(bib_files)} .bib")
    print(f"Labels / Refs     : {len(all_labels)} labels, {len(all_refs)} refs")
    print(f"Citations / Bib   : {len(cited_set)} unique cited / {len(bib_keys)} bib entries")
    print(f"Abstract tokens   : {abs_words} (target {args.abstract_min}--{args.abstract_max})")
    print(f"Hard errors       : {len(hard_errors)}")
    print(f"Warnings          : {len(warnings)}")

    if hard_errors:
        print("\n--- HARD ERRORS ---")
        for e in hard_errors:
            print("  [ERR]", e)
    if warnings:
        print("\n--- WARNINGS ---")
        for w in warnings:
            print("  [WARN]", w)

    if args.prose_stats:
        st = compute_prose_stats(prose, is_vietnamese=is_vi)
        print("\n--- PROSE STATISTICS ---")
        print(f"  Total prose words   : {st['total_words']} ({st['total_chars']} chars)")
        print(f"  Sentences           : {st['n_sentences']}")
        print(f"  Words/sentence      : mean={st['mean_words']}, SD={st['sd_words']}, CV={st['cv']}")
        print(f"  Short sent (<=14w)  : {st['short_sent_pct']}%")
        print(f"  Passive heuristic   : {st['passive_pct']}%")
        print(f"  Top sentence openers: {st['top_openers']}")
        print(f"  Long paragraphs (>14L): {len(st['long_paras'])}")
        for idx, wc, el, prev in st["long_paras"]:
            print(f"    - Para #{idx} ({wc}w, ~{el}L): {prev}")
        print(f"  Very long sents (>=45w): {len(st['very_long_sents'])}")
        for wc, prev in st["very_long_sents"]:
            print(f"    - ({wc}w): {prev}")

    if args.check_cliches:
        print("\n--- CLICHE CHECK ---")
        if cliche_hits:
            for ph, c in cliche_hits:
                print(f"  [CLICHE] `{ph}` x{c}")
        else:
            print("  ZERO cliches detected!")

    if args.compare_zip:
        zpath = Path(args.compare_zip)
        if zpath.is_file():
            prev_tex = ""
            with zipfile.ZipFile(zpath) as zf:
                for zn in zf.namelist():
                    if zn.endswith(".tex") and "figures/" not in zn:
                        prev_tex += "\n" + zf.read(zn).decode("utf-8", errors="replace")
            prev_prose = extract_prose(prev_tex)
            char_diff = len(prose) - len(prev_prose)
            est_lines = char_diff / 78.0
            prev_nums = extract_numeric_tokens(prev_tex)
            curr_nums = extract_numeric_tokens(main_tex_str)
            lost = sorted((prev_nums - curr_nums).items())
            added = sorted((curr_nums - prev_nums).items())
            print("\n--- COMPARE VS PREVIOUS ZIP ---")
            print(f"  Zip baseline        : {zpath.name}")
            print(f"  Prose char delta    : {char_diff:+d} chars (~{est_lines:+.1f} lines)")
            print(f"  Numeric tokens lost : {len(lost)} -> {lost[:20]}")
            print(f"  Numeric tokens added: {len(added)} -> {added[:20]}")
        else:
            print(f"  [WARN] compare-zip not found: {zpath}")

    if args.fail_on_error and hard_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
