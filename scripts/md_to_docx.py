"""Convert a Markdown file to a .docx via python-docx.

Handles the subset of Markdown used in this project's results docs:
  - ATX headings (# .. ######)
  - Paragraphs
  - Bullet lists (- ...)
  - Pipe tables (| col | col |  with --- separator row)
  - Inline **bold**, `code`, and [link text](href) — link rendered as plain text
  - Horizontal rules (--- on its own line) become section breaks (skipped)

Run:
    python scripts/md_to_docx.py <input.md> <output.docx>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


# ----------------------------------------------------------------------
# Inline formatting
# ----------------------------------------------------------------------

INLINE_RE = re.compile(
    r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))"
)


def _emit_runs(paragraph, text: str) -> None:
    """Tokenise a Markdown text fragment and add runs with the right styling."""
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10)
        elif token.startswith("["):
            link_match = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if link_match:
                paragraph.add_run(link_match.group(1))
            else:
                paragraph.add_run(token)
        else:
            paragraph.add_run(token)
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


# ----------------------------------------------------------------------
# Block parsing
# ----------------------------------------------------------------------

def _is_table_separator(line: str) -> bool:
    """Detect Markdown pipe-table separator (e.g. '| --- | ---: | :---: |')."""
    if "|" not in line:
        return False
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if not cells:
        return False
    return all(re.match(r"^:?-{3,}:?$", c) for c in cells)


def _split_table_row(line: str) -> List[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _parse_blocks(lines: List[str]) -> List[Tuple[str, list]]:
    """Group lines into blocks of (kind, payload)."""
    blocks: List[Tuple[str, list]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            blocks.append(("hr", []))
            i += 1
            continue

        # Heading
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", stripped)
        if m:
            level = len(m.group(1))
            blocks.append(("heading", [level, m.group(2)]))
            i += 1
            continue

        # Pipe table — header line followed by separator
        if "|" in line and i + 1 < n and _is_table_separator(lines[i + 1]):
            header = _split_table_row(line)
            i += 2  # skip header + separator
            rows = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            blocks.append(("table", [header, rows]))
            continue

        # Bullet list
        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i] or ""):
                # strip leading bullet marker; keep nested-line continuation joined
                first = re.sub(r"^\s*[-*]\s+", "", lines[i]).rstrip()
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() \
                        and not re.match(r"^\s*[-*]\s+", lines[i]):
                    first += " " + lines[i].strip()
                    i += 1
                items.append(first)
            blocks.append(("bullet", items))
            continue

        # Paragraph (one or more non-blank lines until next blank / structural marker)
        para = [line.rstrip()]
        i += 1
        while i < n:
            nxt = lines[i]
            if not nxt.strip():
                break
            if re.match(r"^#{1,6}\s+", nxt.strip()):
                break
            if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", nxt.strip()):
                break
            if re.match(r"^\s*[-*]\s+", nxt):
                break
            if "|" in nxt and i + 1 < n and _is_table_separator(lines[i + 1]):
                break
            para.append(nxt.rstrip())
            i += 1
        blocks.append(("para", [" ".join(p.lstrip() for p in para)]))
    return blocks


# ----------------------------------------------------------------------
# Render to docx
# ----------------------------------------------------------------------

def _render(doc: Document, blocks: List[Tuple[str, list]]) -> None:
    for kind, payload in blocks:
        if kind == "hr":
            # Render as a thin separator paragraph
            p = doc.add_paragraph()
            run = p.add_run("─" * 40)
            run.font.color.rgb = None
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue

        if kind == "heading":
            level, text = payload
            doc.add_heading(text, level=min(level, 4))
            continue

        if kind == "para":
            text = payload[0]
            p = doc.add_paragraph()
            _emit_runs(p, text)
            continue

        if kind == "bullet":
            for item in payload:
                p = doc.add_paragraph(style="List Bullet")
                _emit_runs(p, item)
            continue

        if kind == "table":
            header, rows = payload
            n_cols = len(header)
            # Pad short rows
            rows = [r + [""] * (n_cols - len(r)) if len(r) < n_cols else r[:n_cols]
                    for r in rows]
            t = doc.add_table(rows=1 + len(rows), cols=n_cols)
            t.style = "Light Grid Accent 1"
            hdr = t.rows[0].cells
            for c, h in enumerate(header):
                hdr[c].text = ""
                _emit_runs(hdr[c].paragraphs[0], h)
                for run in hdr[c].paragraphs[0].runs:
                    run.bold = True
            for r_idx, row in enumerate(rows):
                cells = t.rows[1 + r_idx].cells
                for c_idx, val in enumerate(row):
                    cells[c_idx].text = ""
                    _emit_runs(cells[c_idx].paragraphs[0], val)
            continue

        raise ValueError(f"Unhandled block kind: {kind}")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def convert(md_path: Path, out_path: Path,
            title: Optional[str] = None) -> None:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    blocks = _parse_blocks(lines)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    _render(doc, blocks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Path to input .md")
    ap.add_argument("output", help="Path to output .docx")
    args = ap.parse_args()

    convert(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
