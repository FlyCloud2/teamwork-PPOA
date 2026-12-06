#!/usr/bin/env python
"""Build docs/report.pdf from docs/report.md.

The converter is deliberately small: it supports exactly the Markdown constructs used by
the report (headings, paragraphs, tables, images, fenced code, ordered/unordered lists,
block quotes, horizontal rules and inline bold/italic/code/links). The HTML is printed to
PDF by a locally installed Chromium-based browser (Microsoft Edge), whose path is
discovered from the environment rather than hard-coded.

Usage:
    python scripts/build_report.py
    python scripts/build_report.py --keep-html
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MD = REPO / "docs" / "report.md"
DEFAULT_PDF = REPO / "docs" / "report.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
html { -webkit-print-color-adjust: exact; }
body { font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
       font-size: 10.6pt; line-height: 1.42; color: #111; margin: 0; }
h1 { font-size: 20pt; line-height: 1.2; margin: 0 0 10pt; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; padding-bottom: 2pt;
     border-bottom: 0.7pt solid #bbb; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p { margin: 0 0 6.5pt; text-align: justify; }
ul, ol { margin: 0 0 8pt 18pt; padding: 0; }
li { margin: 0 0 3pt; }
table { width: 100%; border-collapse: collapse; margin: 4pt 0 10pt;
        font-size: 8.8pt; page-break-inside: avoid; }
th, td { border: 0.6pt solid #888; padding: 3pt 4pt; vertical-align: top; }
th { background: #eeeeee; font-weight: bold; }
td.num, th.num { text-align: right; white-space: nowrap; }
code { font-family: "Consolas", "Courier New", monospace; font-size: 9pt;
       background: #f4f4f4; padding: 0 1.5pt; }
pre { background: #f6f6f6; border: 0.6pt solid #ddd; padding: 6pt 8pt;
      font-size: 8.6pt; line-height: 1.35; white-space: pre-wrap; margin: 4pt 0 9pt; }
pre code { background: none; padding: 0; font-size: inherit; }
img { display: block; max-width: 100%; margin: 7pt auto 3pt; }
blockquote { margin: 4pt 0 8pt 0; padding: 2pt 0 2pt 9pt; border-left: 2pt solid #bbb;
             color: #333; }
hr { border: none; border-top: 0.6pt solid #ccc; margin: 10pt 0; }
a { color: #114488; text-decoration: none; }
"""

CODE_TOKEN = "\x00CODE{}\x00"


def inline(text):
    """Escape and apply the inline constructs used by the report."""
    text = html.escape(text, quote=False)
    codes = []

    def stash(match):
        codes.append(html.escape(match.group(1), quote=False))
        return CODE_TOKEN.format(len(codes) - 1)

    text = re.sub(r"`([^`]+)`", stash, text)
    text = re.sub(r"&lt;((?:https?://)[^&]+?)&gt;", r'<a href="\1">\1</a>', text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)
    for index, code in enumerate(codes):
        text = text.replace(CODE_TOKEN.format(index), f"<code>{code}</code>")
    return text


def split_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def alignment(separator):
    out = []
    for cell in split_row(separator):
        left, right = cell.startswith(":"), cell.endswith(":")
        if left and right:
            out.append("center")
        elif right:
            out.append("right")
        elif left:
            out.append("left")
        else:
            out.append("")
    return out


def render_table(lines):
    header = split_row(lines[0])
    aligns = alignment(lines[1]) if len(lines) > 1 else []
    aligns += [""] * (len(header) - len(aligns))
    out = ["<table>", "<thead><tr>"]
    for index, cell in enumerate(header):
        cls = ' class="num"' if aligns[index] == "right" else ""
        out.append(f"<th{cls}>{inline(cell)}</th>")
    out.append("</tr></thead><tbody>")
    for line in lines[2:]:
        cells = split_row(line)
        cells += [""] * (len(header) - len(cells))
        out.append("<tr>")
        for index in range(len(header)):
            cls = ' class="num"' if aligns[index] == "right" else ""
            out.append(f"<td{cls}>{inline(cells[index])}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def render_list(items, ordered):
    tag = "ol" if ordered else "ul"
    body = "\n".join(f"<li>{inline(item)}</li>" for item in items)
    return f"<{tag}>\n{body}\n</{tag}>"


def markdown_to_html(source):
    lines = source.splitlines()
    out, index = [], 0
    paragraph = []

    def flush_paragraph():
        if paragraph:
            out.append("<p>" + inline(" ".join(part.strip() for part in paragraph)) + "</p>")
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            fence = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                fence.append(lines[index])
                index += 1
            index += 1
            code = html.escape("\n".join(fence), quote=False)
            out.append(f"<pre><code>{code}</code></pre>")
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            index += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            table = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table.append(lines[index].strip())
                index += 1
            if len(table) >= 2:
                out.append(render_table(table))
            continue

        if re.match(r"^(?:[-*]|\d+\.)\s+", stripped):
            flush_paragraph()
            ordered = bool(re.match(r"^\d+\.\s", stripped))
            items = []
            while index < len(lines):
                current = lines[index]
                if re.match(r"^(?:[-*]|\d+\.)\s+", current.strip()):
                    items.append(re.sub(r"^(?:[-*]|\d+\.)\s+", "", current.strip()))
                    index += 1
                elif items and current.startswith("  ") and current.strip():
                    items[-1] += " " + current.strip()
                    index += 1
                else:
                    break
            out.append(render_list(items, ordered))
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            quoted = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quoted.append(re.sub(r"^>\s?", "", lines[index].strip()))
                index += 1
            out.append("<blockquote><p>" + inline(" ".join(quoted)) + "</p></blockquote>")
            continue

        if stripped in ("---", "***", "___"):
            flush_paragraph()
            out.append("<hr>")
            index += 1
            continue

        if stripped.startswith("![") and "]( " not in stripped:
            match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
            if match:
                flush_paragraph()
                alt, src = match.group(1), match.group(2)
                out.append(f'<img src="{html.escape(src)}" alt="{html.escape(alt)}">')
                index += 1
                continue

        paragraph.append(line)
        index += 1

    flush_paragraph()
    return "\n".join(out)


def find_edge(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("EDGE_PATH")
    if env:
        candidates.append(Path(env))
    for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
    found = shutil.which("msedge")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit("Could not find Microsoft Edge; set EDGE_PATH or pass --edge.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--edge", help="path to msedge.exe (default: auto-detect)")
    parser.add_argument("--keep-html", action="store_true",
                        help="keep the intermediate HTML next to the PDF")
    args = parser.parse_args(argv)

    md_path = args.md.resolve()
    pdf_path = args.pdf.resolve()
    if not md_path.is_file():
        raise SystemExit(f"missing input: {md_path}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    source = md_path.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", source, re.MULTILINE)
    title = title_match.group(1) if title_match else "Report"
    body = markdown_to_html(source)
    document = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>"
    )

    # The HTML lives next to the PDF so that ../figures/... resolves unchanged.
    html_path = pdf_path.with_name("_report.html")
    html_path.write_text(document, encoding="utf-8")
    edge = find_edge(args.edge)

    base = [str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}",
            html_path.as_uri()]
    attempts = [base, base[:1] + ["--no-sandbox"] + base[1:]]
    error = None
    for attempt in attempts:
        if pdf_path.exists():
            pdf_path.unlink()
        try:
            result = subprocess.run(attempt, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            error = f"timeout: {exc}"
            continue
        time.sleep(0.5)
        if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
            if not args.keep_html:
                html_path.unlink(missing_ok=True)
            print(f"written: {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")
            return 0
        error = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
    if not args.keep_html:
        html_path.unlink(missing_ok=True)
    print(f"failed to build {pdf_path}: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
