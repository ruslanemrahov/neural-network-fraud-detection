"""Render the Markdown technical report to a styled PDF.

Uses `markdown` -> HTML -> `weasyprint` -> PDF, so figures referenced relative to
reports/ are embedded. Produces reports/technical_report.pdf.

Run:  python -m reports.build_report_pdf
"""
from __future__ import annotations

from pathlib import Path

import markdown
from weasyprint import HTML

HERE = Path(__file__).resolve().parent
SRC = HERE / "technical_report.md"
OUT = HERE / "technical_report.pdf"

CSS = """
@page { size: A4; margin: 2cm 2cm; @bottom-center { content: counter(page) " / " counter(pages); font-size: 9px; color: #888; } }
* { font-family: 'DejaVu Sans', 'Helvetica', sans-serif; }
body { font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 20pt; color: #0b3d5c; border-bottom: 3px solid #0b3d5c; padding-bottom: 4px; }
h2 { font-size: 14pt; color: #0b3d5c; margin-top: 18px; border-bottom: 1px solid #ccc; padding-bottom: 2px; }
h3 { font-size: 11.5pt; color: #11557a; }
code { background: #f2f4f6; padding: 1px 4px; border-radius: 3px; font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; }
pre { background: #f2f4f6; padding: 8px; border-radius: 5px; overflow-x: auto; font-size: 8.5pt; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.5pt; }
th, td { border: 1px solid #cfcfcf; padding: 5px 8px; text-align: left; }
th { background: #0b3d5c; color: white; }
tr:nth-child(even) { background: #f6f8fa; }
img { max-width: 100%; margin: 8px 0; }
blockquote { border-left: 4px solid #0b3d5c; margin: 8px 0; padding: 4px 12px; color: #444; background: #f6f8fa; }
a { color: #11557a; text-decoration: none; }
"""


def main() -> None:
    md_text = SRC.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"
    HTML(string=html, base_url=str(HERE)).write_pdf(OUT)
    print(f"[pdf] wrote {OUT}")


if __name__ == "__main__":
    main()
