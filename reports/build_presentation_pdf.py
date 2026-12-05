"""Render the Azerbaijani presentation speaker-script Markdown to a styled PDF.

Markdown -> HTML (python-markdown) -> PDF (weasyprint). DejaVu Sans covers the
full Azerbaijani alphabet (ə ş ç ğ ü ö ı), so the script renders cleanly.

Produces reports/presentation_script.pdf.

Run:  python -m reports.build_presentation_pdf
"""
from __future__ import annotations

from pathlib import Path

import markdown
from weasyprint import HTML

HERE = Path(__file__).resolve().parent
SRC = HERE / "presentation_script.md"
OUT = HERE / "presentation_script.pdf"

CSS = """
@page { size: A4; margin: 2cm 2cm 1.6cm 2cm;
        @bottom-center { content: counter(page) " / " counter(pages); font-size: 9px; color: #888; } }
* { font-family: 'DejaVu Sans', 'Helvetica', sans-serif; }
body { font-size: 11pt; line-height: 1.5; color: #1a1a1a; }
h1 { font-size: 21pt; color: #0b3d5c; border-bottom: 3px solid #0b3d5c; padding-bottom: 5px; }
h2 { font-size: 15pt; color: #7a1f1f; margin-top: 22px; border-bottom: 1px solid #ddd; padding-bottom: 3px; }
h3 { font-size: 12pt; color: #11557a; margin-top: 14px; }
/* speaker section headers (## N. NAME) get a tinted band */
h2 { background: #f3f6f9; padding: 6px 10px; border-left: 5px solid #0b3d5c; border-bottom: none; }
em { color: #555; }
strong { color: #0b3d5c; }
code { background: #eef2f5; padding: 1px 5px; border-radius: 3px; font-family: 'DejaVu Sans Mono', monospace; font-size: 9.5pt; color: #7a1f1f; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 10.5pt; }
th, td { border: 1px solid #cfcfcf; padding: 6px 9px; text-align: left; }
th { background: #0b3d5c; color: white; }
tr:nth-child(even) { background: #f6f8fa; }
blockquote { border-left: 4px solid #c9962b; margin: 10px 0; padding: 8px 14px; color: #555; background: #fdf8ec; }
hr { border: none; border-top: 1px solid #ddd; margin: 18px 0; }
"""


def main() -> None:
    md_text = SRC.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    html = (
        "<html><head><meta charset='utf-8'><style>"
        + CSS
        + "</style></head><body>"
        + html_body
        + "</body></html>"
    )
    HTML(string=html, base_url=str(HERE)).write_pdf(OUT)
    print(f"[pdf] wrote {OUT}")


if __name__ == "__main__":
    main()
