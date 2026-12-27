"""把 report.md 渲染为 report.pdf（Markdown + WeasyPrint）。

PDF 依赖为可选：未安装 markdown/weasyprint 时跳过并打印提示，
Markdown 报告仍可直接提交。
"""
from config import ROOT

CSS = """
@page { size: A4; margin: 1.6cm 1.6cm;
        @bottom-center { content: counter(page) " / " counter(pages);
                         font-size: 8.5pt; color: #888; } }
body { font-family: "Noto Sans CJK SC", "Noto Serif CJK SC", sans-serif;
       font-size: 10.3pt; line-height: 1.58; color: #222; }
p { margin: 0.45em 0; }
h1 { font-size: 15.5pt; line-height: 1.35; border-bottom: 2px solid #4C72B0;
     padding-bottom: 6px; margin: 0 0 0.5em 0; }
h2 { font-size: 12pt; color: #2c4a73; margin: 0.95em 0 0.35em 0;
     page-break-after: avoid; }
h3 { font-size: 10.5pt; margin: 0.7em 0 0.25em 0; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 0.55em 0;
        font-size: 8.8pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 5px; text-align: left; }
th { background: #eef2f8; }
img { max-width: 100%; }
code { font-family: monospace; font-size: 9pt; background: #f2f2f2;
       padding: 0 3px; word-break: break-all; }
pre { background: #f6f6f6; padding: 10px; overflow-x: auto; }
pre code { background: none; }
blockquote { border-left: 3px solid #DD8452; margin-left: 0;
             padding-left: 12px; color: #555; }
"""


def generate_pdf():
    try:
        import markdown
        from weasyprint import HTML
    except ImportError as exc:
        print(f"  [跳过 PDF] 缺少依赖 {exc}，可 pip install markdown weasyprint 后重试")
        return None
    md_text = (ROOT / "report.md").read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text, extensions=["tables", "fenced_code"]
    )
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head>" \
           f"<body>{html_body}</body></html>"
    out = ROOT / "report.pdf"
    HTML(string=html, base_url=str(ROOT)).write_pdf(out)
    return out
