# -*- coding: utf-8 -*-
"""把 Markdown 报告渲染成单文件 HTML（图片内嵌 base64，可直接发出去看）。

默认渲染 REPORT.md -> docs/report_stage6.html；综述用：
    python analysis/build_report.py --src REVIEW.md --out docs/review_rsi.html --title "RSI 综述"
"""
from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "REPORT.md"
DEFAULT_OUT = ROOT / "docs" / "report_stage6.html"
DEFAULT_TITLE = "阶段 6 实验报告 · Agent Harness RSI"

CSS = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1d232b;--muted:#6b7787;--line:#e4e8ee;--accent:#2b6cb0}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:16px/1.75 "Microsoft YaHei","PingFang SC","Segoe UI",system-ui,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 22px 80px;background:var(--card);
     border-left:1px solid var(--line);border-right:1px solid var(--line)}
h1{font-size:27px;line-height:1.4;margin:0 0 18px}
h2{font-size:21px;margin:38px 0 12px;padding-left:10px;border-left:4px solid var(--accent)}
h3{font-size:17px;margin:26px 0 10px;color:#2d3a47}
p,li{font-size:15.5px}
blockquote{margin:16px 0;padding:12px 16px;background:#f0f5fb;border-left:3px solid var(--accent);
           color:#3c4a58;font-size:14.5px}
code{background:#eef2f7;padding:1px 5px;border-radius:4px;font-size:13.5px;
     font-family:Consolas,"Courier New",monospace}
pre{background:#1e2530;color:#e6edf3;padding:14px 16px;border-radius:8px;overflow-x:auto;
    font-size:13px;line-height:1.6}
pre code{background:none;color:inherit;padding:0}
table{width:100%;border-collapse:collapse;margin:14px 0;font-size:14px;background:#fff;
      border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#eef2f7;font-size:13px;color:#41505f;font-weight:600}
tr:last-child td{border-bottom:none}
img{max-width:100%;display:block;margin:16px auto;border:1px solid var(--line);border-radius:8px}
strong{color:#12324f}
hr{border:none;border-top:1px solid var(--line);margin:28px 0}
.foot{margin-top:40px;padding-top:14px;border-top:1px solid var(--line);
      color:var(--muted);font-size:13px}
@media print{body{background:#fff}main{border:none;max-width:none;padding:0}}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Markdown 报告 -> 单文件 HTML")
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--title", default=DEFAULT_TITLE)
    ap.add_argument("--foot", default="本页由 analysis/build_report.py 从 Markdown 源生成，"
                                    "未手工改数。")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    text = src.read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        alt, rel = m.group(1), m.group(2)
        p = ROOT / rel
        if not p.exists():
            print("[警告] 图片缺失:", rel)
            return m.group(0)
        b64 = base64.b64encode(p.read_bytes()).decode()
        return "![%s](data:image/png;base64,%s)" % (alt, b64)

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", repl, text)
    md = MarkdownIt("commonmark").enable(["table", "strikethrough"])
    body = md.render(text)
    html = ("<!DOCTYPE html>\n<html lang=\"zh-CN\"><head><meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>%s</title>\n<style>%s</style></head>\n"
            "<body><main>%s<div class=\"foot\">%s</div></main></body></html>\n"
            % (args.title, CSS, body, args.foot))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("WROTE", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out,
          len(html), "chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
