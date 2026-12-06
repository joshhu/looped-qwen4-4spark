#!/usr/bin/env python3
"""把終端機輸出包成終端機樣式的 HTML，供瀏覽器截圖用。
用法: term2html.py 標題 提示列指令 輸入文字檔 輸出html"""
import html, sys, re
title, cmd, src, out = sys.argv[1:5]
text = open(src, encoding="utf-8", errors="replace").read()
text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).rstrip("\n")
page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#1e1f24;padding:24px;display:inline-block}}
.win{{background:#0d1117;border-radius:10px;box-shadow:0 8px 30px #0009;overflow:hidden;min-width:900px;max-width:1500px}}
.bar{{background:#2b2d33;padding:9px 14px;display:flex;align-items:center;gap:8px;font:13px -apple-system,"PingFang TC",sans-serif;color:#c9d1d9}}
.d{{width:12px;height:12px;border-radius:50%}}
.t{{margin-left:10px}}
pre{{margin:0;padding:16px 18px;font:13.5px/1.45 Menlo,"PingFang TC",monospace;color:#d1d7e0;white-space:pre-wrap;word-break:break-all}}
.p{{color:#7ee787}} .c{{color:#ffd580}}
</style></head><body><div class="win"><div class="bar"><span class="d" style="background:#ff5f57"></span><span class="d" style="background:#febc2e"></span><span class="d" style="background:#28c840"></span><span class="t">{html.escape(title)}</span></div>
<pre><span class="p">$</span> <span class="c">{html.escape(cmd)}</span>
{html.escape(text)}</pre></div></body></html>"""
open(out, "w", encoding="utf-8").write(page)
