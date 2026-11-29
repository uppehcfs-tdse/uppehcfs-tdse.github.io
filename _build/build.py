#!/usr/bin/env python3
"""
@file    build.py
@brief   Static site generator of the UPPEHCFs-TDSE website (standard library + Pygments only).

@details The pages are HTML fragments in ../_src/ (docs/*.html, tutorials/*.html, source.html). The first line of a
         fragment is a metadata comment:

             <!--meta title="ImperiumX" kicker="Codes" subtitle="…" math="1" -->

         The script wraps every fragment in the common layout (sidebar, top bar, breadcrumbs, previous / next links,
         footer), highlights the code blocks <pre data-lang="bash">…</pre> with Pygments (the code is written raw in
         the fragment) and writes ../docs/<name>.html, ../tutorials/<name>.html and ../source.html. The landing page
         ../index.html is written by hand. The navigation is the list NAV below.

         Usage:  cd SiteWeb/_build && python3 build.py

@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
"""
import html
import os
import re

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_src")
COPY = "© 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved."
SITE = "UPPEHCFs-TDSE"
AUTHOR_URL = "https://amadou38.github.io"

# (area, group, slug, icon, title in the navigation)
NAV = [
    ("docs", "Getting started", "index", "🧭", "Overview"),
    ("docs", "Getting started", "installation", "📦", "Installation"),
    ("docs", "Getting started", "quickstart", "⚡", "Quick start"),
    ("docs", "The codes", "imperiumx", "🌈", "ImperiumX"),
    ("docs", "The codes", "newtdse", "⚛️", "NewTDSE"),
    ("docs", "The codes", "uppe_tdse", "🔗", "UPPE_TDSE"),
    ("docs", "The codes", "interface", "🖥️", "Interface"),
    ("docs", "Reference", "physics", "📐", "Physical model"),
    ("docs", "Reference", "convergence", "📏", "Step control (intB, swc)"),
    ("docs", "Reference", "inputs", "📝", "Input files"),
    ("docs", "Reference", "outputs", "🗂️", "Output files"),
    ("docs", "Reference", "benchmarks", "⏱️", "Benchmarks"),
    ("docs", "Reference", "parallel", "🧵", "Parallel runs"),
    ("docs", "Reference", "troubleshooting", "🩺", "Troubleshooting"),
    ("docs", "Developers", "developers", "🛠️", "Architecture & build"),
    ("docs", "Developers", "validation", "✅", "Checking a change"),
    ("tutorials", "Tutorials", "index", "🎓", "All tutorials"),
    ("tutorials", "Tutorials", "t1_soliton", "1", "Soliton in helium (ImperiumX)"),
    ("tutorials", "Tutorials", "t2_hhg", "2", "High harmonics (NewTDSE)"),
    ("tutorials", "Tutorials", "t3_tise", "3", "Atomic states (TISE)"),
    ("tutorials", "Tutorials", "t4_runuppe", "4", "Fast scans with runUPPE"),
    ("tutorials", "Tutorials", "t5_abinitio", "5", "Ab initio coupled run"),
    ("tutorials", "Tutorials", "t6_interface", "6", "A tour of the Interface"),
    ("tutorials", "Tutorials", "t7_cluster", "7", "Running on a cluster"),
]
AREA_TITLE = {"docs": "Documentation", "tutorials": "Tutorials", "root": "Source repository"}

ICONS = {
    "sun": '<svg class="i-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
    "moon": '<svg class="i-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
    "menu": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M4 12h16M4 17h16"/></svg>',
}

HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {site}</title>
<meta name="description" content="{desc}">
<meta name="author" content="Amadou DIALLO">
<link rel="icon" href="{p}assets/img/mark.svg" type="image/svg+xml">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Ubuntu:wght@400;500;700&family=Noto+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="{p}assets/css/site.css">
<link rel="stylesheet" href="{p}assets/css/code.css">
{math}<script src="{p}assets/js/site.js"></script>
</head>
"""
MATH = """<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'\\\\(',right:'\\\\)',display:false}],macros:{'\\\\mathbfcal':'\\\\boldsymbol{\\\\mathcal{#1}}'}});"></script>
"""


def meta_of(text):
    m = re.match(r"\s*<!--meta(.*?)-->", text, re.S)
    meta = dict(re.findall(r'(\w+)="(.*?)"', m.group(1), re.S)) if m else {}
    return meta, (text[m.end():] if m else text)


def highlight_code(body):
    def rep(m):
        lang, code = m.group(1), html.unescape(m.group(2)).strip("\n")
        try:
            lexer = get_lexer_by_name(lang)
        except ClassNotFound:
            lexer = get_lexer_by_name("text")
        out = highlight(code, lexer, HtmlFormatter(nowrap=True))
        return f'<pre data-lang="{lang}"><code class="hl">{out}</code></pre>'
    return re.sub(r'<pre data-lang="([\w+-]+)">(.*?)</pre>', rep, body, flags=re.S)


def wrap_tables(body):
    return re.sub(r"(<table.*?</table>)", r'<div class="table-wrap glass">\1</div>', body, flags=re.S)


def sidebar(area, slug, p):
    groups, out = {}, []
    for a, g, s, ic, t in NAV:
        if a == area:
            groups.setdefault(g, []).append((s, ic, t))
    for g, items in groups.items():
        out.append(f'<div class="nav-title">{g}</div>')
        for s, ic, t in items:
            href = f"{p}{area}/{s}.html"
            cls = ' class="active"' if s == slug else ""
            out.append(f'<a href="{href}"{cls}><span class="ix">{ic}</span>{t}</a>')
    other = "tutorials" if area == "docs" else "docs"
    out.append('<div class="nav-title">Elsewhere</div>')
    out.append(f'<a href="{p}{other}/index.html"><span class="ix">{"🎓" if other == "tutorials" else "📚"}</span>{AREA_TITLE[other]}</a>')
    out.append(f'<a href="{p}source.html"><span class="ix">🔒</span>Source code (upon request)</a>')
    out.append(f'<a href="{p}index.html"><span class="ix">🏠</span>Home page</a>')
    return f"""<aside class="sidebar glass">
  <a class="brand" href="{p}index.html"><img src="{p}assets/img/mark.svg" alt=""><span><b>{SITE}</b><small>UPPE for gas-filled hollow-core fibers, coupled to the TDSE</small></span></a>
  <nav class="side-nav">{"".join(out)}</nav>
  <div class="side-foot">Amadou DIALLO · CELIA<br>Supervisors: F. Catoire, D. Descamps</div>
</aside>"""


def topbar(area, p):
    def tab(a, href, label, opt=""):
        cls = "tab-link" + (" active" if a == area else "") + (" opt" if opt else "")
        return f'<a class="{cls}" href="{href}">{label}</a>'
    return f"""<header class="topbar glass">
  <div class="top-left" style="display:flex;align-items:center;gap:8px">
    <button class="top-icon menu-btn" id="menu-btn" aria-label="Menu">{ICONS["menu"]}</button>
    <nav class="tabs glass-inner">{tab("home", p + "index.html", "Home", "opt")}{tab("docs", p + "docs/index.html", "Documentation")}{tab("tutorials", p + "tutorials/index.html", "Tutorials")}{tab("root", p + "source.html", "Source", "opt")}</nav>
  </div>
  <div class="top-right">
    <a class="top-btn" href="{AUTHOR_URL}" target="_blank" rel="noopener">👤 <span>Author</span></a>
    <button class="top-icon" id="theme-toggle" aria-label="Light / dark theme">{ICONS["moon"]}{ICONS["sun"]}</button>
  </div>
</header>"""


def pager(area, slug, p):
    items = [(s, t) for a, g, s, ic, t in NAV if a == area]
    idx = [s for s, _ in items].index(slug) if slug in [s for s, _ in items] else -1
    if idx < 0:
        return ""
    prev = items[idx - 1] if idx > 0 else None
    nxt = items[idx + 1] if idx + 1 < len(items) else None
    out = '<nav class="pager">'
    if prev:
        out += f'<a class="glass prev" href="{p}{area}/{prev[0]}.html"><small>← Previous</small>{prev[1]}</a>'
    if nxt:
        out += f'<a class="glass next" href="{p}{area}/{nxt[0]}.html"><small>Next →</small>{nxt[1]}</a>'
    return out + "</nav>"


def page(area, slug, frag_path, out_path, depth):
    p = "../" * depth
    meta, body = meta_of(open(frag_path, encoding="utf-8").read())
    title = meta.get("title", slug)
    body = wrap_tables(highlight_code(body))
    crumbs = f'<a href="{p}index.html">Home</a> / ' + (f'<a href="{p}{area}/index.html">{AREA_TITLE[area]}</a> / {title}' if area != "root" else title)
    head = HEAD.format(title=html.escape(title), site=SITE, desc=html.escape(meta.get("subtitle", "")), p=p,
                       math=MATH if meta.get("math") else "")
    pills = "".join(f'<span class="pill">{x.strip()}</span>' for x in meta.get("pills", "").split("|") if x.strip())
    doc = f"""{head}<body>
<div class="progress-bar"></div>
<div class="backdrop"><div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div></div>
{sidebar(area if area != "root" else "docs", slug if area != "root" else "", p)}
{topbar(area, p)}
<main class="main">
  <div class="crumbs">{crumbs}</div>
  <div class="page-head">
    <div class="kicker">{meta.get("kicker", AREA_TITLE.get(area, ""))}</div>
    <h1 class="title">{meta.get("htitle", title)}</h1>
    {f'<p class="subtitle">{meta["subtitle"]}</p>' if meta.get("subtitle") else ""}
    {f'<div class="pills">{pills}</div>' if pills else ""}
  </div>
{body}
  {pager(area, slug, p)}
  <footer class="glass"><span>{COPY}</span><span class="foot-links"><a href="{p}docs/index.html">Documentation</a><a href="{p}tutorials/index.html">Tutorials</a><a href="{p}source.html">Source (upon request)</a><a href="{AUTHOR_URL}" target="_blank" rel="noopener">Author</a></span></footer>
</main>
<button class="back-to-top glass" aria-label="Back to top">↑</button>
</body>
</html>
"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(doc)


def code_css():
    light = HtmlFormatter(style="friendly").get_style_defs("code.hl")
    dark = HtmlFormatter(style="monokai").get_style_defs("html.dark code.hl")
    # keep the token colors only (the block background comes from site.css)
    strip = lambda css: "\n".join(l for l in css.splitlines() if "background" not in l.split("{")[-1] or ".hll" in l)
    return "/* Pygments token colors (generated by _build/build.py) */\n" + strip(light) + "\n" + strip(dark) + "\n"


def main():
    with open(os.path.join(ROOT, "assets/css/code.css"), "w") as fh:
        fh.write(code_css())
    n = 0
    for area, g, slug, ic, t in NAV:
        src = os.path.join(SRC, area, slug + ".html")
        if not os.path.exists(src):
            print("missing fragment:", src)
            continue
        page(area, slug, src, os.path.join(ROOT, area, slug + ".html"), 1)
        n += 1
    page("root", "source", os.path.join(SRC, "source.html"), os.path.join(ROOT, "source.html"), 0)
    print(f"built {n + 1} pages")


if __name__ == "__main__":
    main()
