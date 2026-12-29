"""Render the English study and its figures in one offline HTML file."""
from base64 import b64encode
from html import escape
from pathlib import Path
from posixpath import normpath
from urllib.parse import unquote
import re

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

BOOK = {"UNIFIED.md":"Overview"}
BOOK.update({"unified/"+k+".md":v for k,v in zip(
    ("INTEGRALS","CHEMISTRY","CHECKS","DESIGN","METHODS","NUMERICS","README"),
    ("Native sampling","Chemistry","Residuals","Observing design","Model","Numerics","Reproduction"))})
STYLE = """
:root {color:#142e40;background:#f3f7f9;font:17px/1.58 system-ui,sans-serif}
body {margin:auto;max-width:74rem;background:white}
main {padding:clamp(1rem,5vw,5rem)}
nav {display:flex;flex-wrap:wrap;gap:0 1.35rem;position:sticky;top:0;background:#142e40;
    padding:.7rem 5%;font:600 .84rem/2.2 system-ui}
nav a {color:white;text-decoration:none}
nav a:hover,nav a:focus {color:#9eedeb;text-decoration:underline}
h1,h2,h3,section {scroll-margin-top:6rem}
h1,h2,h3 {line-height:1.18;max-width:50rem;text-wrap:balance}
h1 {font-size:clamp(2rem,4vw,3rem);letter-spacing:-.035em}
h2 {margin-top:2.2em;font-size:1.6rem}
section+section {margin-top:5rem;border-top:3px solid #007b79}
p,ol,ul {max-width:48rem;overflow-wrap:anywhere}
li {margin:.45em 0}
summary {color:#006d70;cursor:pointer;font-weight:600}
a {color:#006d70;text-underline-offset:.16em}
img {width:100%;height:auto}
figure {margin:2rem 0}
div,pre {overflow:auto}
pre,code {background:#eef4f6;font-size:.9em}
pre {padding:1rem}
table {font-size:.92rem;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td {border-bottom:1px solid #cad8df;padding:.5em .72em;vertical-align:top}
th {background:#deeeef}
tr:nth-child(even) {background:#f4f8fa}
@media (max-width:600px){nav {position:static}th,td {min-width:7em}table {font-size:.87rem}}
@media print {nav {display:none}:root {background:white;font-size:11pt}main {padding:0}
    tr,figure {break-inside:avoid}h1,h2,h3 {break-after:avoid}section {break-before:page}
    div,pre {overflow:visible}table {font-size:8pt}pre {white-space:pre-wrap}}
"""


def local(path,mime):
    return "data:"+mime+";base64,"+b64encode(Path(path).read_bytes()).decode("ascii")


def render():
    md = MarkdownIt("commonmark",{"html":False}).enable("table")
    refs = {k:Path(k).stem.lower() for k in BOOK}
    nav = "".join(f'<a href="#{refs[k]}">{escape(v)}</a>' for k,v in BOOK.items())
    sections,ids,targets,files = [],set(),set(),set()
    for path,part in refs.items():
        doc = BeautifulSoup(md.render(Path(path).read_text()),"html.parser")
        ids.add(part)
        for h in doc.find_all(["h2","h3"]):
            h["id"] = part+"-"+re.sub(r"[^\w -]","",h.get_text().lower()).replace(" ","-")
            assert h["id"] not in ids
            ids.add(h["id"])
        for a in doc.find_all("a"):
            link = a["href"]
            if link.startswith(("https://","http://")):
                continue
            file,_,anchor = link.partition("#")
            k = normpath(Path(path).parent/file) if file else path
            assert k.startswith(("unified/","work/unified/","mceg/","gpu/","REPORT.md","UNIFIED.md","EXODEPOT.md","work/gpu/","covariance.py")),k
            assert "reserved" not in k and "sealed" not in k and Path(k).exists(),k
            if k in refs:
                a["href"] = "#"+refs[k]+("-"+unquote(anchor) if anchor else "")
                targets.add(a["href"][1:])
            elif k.startswith("work/unified/") and k.endswith(".csv"):
                a["href"] = local(k,"text/csv")
                a["download"] = "wasp107b-"+Path(k).parent.name+"-"+Path(k).name
                files.add(k)
            else:
                a["href"] = k+("#"+anchor if anchor else "")
        for img in doc.find_all("img"):
            k = normpath(Path(path).parent/img["src"])
            assert k.startswith("work/unified/") and k.endswith(".png")
            files.add(k)
            img["src"] = local(k,"image/png")
            img.parent.name = "figure"
        for tab in doc.find_all("table"):
            tab.wrap(doc.new_tag("div"))
        heads = doc.find_all("h2")
        if len(heads)>5:
            links = "".join(f'<li><a href="#{h["id"]}">{escape(h.get_text())}</a></li>' for h in heads)
            menu = f"<details><summary>In this section</summary><ul>{links}</ul></details>"
            doc.h1.insert_after(BeautifulSoup(menu,"html.parser"))
        sections.append(f'<section id="{part}">{doc}</section>')
    assert targets<=ids,targets-ids
    header = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>WASP-107 b across five JWST transits</title>"""
    html = header+"<style>"+STYLE+"</style><body><nav>"+nav+"</nav><main>"
    html += "".join(sections)+"</main></body></html>"
    assert not re.search("<script|<img [^>]*src=[\"]http",html,re.I)
    Path("UNIFIED.html").write_text(html)
    print(len(ids),"sections and headings.",len(html),"characters. Embedded",sorted(files))


if __name__=="__main__":
    render()
