"""Build the GitHub Pages reading edition from repository Markdown (Pandoc 3.x)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ARCHITECTURE = DOCS / "ARCHITECTURE.md"
SOURCE_URL = "https://github.com/FelixJiashengFu/EGMOF/blob/main/"
TREE_MARKER = "<!-- inventory -->"


def update_inventory(pages: dict[Path, Path]) -> dict:
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    paths = set(filter(None, files)) | {str(p.relative_to(ROOT)) for p in pages.values()}
    root = {}
    for path in sorted(paths):
        branch = root
        for name in Path(path).parts:
            branch = branch.setdefault(name, {})

    def draw(branch: dict, prefix: str = "") -> list[str]:
        lines = []
        entries = sorted(branch.items(), key=lambda item: (not bool(item[1]), item[0]))
        for index, (name, children) in enumerate(entries):
            last = index == len(entries) - 1
            lines.append(prefix + ("└── " if last else "├── ") + name + ("/" if children else ""))
            lines.extend(draw(children, prefix + ("    " if last else "│   ")))
        return lines

    intro, boundary, _ = ARCHITECTURE.read_text().partition(TREE_MARKER)
    if not boundary:
        raise ValueError("Missing architecture inventory marker")
    tree = "\n".join(draw(root))
    ARCHITECTURE.write_text(f"{intro}{boundary}\n\n```text\nEGMOF/\n{tree}\n```\n")

    return root


def rel(target: Path, page: Path) -> str:
    return quote(os.path.relpath(target, page.parent), safe="/+#")


def project_link(url: str, source: Path, page: Path, pages: dict[Path, Path]) -> str:
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or not parts.path:
        return url
    target = (source.parent / unquote(parts.path)).resolve()
    if target in pages:
        path = rel(pages[target], page)
    elif target.is_relative_to(DOCS) and target.suffix.lower() in {".png", ".jpg", ".svg", ".html"}:
        path = rel(target, page)
    else:
        base = SOURCE_URL.replace("/blob/", "/tree/") if target.is_dir() else SOURCE_URL
        path = base + quote(target.relative_to(ROOT).as_posix(), safe="/+")
    return urlunsplit(("", "", path, parts.query, parts.fragment))


def rewrite_links(node, source: Path, page: Path, pages: dict[Path, Path]) -> None:
    if isinstance(node, list):
        for item in node:
            rewrite_links(item, source, page, pages)
    elif isinstance(node, dict):
        if node.get("t") in {"Link", "Image"}:
            target = node["c"][-1]
            target[0] = project_link(target[0], source, page, pages)
        for value in node.values():
            rewrite_links(value, source, page, pages)


def directory_listing(branch: dict, folder: Path) -> str:
    items = []
    for name, children in sorted(branch.items(), key=lambda item: (not bool(item[1]), item[0])):
        path = folder / name
        if children:
            nested = directory_listing(children, path)
            item = f"<details><summary>{escape(name)}/</summary>{nested}</details>"
        else:
            href = SOURCE_URL + quote(path.relative_to(ROOT).as_posix(), safe="/+")
            item = f'<a href="{href}">{escape(name)}</a>'
        items.append(f"<li>{item}</li>")
    return '<ul class="file-tree">' + "".join(items) + "</ul>"


def render(source: Path, page: Path, pages: dict[Path, Path], inventory: dict) -> None:
    doc = json.loads(subprocess.check_output([
        "pandoc", "-f", "markdown+gfm_auto_identifiers+tex_math_dollars-implicit_figures",
        "-t", "json", str(source),
    ]))
    if source == ARCHITECTURE:
        if doc["blocks"][-1]["t"] != "CodeBlock":
            raise ValueError("Expected the generated file tree at the end of the architecture guide")
        doc["blocks"][-1] = {"t": "RawBlock", "c": ["html", directory_listing(inventory, ROOT)]}
    rewrite_links(doc["blocks"], source, page, pages)
    body = subprocess.run(
        ["pandoc", "-f", "json", "-t", "html5", "--mathml", "--wrap=none", "--syntax-highlighting=none"],
        input=json.dumps(doc), capture_output=True, text=True, check=True,
    ).stdout
    body = body.replace("<table", '<div class="table-scroll"><table').replace("</table>", "</table></div>")
    body = re.sub(r'<math display="block".*?</math>', r'<span class="equation">\g<0></span>', body, flags=re.S)
    body = re.sub(r'<math display="inline".*?</math>', r'<span class="inline-equation">\g<0></span>', body, flags=re.S)
    title = next(line[2:] for line in source.read_text().splitlines() if line.startswith("# "))
    en = "en" in source.relative_to(DOCS).parts or source.stem.endswith("_en")
    home, guide, md = ("Site home", "Chapter index", "Markdown source") if en else ("网站首页", "章节目录", "Markdown 原文")
    index = rel(DOCS / "index.html", page)
    chapters = rel(pages[DOCS / "guide/README.md"], page)
    github = SOURCE_URL + source.relative_to(ROOT).as_posix()
    html = f'''<!doctype html>
<html lang="{'en' if en else 'zh-CN'}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · EGMOF</title><link rel="stylesheet" href="{rel(DOCS / 'reading.css', page)}"></head>
<body><header><nav aria-label="{'Navigation' if en else '导航'}"><a href="{index}">EGMOF · {home}</a>
<a href="{chapters}">{guide}</a><a href="{github}">{md}</a></nav></header>
<main>{body}</main></body></html>
'''
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(html)


def main() -> None:
    sources = sorted([*DOCS.glob("*.md"), *(DOCS / "guide").rglob("*.md")])
    pages = {src: DOCS / "read" / src.relative_to(DOCS).with_suffix(".html") for src in sources}
    inventory = update_inventory(pages)
    for source, page in pages.items():
        render(source, page, pages, inventory)
    print(f"Rendered {len(pages)} pages.")


if __name__ == "__main__":
    main()
