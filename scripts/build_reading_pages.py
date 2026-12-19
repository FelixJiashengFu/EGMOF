"""Build the GitHub Pages reading edition from repository Markdown (Pandoc 3.x)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from functools import lru_cache
from html import escape, unescape
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ARCHITECTURE = DOCS / "ARCHITECTURE.md"
SOURCE_URL = "https://github.com/FelixJiashengFu/EGMOF/blob/main/"
TREE_MARKER = "<!-- inventory -->"

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
EN_WORD_RE = re.compile(r"^[(\[\"'“‘]*([A-Za-z]+(?:[-'][A-Za-z]+)*)[)\],.:;?!\"'”’]*$")
ASCII_ART_CHARS = set("┌┐└┘├┤┬┴┼─│▼▲►▶◄◀╔╗╚╝═║")

ASCII_DIAGRAM_ALT: dict[tuple[str, int], tuple[str, str]] = {
    (
        "ARCHITECTURE.md",
        0,
    ): (
        "Python 与 Rust 推理数据流图",
        "数据流图：训练数据与任务 YAML 生成 PyTorch 权重，既可直接进入 Python 入口 src/egmof/egmof.py（依次执行 Prop2Desc.sample、Decoder.generate_beam、is_valid 与 run_mof2desc_and_select，并可选调用构建器生成 CIF 与几何分析），也可经 scripts/export_onnx.py 导出 ONNX 图与 metadata.json 后交由 Rust 引擎 egmof-rs/src/main.rs（diffusion.rs、beam.rs、validator.rs、wmse.rs）推理。",
    ),
    (
        "guide/en/01-mof-chemistry.md",
        0,
    ): (
        "MOF token sentence diagram",
        "Diagram of a MOF token sentence: starts with [SOS], followed by topology token pcu, a node slot ([CN_6] N123 [SEP]), an edge slot ([CN_2] followed by 48 SELFIES tokens for E10 and [SEP]), and ends with [EOS].",
    ),
    (
        "guide/en/05-mof2desc-wmse-rf.md",
        0,
    ): (
        "Descriptor scaling pipeline diagram",
        "Diagram of descriptor rescaling between models: MOF2Desc output in desc2mof-scaled space is decoded via x * std + mean (without eps) into physical descriptors, re-encoded for the Random Forest via (x - mean_rf) / (std_rf + 1e-6), passed through RF to obtain a scaled property, and decoded via y * target_std + target_mean to pred_value.",
    ),
    (
        "guide/zh/01-mof-chemistry.md",
        0,
    ): (
        "MOF 词元句子结构图",
        "结构图：MOF 词元序列以 [SOS] 开头，依次为拓扑符号 pcu、节点槽位（[CN_6] N123 [SEP]）、边槽位（[CN_2] 后接 48 个表示 E10 的 SELFIES 词元与 [SEP]），并以 [EOS] 结束。",
    ),
    (
        "guide/zh/05-mof2desc-wmse-rf.md",
        0,
    ): (
        "描述符缩放流水线示意图",
        "流程图：MOF2Desc 在 desc2mof 缩放空间的输出先经 Scaler.decode（x · std + mean，不含 eps）还原为物理单位描述符，再经随机森林 Scaler.encode（(x − mean_rf) / (std_rf + 1e-6)）进入随机森林模型预测缩放后的性质，最后经 decode_target（y · target_std + target_mean）得到 pred_value。",
    ),
}


@lru_cache(maxsize=1)
def pandoc_no_highlight_flag() -> str:
    help_text = subprocess.check_output(["pandoc", "--help"], text=True)
    return "--syntax-highlighting=none" if "--syntax-highlighting" in help_text else "--no-highlight"


def _make_lang_span(lang: str, inlines: list[dict]) -> dict:
    return {"t": "Span", "c": [["", [], [["lang", lang]]], inlines]}


def _has_lang_attr(attrs: list) -> bool:
    return any(k == "lang" for k, _ in attrs[2])


def _is_en_prose_word(token: str) -> bool:
    if any(ch in token for ch in "_/@=+\\<>"):
        return False
    m = EN_WORD_RE.match(token)
    if not m:
        return False
    word = m.group(1)
    # Exclude pure single-letter tokens unless common English words 'a'/'I'
    return not (len(word) == 1 and word.lower() not in {"a", "i"})


def _annotate_cjk_inlines(inlines: list[dict]) -> list[dict]:
    """Wrap CJK text runs on English pages in <span lang='zh-Hans'>."""
    # First split Str nodes that mix CJK and non-CJK
    expanded: list[dict] = []
    for node in inlines:
        if node.get("t") == "Str" and CJK_RE.search(node["c"]):
            text = node["c"]
            pos = 0
            for m in CJK_RE.finditer(text):
                if m.start() > pos:
                    expanded.append({"t": "Str", "c": text[pos : m.start()]})
                expanded.append({"t": "Str", "c": m.group(0), "_cjk": True})
                pos = m.end()
            if pos < len(text):
                expanded.append({"t": "Str", "c": text[pos:]})
        else:
            expanded.append(node)

    result: list[dict] = []
    i = 0
    n = len(expanded)
    while i < n:
        node = expanded[i]
        if node.get("_cjk"):
            chunk = [{"t": "Str", "c": node["c"]}]
            i += 1
            # Merge adjacent spaces + numbers/CJK (e.g., "第 6 节") into one span
            while i < n:
                if expanded[i].get("_cjk"):
                    chunk.append({"t": "Str", "c": expanded[i]["c"]})
                    i += 1
                elif (
                    expanded[i].get("t") == "Space"
                    and i + 1 < n
                    and (
                        expanded[i + 1].get("_cjk")
                        or (
                            expanded[i + 1].get("t") == "Str"
                            and re.fullmatch(r"[0-9.\-–—]+", expanded[i + 1]["c"])
                            and i + 2 < n
                            and (
                                expanded[i + 2].get("_cjk")
                                or (
                                    expanded[i + 2].get("t") == "Space"
                                    and i + 3 < n
                                    and expanded[i + 3].get("_cjk")
                                )
                            )
                        )
                    )
                ):
                    chunk.append(expanded[i])
                    i += 1
                    if expanded[i].get("_cjk"):
                        chunk.append({"t": "Str", "c": expanded[i]["c"]})
                    else:
                        chunk.append(expanded[i])
                    i += 1
                else:
                    break
            result.append(_make_lang_span("zh-Hans", chunk))
        else:
            result.append(node)
            i += 1
    return result


def _annotate_en_inlines(inlines: list[dict], *, in_header: bool = False) -> list[dict]:
    """Wrap multi-word English prose runs on zh-CN pages in <span lang='en'>."""
    result: list[dict] = []
    i = 0
    n = len(inlines)
    seen_middots = False
    while i < n:
        node = inlines[i]
        if node.get("t") == "Str" and node["c"] == "·":
            seen_middots = True
            result.append(node)
            i += 1
            continue

        if node.get("t") == "Str" and _is_en_prose_word(node["c"]):
            run = [node]
            words = 1
            j = i + 1
            while j + 1 < n and inlines[j].get("t") == "Space" and inlines[j + 1].get("t") == "Str":
                nxt = inlines[j + 1]["c"]
                if _is_en_prose_word(nxt) or nxt in {"&", "→", "/", "–", "—"}:
                    run.append(inlines[j])
                    run.append(inlines[j + 1])
                    if _is_en_prose_word(nxt):
                        words += 1
                    j += 2
                else:
                    break
            # Trim trailing connector tokens from run
            while len(run) >= 2 and run[-1].get("t") == "Str" and not _is_en_prose_word(run[-1]["c"]):
                run.pop()
                run.pop()
                j -= 2
            if words >= 2 or (in_header and seen_middots and words == 1 and len(run[0]["c"]) >= 4):
                result.append(_make_lang_span("en", run))
                i = j
                continue
        result.append(node)
        i += 1
    return result


def annotate_bilingual_inlines(node, *, en: bool, in_header: bool = False) -> None:
    """Recursively annotate cross-language inline runs in Pandoc JSON AST."""
    if isinstance(node, list):
        for item in node:
            annotate_bilingual_inlines(item, en=en, in_header=in_header)
        return
    if not isinstance(node, dict):
        return

    tag = node.get("t")
    if tag in {"Code", "CodeBlock", "Math", "RawInline", "RawBlock"}:
        return

    if tag == "Span":
        attrs, children = node["c"]
        if _has_lang_attr(attrs):
            return
        annotate_bilingual_inlines(children, en=en, in_header=in_header)
        node["c"][1] = _annotate_cjk_inlines(children) if en else _annotate_en_inlines(children, in_header=in_header)
        return

    if tag in {"Para", "Plain"}:
        children = node["c"]
        annotate_bilingual_inlines(children, en=en, in_header=False)
        node["c"] = _annotate_cjk_inlines(children) if en else _annotate_en_inlines(children)
        return

    if tag == "Header":
        children = node["c"][2]
        annotate_bilingual_inlines(children, en=en, in_header=True)
        node["c"][2] = _annotate_cjk_inlines(children) if en else _annotate_en_inlines(children, in_header=True)
        return

    if tag in {"Emph", "Strong", "Strikeout", "Superscript", "Subscript", "SmallCaps"}:
        children = node["c"]
        annotate_bilingual_inlines(children, en=en, in_header=in_header)
        node["c"] = _annotate_cjk_inlines(children) if en else _annotate_en_inlines(children, in_header=in_header)
        return

    if tag == "Quoted":
        children = node["c"][1]
        annotate_bilingual_inlines(children, en=en, in_header=in_header)
        node["c"][1] = _annotate_cjk_inlines(children) if en else _annotate_en_inlines(children, in_header=in_header)
        return

    if tag == "Link":
        children = node["c"][1]
        annotate_bilingual_inlines(children, en=en, in_header=in_header)
        node["c"][1] = _annotate_cjk_inlines(children) if en else _annotate_en_inlines(children, in_header=in_header)
        return

    for value in node.values():
        annotate_bilingual_inlines(value, en=en, in_header=in_header)


def _plain_text(html_fragment: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", html_fragment))).strip()


def _is_ascii_diagram(pre_html: str) -> bool:
    text = _plain_text(pre_html)
    return any(ch in ASCII_ART_CHARS for ch in text) or any(tok in text for tok in ("+---", "--->", "-->"))


def _add_th_scope(section_html: str, scope: str) -> str:
    def _inject(m: re.Match[str]) -> str:
        attrs = m.group(1)
        if re.search(r'\bscope\s*=', attrs):
            return m.group(0)
        return f'<th{attrs} scope="{scope}">'

    return re.sub(r"<th(\b[^>]*)>", _inject, section_html)


def _enhance_table(table_html: str, heading: str, *, en: bool) -> str:
    table_html = re.sub(
        r"<thead>.*?</thead>",
        lambda m: _add_th_scope(m.group(0), "col"),
        table_html,
        flags=re.DOTALL,
    )
    table_html = re.sub(
        r"<tbody>.*?</tbody>",
        lambda m: _add_th_scope(m.group(0), "row"),
        table_html,
        flags=re.DOTALL,
    )
    cap_match = re.search(r"<caption[^>]*>(.*?)</caption>", table_html, flags=re.DOTALL)
    if cap_match and _plain_text(cap_match.group(1)):
        caption_text = _plain_text(cap_match.group(1))
    else:
        caption_text = heading
        table_html = re.sub(
            r"(<table\b[^>]*>)",
            lambda m: f"{m.group(1)}<caption>{escape(caption_text)}</caption>",
            table_html,
            count=1,
        )
    region_label = f"Scrollable table: {caption_text}" if en else f"可横向滚动表格：{caption_text}"
    return f'<div class="table-scroll" tabindex="0" role="region" aria-label="{escape(region_label)}">{table_html}</div>'


def _add_pre_attrs(pre_html: str, extra_attrs: str) -> str:
    return re.sub(r"<pre(\b[^>]*)>", lambda m: f"<pre{m.group(1)} {extra_attrs}>", pre_html, count=1)


def enhance_body_html(body: str, *, rel_source: str, title: str, en: bool) -> str:
    """Add accessible table wrappers/captions/scopes, scroll focus, and ASCII-diagram alternatives."""
    current_heading = title
    ascii_idx = 0
    token_re = re.compile(
        r"(<h[1-6]\b[^>]*>.*?</h[1-6]>)|(<table\b[^>]*>.*?</table>)|(<pre\b[^>]*>.*?</pre>)",
        flags=re.DOTALL,
    )

    def _replace(m: re.Match[str]) -> str:
        nonlocal current_heading, ascii_idx
        if m.group(1):
            heading_text = _plain_text(m.group(1))
            if heading_text:
                current_heading = heading_text
            return m.group(1)
        if m.group(2):
            return _enhance_table(m.group(2), current_heading, en=en)
        pre_html = m.group(3)
        if _is_ascii_diagram(pre_html):
            key = (rel_source, ascii_idx)
            ascii_idx += 1
            if key in ASCII_DIAGRAM_ALT:
                aria_label, figcaption = ASCII_DIAGRAM_ALT[key]
            elif en:
                aria_label = f"ASCII diagram: {current_heading}"
                figcaption = f"Diagram illustrating {current_heading}."
            else:
                aria_label = f"ASCII 示意图：{current_heading}"
                figcaption = f"示意图：{current_heading}。"
            enhanced_pre = _add_pre_attrs(
                pre_html,
                f'tabindex="0" role="img" aria-label="{escape(aria_label)}"',
            )
            return f'<figure class="ascii-diagram">{enhanced_pre}<figcaption>{escape(figcaption)}</figcaption></figure>'

        code_label = f"Code block: {current_heading}" if en else f"代码块：{current_heading}"
        return _add_pre_attrs(
            pre_html,
            f'tabindex="0" role="region" aria-label="{escape(code_label)}"',
        )

    return token_re.sub(_replace, body)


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
    rel_source = source.relative_to(DOCS).as_posix()
    en = "en" in source.relative_to(DOCS).parts or source.stem.endswith("_en")
    doc = json.loads(subprocess.check_output([
        "pandoc", "-f", "markdown+gfm_auto_identifiers+tex_math_dollars-implicit_figures",
        "-t", "json", str(source),
    ]))
    if source == ARCHITECTURE:
        if doc["blocks"][-1]["t"] != "CodeBlock":
            raise ValueError("Expected the generated file tree at the end of the architecture guide")
        doc["blocks"][-1] = {"t": "RawBlock", "c": ["html", directory_listing(inventory, ROOT)]}
    rewrite_links(doc["blocks"], source, page, pages)
    annotate_bilingual_inlines(doc["blocks"], en=en)
    body = subprocess.run(
        ["pandoc", "-f", "json", "-t", "html5", "--mathml", "--wrap=none", pandoc_no_highlight_flag()],
        input=json.dumps(doc), capture_output=True, text=True, check=True,
    ).stdout
    title = next(line[2:] for line in source.read_text().splitlines() if line.startswith("# "))
    body = enhance_body_html(body, rel_source=rel_source, title=title, en=en)
    body = re.sub(r'<math display="block".*?</math>', r'<span class="equation">\g<0></span>', body, flags=re.DOTALL)
    body = re.sub(r'<math display="inline".*?</math>', r'<span class="inline-equation">\g<0></span>', body, flags=re.DOTALL)
    home, guide, md = ("Site home", "Chapter index", "Markdown source") if en else ("网站首页", "章节目录", "Markdown 原文")
    skip_label = "Skip to main content" if en else "跳至正文"
    index = rel(DOCS / "index.html", page)
    chapters = rel(pages[DOCS / "guide/README.md"], page)
    github = SOURCE_URL + source.relative_to(ROOT).as_posix()
    html = f'''<!doctype html>
<html lang="{'en' if en else 'zh-CN'}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · EGMOF</title><link rel="stylesheet" href="{rel(DOCS / 'reading.css', page)}"></head>
<body><a class="skip" href="#main">{skip_label}</a><header><nav aria-label="{'Navigation' if en else '导航'}"><a href="{index}">EGMOF · {home}</a>
<a href="{chapters}">{guide}</a><a href="{github}">{md}</a></nav></header>
<main id="main" tabindex="-1">{body}</main></body></html>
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
