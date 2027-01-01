"""Verify WCAG 2.2 Level AA accessibility invariants across EGMOF static docs."""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
READ_DIR = DOCS / "read"
INDEX_HTML = DOCS / "index.html"
READER_JS = DOCS / "site" / "reader.js"
SITE_CSS = DOCS / "site" / "style.css"
READING_CSS = DOCS / "reading.css"

ASCII_ART_CHARS = set("┌┐└┘├┤┬┴┼─│▼▲►▶◄◀╔╗╚╝═║")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    hex_str = color.lstrip("#")
    if len(hex_str) == 3:
        hex_str = "".join(ch * 2 for ch in hex_str)
    return int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)


def _relative_luminance(color: str) -> float:
    def channel(val: int) -> float:
        srgb = val / 255.0
        return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_to_rgb(color)
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


class ReadingPageAuditor(HTMLParser):
    """Parse a generated reading page and audit WCAG 2.2 invariants."""

    def __init__(self, path: Path) -> None:
        super().__init__(convert_charrefs=True)
        self.path = path
        self.errors: list[str] = []
        self.html_lang: str = ""
        self.seen_header = False
        self.skip_before_header = False
        self.main_attrs: dict[str, str | None] | None = None

        self.table_scroll_count = 0
        self.table_count = 0
        self.th_count = 0
        self.pre_count = 0
        self.ascii_diagram_count = 0
        self.inline_lang_tags: set[str] = set()

        self._stack: list[tuple[str, dict[str, str | None]]] = []
        self._in_main = False
        self._in_table = False
        self._table_has_caption = False
        self._in_caption = False
        self._caption_buf: list[str] = []
        self._in_thead = False
        self._in_tbody = False
        self._in_pre = False
        self._pre_attrs: dict[str, str | None] = {}
        self._pre_buf: list[str] = []
        self._pre_in_figure = False
        self._in_figure = False
        self._figure_has_figcaption = False
        self._in_figcaption = False
        self._figcaption_buf: list[str] = []
        self._figure_has_ascii_pre = False
        self._unmarked_cjk_in_en = False

    def _has_ancestor(self, tag: str) -> bool:
        return any(name == tag for name, _ in self._stack)

    def _has_ancestor_lang(self, lang_prefix: str) -> bool:
        for name, attrs in self._stack:
            if name != "html":
                lang = attrs.get("lang") or ""
                if lang.lower().startswith(lang_prefix.lower()):
                    return True
        return False

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        if tag == "html":
            self.html_lang = attrs.get("lang") or ""
        elif tag == "header":
            self.seen_header = True
        elif tag == "a":
            classes = (attrs.get("class") or "").split()
            if "skip" in classes and attrs.get("href") == "#main" and not self.seen_header:
                self.skip_before_header = True
        elif tag == "main":
            self.main_attrs = attrs
            self._in_main = True

        if self._in_main and tag != "html" and attrs.get("lang"):
            self.inline_lang_tags.add(attrs["lang"] or "")

        if tag == "div" and "table-scroll" in (attrs.get("class") or "").split():
            self.table_scroll_count += 1
            if attrs.get("tabindex") != "0":
                self.errors.append(f"{self.path}: .table-scroll missing tabindex='0'")
            if attrs.get("role") != "region" or not (attrs.get("aria-label") or "").strip():
                self.errors.append(f"{self.path}: .table-scroll missing role='region' or aria-label")

        elif tag == "table":
            self.table_count += 1
            self._in_table = True
            self._table_has_caption = False
        elif tag == "caption" and self._in_table:
            self._in_caption = True
            self._caption_buf = []
        elif tag == "thead" and self._in_table:
            self._in_thead = True
        elif tag == "tbody" and self._in_table:
            self._in_tbody = True
        elif tag == "th" and self._in_table:
            self.th_count += 1
            scope = attrs.get("scope")
            if self._in_thead and scope != "col":
                self.errors.append(f"{self.path}: <thead> <th> missing scope='col'")
            elif self._in_tbody and scope != "row":
                self.errors.append(f"{self.path}: <tbody> <th> missing scope='row'")
            elif not self._in_thead and not self._in_tbody and scope not in {"col", "row"}:
                self.errors.append(f"{self.path}: <th> missing scope attribute")

        elif tag == "figure":
            self._in_figure = True
            self._figure_has_figcaption = False
            self._figure_has_ascii_pre = False
        elif tag == "figcaption" and self._in_figure:
            self._in_figcaption = True
            self._figcaption_buf = []
        elif tag == "pre":
            self.pre_count += 1
            self._in_pre = True
            self._pre_attrs = attrs
            self._pre_buf = []
            self._pre_in_figure = self._in_figure

        self._stack.append((tag, attrs))

    def handle_endtag(self, tag: str) -> None:
        if self._stack and self._stack[-1][0] == tag:
            self._stack.pop()
        if tag == "main":
            self._in_main = False
        elif tag == "caption" and self._in_caption:
            self._in_caption = False
            if "".join(self._caption_buf).strip():
                self._table_has_caption = True
        elif tag == "thead":
            self._in_thead = False
        elif tag == "tbody":
            self._in_tbody = False
        elif tag == "table" and self._in_table:
            if not self._table_has_caption:
                self.errors.append(f"{self.path}: <table> missing non-empty <caption>")
            self._in_table = False
        elif tag == "figcaption" and self._in_figcaption:
            self._in_figcaption = False
            if "".join(self._figcaption_buf).strip():
                self._figure_has_figcaption = True
        elif tag == "pre" and self._in_pre:
            self._in_pre = False
            text = "".join(self._pre_buf)
            is_ascii = any(ch in ASCII_ART_CHARS for ch in text) or any(
                tok in text for tok in ("+---", "--->", "-->")
            )
            if self._pre_attrs.get("tabindex") != "0":
                self.errors.append(f"{self.path}: <pre> missing tabindex='0'")
            if not (self._pre_attrs.get("aria-label") or "").strip():
                self.errors.append(f"{self.path}: <pre> missing non-empty aria-label")
            if is_ascii:
                self.ascii_diagram_count += 1
                self._figure_has_ascii_pre = True
                if self._pre_attrs.get("role") != "img":
                    self.errors.append(f"{self.path}: ASCII-art <pre> missing role='img'")
                if not self._pre_in_figure:
                    self.errors.append(f"{self.path}: ASCII-art <pre> not wrapped in <figure>")
            else:
                if self._pre_attrs.get("role") != "region":
                    self.errors.append(f"{self.path}: code <pre> missing role='region'")
        elif tag == "figure" and self._in_figure:
            if self._figure_has_ascii_pre and not self._figure_has_figcaption:
                self.errors.append(f"{self.path}: ASCII-art <figure> missing non-empty <figcaption>")
            self._in_figure = False

    def handle_data(self, data: str) -> None:
        if self._in_caption:
            self._caption_buf.append(data)
        if self._in_figcaption:
            self._figcaption_buf.append(data)
        if self._in_pre:
            self._pre_buf.append(data)
        if (
            self._in_main
            and self.html_lang == "en"
            and CJK_RE.search(data)
            and not self._has_ancestor("code")
            and not self._has_ancestor("pre")
            and not self._has_ancestor("math")
            and not self._has_ancestor_lang("zh")
        ):
            self._unmarked_cjk_in_en = True

    def finalize(self) -> list[str]:
        if not self.skip_before_header:
            self.errors.append(f"{self.path}: missing <a class='skip' href='#main'> before <header>")
        if self.main_attrs is None:
            self.errors.append(f"{self.path}: missing <main> landmark")
        else:
            if self.main_attrs.get("id") != "main":
                self.errors.append(f"{self.path}: <main> missing id='main'")
            if self.main_attrs.get("tabindex") != "-1":
                self.errors.append(f"{self.path}: <main> missing tabindex='-1'")
        if self._unmarked_cjk_in_en:
            self.errors.append(f"{self.path}: English page contains CJK text without lang='zh-Hans'")
        return self.errors


class LandingPageAuditor(HTMLParser):
    """Audit docs/index.html for figure alt preservation and slider/live-region semantics."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.errors: list[str] = []
        self.has_skip = False
        self.has_main_id = False
        self.plate_links = 0
        self.plate_imgs_with_alt = 0
        self._in_plate_link = False
        self.has_weight_label = False
        self.weight_attrs: dict[str, str | None] | None = None
        self.output_ids: list[str] = []
        self.status_ids: list[str] = []

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        classes = (attrs.get("class") or "").split()
        if tag == "a" and "skip" in classes and attrs.get("href") == "#main":
            self.has_skip = True
        elif tag == "main" and attrs.get("id") == "main":
            self.has_main_id = True
        elif tag == "a" and "plate-image" in classes:
            self.plate_links += 1
            self._in_plate_link = True
            if "aria-label" in attrs:
                self.errors.append("docs/index.html: .plate-image link must not override <img alt> with aria-label")
        elif tag == "img" and self._in_plate_link:
            if (attrs.get("alt") or "").strip():
                self.plate_imgs_with_alt += 1
            else:
                self.errors.append("docs/index.html: .plate-image <img> missing non-empty alt")
        elif tag == "label" and attrs.get("for") == "weight":
            self.has_weight_label = True
        elif tag == "input" and attrs.get("id") == "weight":
            self.weight_attrs = attrs
            if "aria-label" in attrs:
                self.errors.append("docs/index.html: #weight must not override <label for='weight'> with aria-label")
        elif tag == "output":
            self.output_ids.append(attrs.get("id") or "<anonymous>")
        if attrs.get("role") == "status":
            self.status_ids.append(attrs.get("id") or "<anonymous>")

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_plate_link:
            self._in_plate_link = False

    def finalize(self) -> list[str]:
        if not self.has_skip:
            self.errors.append("docs/index.html: missing skip link to #main")
        if not self.has_main_id:
            self.errors.append("docs/index.html: missing <main id='main'>")
        if self.plate_links != 7 or self.plate_imgs_with_alt != 7:
            self.errors.append(
                f"docs/index.html: expected 7 .plate-image links with non-empty img alt, found {self.plate_links}/{self.plate_imgs_with_alt}"
            )
        if not self.has_weight_label or self.weight_attrs is None:
            self.errors.append("docs/index.html: missing #weight input or matching <label for='weight'>")
        if self.output_ids:
            self.errors.append(f"docs/index.html: unexpected <output> live regions: {self.output_ids}")
        if self.status_ids != ["winner"]:
            self.errors.append(f"docs/index.html: expected single role='status' on #winner, found {self.status_ids}")
        return self.errors


def check_reader_js() -> list[str]:
    errors: list[str] = []
    js = READER_JS.read_text()
    if "aria-valuetext" not in js:
        errors.append("docs/site/reader.js: missing aria-valuetext update on #weight")
    if "addEventListener('change'" not in js and 'addEventListener("change"' not in js:
        errors.append("docs/site/reader.js: missing 'change' listener for settled status announcement")
    if "setTimeout" not in js:
        errors.append("docs/site/reader.js: missing debounced status announcement timer")
    if ".value =" in js:
        errors.append("docs/site/reader.js: still assigning .value on score elements instead of .textContent")
    return errors


def _extract_rule_body(css: str, selector_pattern: str) -> str:
    matches = re.findall(selector_pattern + r"\s*\{([^}]*)\}", css, flags=re.DOTALL)
    return ";".join(matches)


def check_stylesheets() -> list[str]:
    errors: list[str] = []
    site_css = SITE_CSS.read_text()
    reading_css = READING_CSS.read_text()

    # 1. Focus-visible contrast in docs/site/style.css
    focus_rule = _extract_rule_body(site_css, r":focus-visible")
    outline_m = re.search(r"outline\s*:[^;]*?(#[0-9a-fA-F]{3,6})", focus_rule)
    ring_m = re.search(r"box-shadow\s*:[^;]*?(#[0-9a-fA-F]{3,6})", focus_rule)
    if not outline_m or not ring_m:
        errors.append("docs/site/style.css: :focus-visible must define a two-color outline + box-shadow ring")
    else:
        outline_hex, ring_hex = outline_m.group(1), ring_m.group(1)
        for bg in ("#dbe5cf", "#edefe4", "#f8f6ee"):
            ratio = contrast_ratio(outline_hex, bg)
            if ratio < 3.0:
                errors.append(
                    f"docs/site/style.css: :focus-visible outline {outline_hex} vs {bg} contrast {ratio:.2f}:1 < 3.0:1"
                )
        dark_ratio = contrast_ratio(ring_hex, "#163930")
        if dark_ratio < 3.0:
            errors.append(
                f"docs/site/style.css: :focus-visible ring {ring_hex} vs #163930 contrast {dark_ratio:.2f}:1 < 3.0:1"
            )

    # 2. .plate-image border contrast
    plate_rule = _extract_rule_body(site_css, r"\.plate-image")
    border_m = re.search(r"border\s*:[^;]*?(#[0-9a-fA-F]{3,6})", plate_rule)
    if not border_m:
        errors.append("docs/site/style.css: .plate-image border color not found")
    else:
        border_hex = border_m.group(1)
        for bg in ("#ffffff", "#edefe4"):
            ratio = contrast_ratio(border_hex, bg)
            if ratio < 3.0:
                errors.append(
                    f"docs/site/style.css: .plate-image border {border_hex} vs {bg} contrast {ratio:.2f}:1 < 3.0:1"
                )

    # 3. Minimum 24px target sizing in docs/site/style.css
    for label, pattern in (
        (".chapters a,.bilingual a", r"\.chapters a\s*,\s*\.bilingual a"),
        (".foot a", r"\.foot a"),
        ("mobile .masthead nav a", r"\.masthead nav a"),
    ):
        rule = _extract_rule_body(site_css, pattern)
        if not re.search(r"min-height\s*:\s*24px", rule):
            errors.append(f"docs/site/style.css: {label} missing min-height:24px")

    # 4. Reading stylesheet skip link, scroll focus styles, and file-tree target sizing
    if ".skip" not in reading_css or ".skip:focus" not in reading_css:
        errors.append("docs/reading.css: missing .skip / .skip:focus styles")
    if ".table-scroll:focus-visible" not in reading_css or "pre:focus-visible" not in reading_css:
        errors.append("docs/reading.css: missing focus-visible styles for .table-scroll and pre")
    for label, pattern in (
        (".file-tree summary", r"\.file-tree summary"),
        (".file-tree a", r"\.file-tree a"),
    ):
        rule = _extract_rule_body(reading_css, pattern)
        if not re.search(r"min-height\s*:\s*24px", rule):
            errors.append(f"docs/reading.css: {label} missing min-height:24px")

    return errors


def main() -> int:
    errors: list[str] = []

    pages = sorted(READ_DIR.rglob("*.html"))
    if len(pages) < 23:
        errors.append(f"Expected at least 23 reading pages in docs/read/, found {len(pages)}")

    total_tables = 0
    total_th = 0
    total_pre = 0
    total_ascii = 0
    bilingual_pages_with_lang = 0

    for page in pages:
        auditor = ReadingPageAuditor(page.relative_to(ROOT))
        auditor.feed(page.read_text())
        errors.extend(auditor.finalize())
        total_tables += auditor.table_count
        total_th += auditor.th_count
        total_pre += auditor.pre_count
        total_ascii += auditor.ascii_diagram_count
        if auditor.inline_lang_tags:
            bilingual_pages_with_lang += 1

    if bilingual_pages_with_lang < 13:
        errors.append(
            f"Expected at least 13 bilingual pages with inline lang tags, found {bilingual_pages_with_lang}"
        )
    if total_ascii < 5:
        errors.append(f"Expected at least 5 ASCII-art diagrams with alternatives, found {total_ascii}")

    landing = LandingPageAuditor()
    landing.feed(INDEX_HTML.read_text())
    errors.extend(landing.finalize())
    errors.extend(check_reader_js())
    errors.extend(check_stylesheets())

    if errors:
        print(f"Docs accessibility check FAILED with {len(errors)} violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"Docs accessibility check PASSED: {len(pages)} reading pages + index.html "
        f"({total_tables} tables, {total_th} th cells, {total_pre} pre blocks, "
        f"{total_ascii} ASCII diagrams, {bilingual_pages_with_lang} pages with inline lang tags)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
