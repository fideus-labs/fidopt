"""A drawn page in Markdown, for a reader that asks for it (Accept: text/markdown, an agent): the site writes one
beside each plain page, index.md beside index.html, and its Worker serves it (web/worker.mjs).

The pages are the app's own HTML, a few tags of it: headings, paragraphs, lists, tables, links and pictures, words in
bold, in italics or in code, and a block of code. Their links are made whole from the page's address. What a reader
cannot use without a script (a button, a form's controls, what is hidden) is left out."""
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
SKIP = {"script", "style", "button", "select", "textarea", "template", "svg", "dialog", "noscript", "form"}
BLOCK = {"p", "div", "section", "article", "header", "footer", "main", "nav", "aside", "details", "figure", "figcaption",
         "blockquote", "dl", "dt", "dd", "ul", "ol", "summary"}
GAPPED = {"a", "span", "small"}  # set apart from their neighbours by CSS: words that meet at their edge are two
INLINE = {"b": "**", "strong": "**", "i": "_", "em": "_", "code": "`", "kbd": "`", "summary": "**"}


class _Page(HTMLParser):
    def __init__(self, base: str):
        super().__init__(convert_charrefs=True)
        self.base, self.parts, self.line, self.prefix, self.item = base, [], [], "", False
        self.skipping, self.lists, self.marks = 0, [], []  # depth inside what is left out; the open lists; open links and words
        self.rows, self.row, self.cell, self.pre, self.head = None, None, None, None, 0  # a table's rows, of them its head's
        self.gap = False  # at the edge of a span or a link, which CSS sets apart: words that meet there are two

    @property
    def inline(self) -> bool:
        """In a table's cell or a link, which are one line each: what would break it is a space."""
        return self.cell is not None or any(mark[0] == "a" for mark in self.marks)

    @property
    def target(self) -> list:
        return self.cell if self.cell is not None else self.pre if self.pre is not None else self.line

    def emit(self, text: str, item: bool = False):
        self.parts.append((text, item))

    def flush(self):
        """The words gathered as one block, with the prefix of its heading or its list item."""
        text = re.sub(r"\s+", " ", "".join(self.line)).strip()
        self.line = []
        if text:
            self.emit(self.prefix + text, self.item)
            self.prefix, self.item = "", False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self.skipping:
            self.skipping += tag not in VOID
            return
        if tag in SKIP or ("hidden" in attrs and tag not in VOID):
            self.skipping = 1
            return
        if self.pre is not None:
            return
        if self.inline:
            if tag in BLOCK or tag in ("br", "li") or re.fullmatch(r"h[1-6]", tag):
                self.target.append(" ")
        elif re.fullmatch(r"h[1-6]", tag):
            self.flush()
            self.prefix = "#" * int(tag[1]) + " "
        elif tag in ("ul", "ol"):
            self.flush()
            self.lists.append(tag)
        elif tag == "li":
            self.flush()
            self.prefix, self.item = "  " * (len(self.lists) - 1) + ("1. " if self.lists[-1:] == ["ol"] else "- "), True
        elif tag == "table":
            self.flush()
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell, self.span = [], int(attrs.get("colspan") or 1)
        elif tag == "pre":
            self.flush()
            self.pre = []
        elif tag == "hr":
            self.flush()
            self.emit("---")
        elif tag == "br":
            self.flush()
        elif tag in BLOCK:
            self.flush()
        if tag in GAPPED:
            self.gap = True
        if tag == "a":
            self.marks.append(("a", len(self.target), urljoin(self.base, attrs.get("href") or "")))
        elif tag in INLINE:
            self.marks.append((tag, len(self.target), None))
        elif tag == "img" and attrs.get("src"):
            self.target.append(f"![{attrs.get('alt') or ''}]({urljoin(self.base, attrs['src'])})")

    def handle_startendtag(self, tag, attrs):  # <path/> in an SVG: opened and closed at once
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.skipping:
            self.skipping -= tag not in VOID
            return
        if tag in GAPPED:
            self.gap = True
        if tag == "pre" and self.pre is not None:
            self.emit("```\n" + "".join(self.pre).strip("\n") + "\n```")
            self.pre = None
            return
        if self.marks and self.marks[-1][0] == tag:
            _, at, href = self.marks.pop()
            target = self.target
            words = "".join(target[at:])
            inner = re.sub(r"\s+", " ", words).strip()
            if inner:
                mark = INLINE.get(tag, "")
                shown = f"[{inner}]({href})" if tag == "a" else f"{mark}{inner}{mark}"
                target[at:] = [(" " if words[:1].isspace() else "") + shown + (" " if words[-1:].isspace() else "")]
        if self.cell is not None and tag in ("td", "th"):
            self.row += [re.sub(r"\s+", " ", "".join(self.cell)).strip().replace("|", "\\|")] + [""] * (self.span - 1)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None
        elif tag == "thead" and self.rows is not None:
            self.head = len(self.rows)
        elif tag == "table" and self.rows is not None:
            self.table()
        elif not self.inline and (re.fullmatch(r"h[1-6]", tag) or tag in BLOCK or tag == "li"):
            self.flush()
            if tag in ("ul", "ol") and self.lists:
                self.lists.pop()

    def handle_data(self, data):
        if self.skipping:
            return
        target = self.target
        if self.gap and data.strip() and self.pre is None:
            last = target[-1][-1:] if target and target[-1] else ""
            if (last.isalnum() or last in ")*_`") and data[:1].isalnum():
                data = " " + data
            self.gap = False
        target.append(data)

    def table(self):
        rows, self.rows, head, self.head = self.rows, None, self.head, 0
        rows = rows[max(head - 1, 0):]  # a head of two rows, its groups over its columns: the columns alone
        if rows:
            width = max(map(len, rows))
            rows = [r + [""] * (width - len(r)) for r in rows]
            line = lambda cells: "| " + " | ".join(cells) + " |"
            self.emit("\n".join([line(rows[0]), line(["---"] * width), *map(line, rows[1:])]))


def markdown(page: str, base: str) -> str:
    """The page's HTML in Markdown, its links whole from base, the page's own address."""
    reader = _Page(base)
    reader.feed(page)
    reader.close()
    reader.flush()
    text = ""
    for i, (part, item) in enumerate(reader.parts):
        text += ("" if not i else "\n" if item and reader.parts[i - 1][1] else "\n\n") + part
    return text + "\n"
