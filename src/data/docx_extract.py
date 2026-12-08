"""Complete extraction of ``Phishing Websites Features.docx``.

Why not only ``python-docx``?  ``Paragraph.text`` silently drops two kinds of
content that matter in this document:

* the feature *rules* (every "Rule: IF ..." body), stored as Office Math
  (OMML, ``m:oMath`` / ``m:eqArr``) equation arrays;
* in-text citations, stored inside ``w:sdt`` content controls.

This module therefore walks ``word/document.xml`` directly (python-docx is
still used for paragraph style names), renders equations row by row and
verifies that every text node (``w:t`` and ``m:t``) in the body was emitted.

Usage (from the project root):
    python -m src.data.docx_extract
"""

from __future__ import annotations

import json
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from docx import Document
from lxml import etree

from src.data.paths import DOCX_EXTRACT_JSON, DOCX_EXTRACT_MD, RAW_DOCX, relpath

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _q(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


@dataclass
class Block:
    index: int
    kind: str  # "paragraph" | "table"
    style: str = ""
    text: str = ""  # visible text; equations rendered inline as [EQ: row1 | row2 ...]
    equations: list[list[str]] = field(default_factory=list)  # rows of each equation array
    field_codes: list[str] = field(default_factory=list)  # hidden Word field instructions
    citations: list[str] = field(default_factory=list)  # visible text of citation controls
    table_rows: list[list[str]] = field(default_factory=list)


@dataclass
class FeatureSection:
    order: int
    category: str  # Heading 3 the feature belongs to
    heading: str  # Heading 4 text
    description: list[str]
    rule_rows: list[str]  # rows of the "Rule: IF" equation array, verbatim
    tables: list[list[list[str]]]


class _Renderer:
    """Render text nodes in document order, remembering which were emitted."""

    def __init__(self) -> None:
        self.emitted: set[str] = set()  # XPaths of emitted text nodes (stable ids)

    def text_of(self, el) -> str:
        out = []
        for node in el.iter(_q(W, "t"), _q(M, "t"), _q(W, "tab"), _q(W, "br")):
            ln = etree.QName(node).localname
            if ln == "t":
                self.emitted.add(node.getroottree().getpath(node))
                out.append(node.text or "")
            elif ln == "tab":
                out.append("\t")
            else:
                out.append("\n")
        return "".join(out)

    def equation_rows(self, omath) -> list[list[str]]:
        arrays = []
        for arr in omath.iter(_q(M, "eqArr")):
            arrays.append([self.text_of(e).strip() for e in arr.findall(_q(M, "e"))])
        if not arrays:  # plain equation without an array
            arrays.append([self.text_of(omath).strip()])
        return arrays

    def paragraph(self, p, index: int, style: str) -> Block:
        block = Block(index=index, kind="paragraph", style=style)
        parts = []
        for child in p:
            ln = etree.QName(child).localname
            if ln in ("oMath", "oMathPara"):
                arrays = self.equation_rows(child)
                block.equations.extend(arrays)
                parts.append(" ".join("[EQ: " + " | ".join(rows) + "]" for rows in arrays))
            elif ln == "sdt":
                txt = self.text_of(child)
                if child.find(f".//{_q(W, 'citation')}") is not None:
                    block.citations.append(txt.strip())
                parts.append(txt)
            else:
                parts.append(self.text_of(child))
        block.text = "".join(parts)
        block.field_codes = [
            (n.text or "").strip() for n in p.iter(_q(W, "instrText")) if (n.text or "").strip()
        ]
        return block


def extract(path: Path = RAW_DOCX) -> dict:
    """Return a dict with every extractable piece of the DOCX."""
    with zipfile.ZipFile(path) as z:
        parts = sorted(z.namelist())
        doc_xml = etree.fromstring(z.read("word/document.xml"))
        core = etree.fromstring(z.read("docProps/core.xml")) if "docProps/core.xml" in parts else None
        biblio_xml = (
            etree.fromstring(z.read("customXml/item1.xml")) if "customXml/item1.xml" in parts else None
        )

    # python-docx only for style names (paragraph style ids -> names)
    pdoc = Document(path)
    style_by_id = {s.style_id: s.name for s in pdoc.styles}

    body = doc_xml.find(_q(W, "body"))
    r = _Renderer()
    blocks: list[Block] = []
    for idx, el in enumerate(body):
        ln = etree.QName(el).localname
        if ln == "p":
            ps = el.find(f"{_q(W, 'pPr')}/{_q(W, 'pStyle')}")
            style = style_by_id.get(ps.get(_q(W, "val")), ps.get(_q(W, "val"))) if ps is not None else "Normal"
            blocks.append(r.paragraph(el, idx, style))
        elif ln == "tbl":
            rows = []
            for tr in el.findall(_q(W, "tr")):
                cells = []
                for tc in tr.findall(_q(W, "tc")):
                    paras = [r.text_of(p).strip() for p in tc.findall(_q(W, "p"))]
                    cells.append(" / ".join(p for p in paras if p))
                rows.append(cells)
            blocks.append(Block(index=idx, kind="table", table_rows=rows))

    # Completeness: every text node in the body must have been emitted.
    all_text_nodes = list(body.iter(_q(W, "t"), _q(M, "t")))
    missed = [n.text for n in all_text_nodes if n.getroottree().getpath(n) not in r.emitted]

    bibliography = []
    if biblio_xml is not None:
        for src in biblio_xml:
            bibliography.append({etree.QName(c).localname: "".join(c.itertext()) for c in src})

    core_props = {}
    if core is not None:
        for c in core:
            core_props[etree.QName(c).localname] = c.text

    element_counts = {
        "paragraphs": sum(1 for b in blocks if b.kind == "paragraph"),
        "tables": sum(1 for b in blocks if b.kind == "table"),
        "omml_equations": len(list(body.iter(_q(M, "oMath")))),
        "citation_controls": len(list(body.iter(_q(W, "citation")))),
        "images_or_drawings": len(list(body.iter(_q(W, "drawing")))) + len(list(body.iter(_q(W, "pict")))),
        "embedded_objects": len(list(body.iter(_q(W, "object")))),
        "text_boxes": len(list(body.iter(_q(W, "txbxContent")))),
        "text_nodes_total": len(all_text_nodes),
        "text_nodes_missed": len(missed),
    }
    return {
        "source": relpath(path),
        "package_parts": parts,
        "core_properties": core_props,
        "element_counts": element_counts,
        "missed_text_nodes": missed,
        "blocks": [asdict(b) for b in blocks],
        "bibliography": bibliography,
    }


def feature_sections(extraction: dict) -> list[FeatureSection]:
    """Group blocks into one section per Heading-4 feature description."""
    sections: list[FeatureSection] = []
    category = ""
    current: FeatureSection | None = None
    for b in extraction["blocks"]:
        if b["kind"] == "table":
            if current is not None:
                current.tables.append(b["table_rows"])
            continue
        style, text = b["style"], b["text"].strip()
        if style == "heading 3" or style == "Heading 3":
            category, current = text, None
            continue
        if style.lower() == "heading 4":
            current = FeatureSection(len(sections) + 1, category, text, [], [], [])
            sections.append(current)
            continue
        if current is None:
            continue
        if b["equations"]:
            for rows in b["equations"]:
                current.rule_rows.extend(rows)
        elif text and style.lower() != "caption":
            current.description.append(text)
    return sections


def _write_markdown(ex: dict, out: Path) -> None:
    ec = ex["element_counts"]
    lines = [
        "# Full extraction of `Phishing Websites Features.docx`",
        "",
        "Auto-generated by `python -m src.data.docx_extract`. **Do not edit by hand.**",
        "This is a verbatim, reading-order dump of the original DOCX (typos preserved).",
        "",
        f"- Source: `{ex['source']}`",
        f"- Package parts: {', '.join('`' + p + '`' for p in ex['package_parts'])}",
        f"- Core properties: {ex['core_properties']}",
        "",
        "## Extraction completeness",
        "",
        "| Element | Count |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in ec.items()]
    lines += [
        "",
        "Equations (OMML) are rendered as `[EQ: row 1 | row 2 | ...]`. Citation content "
        "controls are included inline. Hidden Word field instructions (index entries, "
        "citation fields, caption numbering) are listed under each paragraph as `field:`.",
        "",
        "## Document body (reading order)",
        "",
    ]
    for b in ex["blocks"]:
        if b["kind"] == "table":
            lines.append(f"**[block {b['index']}] TABLE ({len(b['table_rows'])} rows)**")
            lines.append("")
            rows = b["table_rows"]
            width = max(len(r) for r in rows)
            for i, row in enumerate(rows):
                cells = [c.replace("|", "\\|") for c in row] + [""] * (width - len(row))
                lines.append("| " + " | ".join(cells) + " |")
                if i == 0:
                    lines.append("|" + "---|" * width)
            lines.append("")
            continue
        if not b["text"].strip() and not b["field_codes"]:
            continue
        lines.append(f"**[block {b['index']} · {b['style']}]** {b['text'].strip()}")
        for rows in b["equations"]:
            for row in rows:
                lines.append(f"    - EQ row: `{row}`")
        for f in b["field_codes"]:
            lines.append(f"    - field: `{f}`")
        lines.append("")
    lines += ["## Bibliography sources embedded in the DOCX (`customXml/item1.xml`)", ""]
    for s in ex["bibliography"]:
        lines.append("- " + "; ".join(f"{k}: {v}" for k, v in s.items() if k not in ("Guid",)))
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ex = extract(RAW_DOCX)
    DOCX_EXTRACT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(ex)
    payload["feature_sections"] = [asdict(s) for s in feature_sections(ex)]
    DOCX_EXTRACT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown(ex, DOCX_EXTRACT_MD)
    ec = ex["element_counts"]
    print(f"Wrote {relpath(DOCX_EXTRACT_MD)} and {relpath(DOCX_EXTRACT_JSON)}")
    print("  " + ", ".join(f"{k}={v}" for k, v in ec.items()))
    print(f"  feature sections found: {len(payload['feature_sections'])}")
    if ec["text_nodes_missed"]:
        print("  WARNING: some text nodes were not emitted:", ex["missed_text_nodes"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
