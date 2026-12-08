"""Completeness of the DOCX extraction and the DOCX <-> ARFF feature mapping."""

from __future__ import annotations

import re

import pytest

from src.data.docx_extract import extract, feature_sections
from src.data.feature_metadata import FEATURES
from src.data.load_arff import parse_arff_header
from src.data.paths import RAW_ARFF, RAW_DOCX, TARGET_COLUMN


@pytest.fixture(scope="module")
def ex():
    return extract(RAW_DOCX)


@pytest.fixture(scope="module")
def sections(ex):
    return feature_sections(ex)


def test_every_text_node_extracted(ex):
    assert ex["element_counts"]["text_nodes_total"] > 0
    assert ex["element_counts"]["text_nodes_missed"] == 0, ex["missed_text_nodes"]


def test_no_unextractable_content(ex):
    ec = ex["element_counts"]
    assert ec["images_or_drawings"] == 0
    assert ec["embedded_objects"] == 0
    assert ec["text_boxes"] == 0
    # nothing beyond the main document, styles and bibliography parts
    assert not any(p.startswith(("word/media", "word/embeddings", "word/footnotes",
                                 "word/comments", "word/header", "word/footer"))
                   for p in ex["package_parts"])


def test_all_30_rule_equations_found(ex, sections):
    assert ex["element_counts"]["omml_equations"] == 30
    assert len(sections) == 30
    assert all(len(s.rule_rows) >= 2 for s in sections)


def test_every_rule_row_names_an_outcome(sections):
    pat = re.compile(r"Legitimate|Suspicious|Phish", re.IGNORECASE)
    for s in sections:
        for row in s.rule_rows:
            assert pat.search(row), (s.heading, row)


def test_feature_metadata_covers_every_arff_feature_in_order():
    header = parse_arff_header(RAW_ARFF)
    features = [a for a in header.attributes if a != TARGET_COLUMN]
    assert [f["arff_name"] for f in FEATURES] == features
    assert [f["docx_order"] for f in FEATURES] == list(range(1, 31))


@pytest.mark.parametrize("meta", FEATURES, ids=lambda m: m["arff_name"])
def test_docx_heading_matches_mapped_feature(meta, sections):
    heading = sections[meta["docx_order"] - 1].heading
    assert meta["heading_keyword"].lower() in heading.lower()


def test_port_table_extracted(sections):
    port = sections[10]
    assert len(port.tables) == 1
    table = port.tables[0]
    assert table[0] == ["PORT", "Service", "Meaning", "Preferred Status"]
    assert len(table) == 11


def test_target_not_described_in_docx(ex):
    full = " ".join(b["text"] for b in ex["blocks"] if b["kind"] == "paragraph")
    assert "Result" not in full
