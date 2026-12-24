"""GlosaClient.import_pageindex on a library in pageindex 0.8.13's on-disk format."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from glosa import GlosaClient, NotFoundError
from glosa.store import INFO_KEYS

ID = "pi-" + "0123456789abcdef" * 2
TREE = [
    {
        "title": "1 Intro",
        "node_id": "0000",
        "start_index": 1,
        "end_index": 2,
        "key_items": ["Aim"],
        "summary": "S",
        "nodes": [
            {
                "title": "1.1 Aim",
                "node_id": "0001",
                "start_index": 2,
                "end_index": 2,
                "summary": "T",
            }
        ],
    }
]


def _library(root: Path, doc_id: str = ID, tree=TREE, pages=None, **meta) -> Path:
    folder = root / "docs" / doc_id
    folder.mkdir(parents=True)
    if pages is None:
        pages = [{"page_index": 1, "markdown": "one"}, {"page_index": 2, "markdown": "two"}]
    info = {
        "id": doc_id,
        "name": "report.pdf",
        "description": "D",
        "status": "completed",
        "createdAt": "2026-01-02T03:04:05",
        "pageNum": 2,
        "folderId": None,
        "metadata": {"a": 1},
        "mode": "flash",
    }
    for name, value in (("tree", tree), ("pages", pages), ("doc", {**info, **meta})):
        (folder / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    return root


@pytest.fixture
def client(store_dir: Path) -> GlosaClient:
    return GlosaClient(index={"storage_path": str(store_dir)})


def test_import_keeps_everything_and_is_repeatable(client: GlosaClient, tmp_path: Path) -> None:
    root = _library(tmp_path / "pi")
    doc_id = "gl-" + ID[3:]
    assert client.import_pageindex(root) == {
        "imported": [{"source_id": ID, "doc_id": doc_id, "name": "report.pdf"}],
        "skipped": [],
        "failed": [],
    }
    doc = client.get_document(doc_id)
    assert (doc["indexed_by"], doc["empty_pages"]) == ("pageindex", [])
    assert {k: v for k, v in doc.items() if k not in INFO_KEYS} == {
        "id": doc_id,
        "name": "report.pdf",
        "description": "D",
        "created_at": "2026-01-02T03:04:05.000Z",
        "page_count": 2,
        "mode": "flash",
        "toc_source": "pageindex",
        "metadata": {"a": 1},
    }
    assert client.get_document_structure(doc_id) == TREE
    assert [p["text"] for p in client.get_page_content(doc_id, "1-2")] == ["one", "two"]
    assert client.import_pageindex(root) == {
        "imported": [],
        "skipped": [{"source_id": ID, "doc_id": doc_id}],
        "failed": [],
    }


@pytest.mark.parametrize(
    "change",
    [
        {"tree": [{"title": "a", "start_index": 1, "end_index": 9}]},
        {"tree": ["x"]},
        {"tree": []},
        {"tree": [{"title": 1, "start_index": 1, "end_index": 1}]},
        {"pages": []},
        {"pages": [{"page_index": 2, "markdown": "x"}]},
        {"pageNum": 7},
        {"status": "processing"},
        {"createdAt": "yesterday"},
        {"id": "pi-x"},
        {"metadata": {"a": "x" * 70_000}},
    ],
)
def test_one_bad_document_is_reported_and_does_not_stop_the_others(
    client, tmp_path: Path, change: dict
) -> None:
    bad = "pi-" + "a" * 32
    root = _library(_library(tmp_path / "pi"), bad, **change)
    out = client.import_pageindex(root)
    assert [d["source_id"] for d in out["imported"]] == [ID]
    assert [d["source_id"] for d in out["failed"]] == [bad] and out["failed"][0]["error"]
    assert client.list_documents()["total"] == 1


def test_no_library(client: GlosaClient, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        client.import_pageindex(tmp_path)
