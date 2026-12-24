"""GlosaClient.import_pageindex on a library in pageindex 0.8.13's on-disk format."""

from __future__ import annotations

import json
import os
import threading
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
        {"createdAt": "0001-01-01T00:00:00+14:00"},
        {"createdAt": "9999-12-31T23:59:59-14:00"},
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


def test_a_page_that_is_cut_is_named(store_dir: Path, tmp_path: Path) -> None:
    client = GlosaClient(index={"storage_path": str(store_dir)}, limits={"max_page_chars": 1000})
    pages = [{"page_index": 1, "markdown": "one"}, {"page_index": 2, "markdown": "x" * 1001}]
    done = client.import_pageindex(_library(tmp_path / "pi", pages=pages))["imported"]
    assert client.get_document(done[0]["doc_id"])["truncated_pages"] == [2]


def test_two_imports_at_once_share_the_work(store_dir: Path, tmp_path: Path) -> None:
    ids = [f"pi-{n:032x}" for n in range(12)]
    for doc_id in ids:
        _library(tmp_path / "pi", doc_id)
    start = threading.Barrier(2)
    results: list = []

    def run() -> None:
        client = GlosaClient(index={"storage_path": str(store_dir)})
        start.wait()
        results.append(client.import_pageindex(tmp_path / "pi"))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 2 and not any(r["failed"] for r in results)
    assert sorted(d["source_id"] for r in results for d in r["imported"]) == ids
    assert all(len(r["imported"]) + len(r["skipped"]) == len(ids) for r in results)


@pytest.mark.parametrize("damaged", [b"", b"{}", b"null", b'{"id": "another"}'])
def test_a_damaged_record_is_read_from_the_manifest(client, tmp_path: Path, damaged: bytes) -> None:
    root = _library(tmp_path / "pi")
    record = root / "docs" / ID / "doc.json"
    info = json.loads(record.read_text(encoding="utf-8"))
    record.write_bytes(damaged)
    assert len(client.import_pageindex(root)["failed"]) == 1
    (root / "manifest.json").write_text(json.dumps({"docs": {ID: info}}), encoding="utf-8")
    assert [d["source_id"] for d in client.import_pageindex(root)["imported"]] == [ID]


@pytest.mark.parametrize(
    "wrong",
    [
        {"name": 3},
        {"status": None},
        {"createdAt": 5},
        {"description": 5},
        {"folderId": 4},
        {"mode": 3},
        {"metadata": [1]},
        {"pageNum": -1},
        {"pageNum": True},
        {"pageNum": "2"},
    ],
)
def test_a_record_that_pageindex_would_not_use_is_read_from_the_manifest(
    client, tmp_path: Path, wrong: dict
) -> None:
    root = _library(tmp_path / "pi")
    record = root / "docs" / ID / "doc.json"
    info = json.loads(record.read_text(encoding="utf-8"))
    (root / "manifest.json").write_text(json.dumps({"docs": {ID: info}}), encoding="utf-8")
    record.write_text(json.dumps({**info, **wrong}), encoding="utf-8")
    done = client.import_pageindex(root)["imported"]
    assert [d["name"] for d in done] == ["report.pdf"]


@pytest.mark.skipif(os.name != "posix", reason="needs symbolic links")
def test_the_manifest_is_found_when_the_documents_are_linked(client, tmp_path: Path) -> None:
    root = _library(tmp_path / "pi")
    record = root / "docs" / ID / "doc.json"
    (root / "manifest.json").write_text(
        json.dumps({"docs": {ID: json.loads(record.read_text(encoding="utf-8"))}}), encoding="utf-8"
    )
    record.write_bytes(b"")
    (root / "docs").rename(tmp_path / "elsewhere")
    (root / "docs").symlink_to(tmp_path / "elsewhere")
    assert len(client.import_pageindex(root)["imported"]) == 1


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
@pytest.mark.parametrize("name", ["doc", "pages", "tree"])
def test_a_folder_in_the_place_of_a_file_leaves_no_file_open(client, tmp_path: Path, name: str) -> None:
    root = _library(tmp_path / "pi")
    path = root / "docs" / ID / f"{name}.json"
    path.unlink()
    path.mkdir()
    client.import_pageindex(root)
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        assert len(client.import_pageindex(root)["failed"]) == 1
    assert len(os.listdir("/proc/self/fd")) == before


def test_a_node_that_ends_before_its_children_is_widened(client, tmp_path: Path) -> None:
    child = {"title": "B", "node_id": "0001", "start_index": 2, "end_index": 2, "summary": "T"}
    tree = [{"title": "A", "node_id": "0000", "start_index": 1, "end_index": 1, "summary": "S", "nodes": [child]}]
    done = client.import_pageindex(_library(tmp_path / "pi", tree=tree))["imported"]
    node = client.get_tree(done[0]["doc_id"])[0]
    assert (node["start_index"], node["end_index"]) == (1, 2)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("name", ["doc", "pages", "tree"])
def test_a_named_pipe_is_reported_and_not_waited_for(client, tmp_path: Path, name: str) -> None:
    bad = "pi-" + "a" * 32
    root = _library(_library(tmp_path / "pi"), bad)
    path = root / "docs" / bad / f"{name}.json"
    path.unlink()
    os.mkfifo(path)
    out = client.import_pageindex(root)
    assert [d["source_id"] for d in out["imported"]] == [ID]
    assert "not a regular file" in out["failed"][0]["error"]


def test_no_library(client: GlosaClient, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        client.import_pageindex(tmp_path)
