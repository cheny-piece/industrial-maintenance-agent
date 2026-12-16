import hashlib
import json

import numpy as np
import pytest

from app import retrieval
from scripts import evaluate_retrieval


class FakeEmbedding:
    def embed(self, texts):
        for text in texts:
            yield np.array([1.0, 0.0] if "vibration" in text else [0.0, 1.0])


def test_search_returns_traceable_page_and_rejects_stale_index(tmp_path, monkeypatch):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"fixture-pdf-content")
    monkeypatch.setattr(retrieval, "PDF_PATH", pdf)
    index = tmp_path / "index"
    index.mkdir()
    chunks = [
        {"chunk_id": "p12-c1", "page_number": 12, "text": "excessive vibration",
         "text_hash": hashlib.sha256(b"excessive vibration").hexdigest()},
        {"chunk_id": "p9-c1", "page_number": 9, "text": "inspection",
         "text_hash": hashlib.sha256(b"inspection").hexdigest()},
    ]
    (index / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (index / "meta.json").write_text(json.dumps({
        "model_name": retrieval.MODEL_NAME,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "chunk_count": 2,
        "chunk_size": retrieval.CHUNK_SIZE,
        "index_version": retrieval.INDEX_VERSION,
    }), encoding="utf-8")
    np.save(index / "vectors.npy", np.eye(2, dtype=np.float32))

    matches = retrieval.search("vibration", index_dir=index, embedder=FakeEmbedding())
    assert matches[0]["chunk_id"] == "p12-c1"
    assert matches[0]["page_number"] == 12
    assert matches[0]["score"] == pytest.approx(1.0)
    assert matches[0]["source_url"] == retrieval.PDF_SOURCE_URL
    assert retrieval.evidence_source_valid(matches[0], pdf)
    assert not retrieval.evidence_source_valid({**matches[0], "source_pdf_sha256": "wrong"}, pdf)

    changed = [dict(item) for item in chunks]
    changed[0]["text"] = "changed manual text"
    (index / "chunks.json").write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希不符"):
        retrieval.search("vibration", index_dir=index, embedder=FakeEmbedding())
    (index / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="重建索引"):
        retrieval.search("vibration", index_dir=index, embedder=FakeEmbedding())


def test_adjacent_symptom_table_is_excluded():
    layout = "Symptom C: Excessive vibration levels".ljust(60) + "Symptom D: Excessive shaft movement\n"
    layout += "Loose bearing fit".ljust(60) + "Excessive endplay\n"
    text = retrieval._vibration_column(layout)
    assert "Loose bearing fit" in text
    assert "Excessive endplay" not in text


def test_search_filters_results_below_min_score(tmp_path, monkeypatch):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"fixture-pdf-content")
    monkeypatch.setattr(retrieval, "PDF_PATH", pdf)
    index = tmp_path / "index"
    index.mkdir()
    chunks = [
        {"chunk_id": "p12-c1", "page_number": 12, "text": "excessive vibration",
         "text_hash": hashlib.sha256(b"excessive vibration").hexdigest()},
        {"chunk_id": "p9-c1", "page_number": 9, "text": "inspection",
         "text_hash": hashlib.sha256(b"inspection").hexdigest()},
    ]
    (index / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (index / "meta.json").write_text(json.dumps({
        "model_name": retrieval.MODEL_NAME,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "chunk_count": 2,
        "chunk_size": retrieval.CHUNK_SIZE,
        "index_version": retrieval.INDEX_VERSION,
    }), encoding="utf-8")
    np.save(index / "vectors.npy", np.eye(2, dtype=np.float32))

    assert retrieval.search("unrelated query", min_score=0.65, index_dir=index, embedder=FakeEmbedding())
    assert retrieval.search("unrelated query", min_score=1.1, index_dir=index, embedder=FakeEmbedding()) == []


def test_evaluate_retrieval_reports_in_scope_and_out_of_scope_pass():
    def fake_search(query, top_k=4, min_score=0.65):
        if any(term in query for term in ("PostgreSQL", "financial", "剩余寿命", "天气")):
            return []
        if "温度" in query or "temperature" in query:
            return [{"page_number": 11, "score": 0.77}]
        if "Monitoring" in query:
            return [{"page_number": 9, "score": 0.77}]
        return [{"page_number": 12, "score": 0.77}]

    report = evaluate_retrieval.evaluate(
        min_score=0.65, top_k=4, search_fn=fake_search, question_search_fn=fake_search
    )
    assert report["automatic_pass"]
    assert all(r["pass"] for r in report["in_scope"])
    assert all(r["pass"] for r in report["in_scope_chinese"])
    assert all(r["pass"] for r in report["out_of_scope"])


def test_normalize_query_gates_prohibited_and_unmapped_chinese_queries():
    assert "excessive vibration" in retrieval.normalize_query("样本振动偏高，该检查什么？")
    assert "excessive temperature" in retrieval.normalize_query("轴承温度过高怎么办？")
    assert retrieval.normalize_query("轴承剩余寿命还有多久？") == ""
    assert retrieval.normalize_query("今天北京天气怎么样？") == ""


def test_hybrid_search_boosts_exact_keyword_match(tmp_path, monkeypatch):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"fixture-pdf-content")
    monkeypatch.setattr(retrieval, "PDF_PATH", pdf)
    index = tmp_path / "index"
    index.mkdir()
    chunks = [
        {"chunk_id": "p9-c1", "page_number": 9, "text": "general monitoring overview",
         "text_hash": hashlib.sha256(b"general monitoring overview").hexdigest()},
        {"chunk_id": "p12-c1", "page_number": 12, "text": "Table 1c excessive vibration levels",
         "text_hash": hashlib.sha256(b"Table 1c excessive vibration levels").hexdigest()},
    ]
    (index / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (index / "meta.json").write_text(json.dumps({
        "model_name": retrieval.MODEL_NAME,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "chunk_count": 2,
        "chunk_size": retrieval.CHUNK_SIZE,
        "index_version": retrieval.INDEX_VERSION,
    }), encoding="utf-8")
    # Give p9-c1 slightly higher dense score, while p12-c1 has exact BM25 match on Table 1c.
    np.save(index / "vectors.npy", np.array([[0.9, 0.4358899], [0.85, 0.5267827]], dtype=np.float32))

    class FixedQuery:
        def embed(self, texts):
            for _ in texts:
                yield np.array([1.0, 0.0], dtype=np.float32)

    matches = retrieval.search("Table 1c", top_k=2, min_score=0.65, index_dir=index, embedder=FixedQuery())
    assert matches[0]["chunk_id"] == "p12-c1"
    assert matches[0]["bm25_score"] > 0
    assert matches[0]["rrf_score"] > matches[1]["rrf_score"]
