"""Page-aware local retrieval over the SKF troubleshooting chapter."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "data" / "raw" / "skf-troubleshooting.pdf"
INDEX_DIR = ROOT / "indexes" / "skf"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
PDF_SOURCE_URL = "https://cdn.skfmediahub.skf.com/api/public/093168a92d25cc46/pdf_preview_medium/093168a92d25cc46_pdf_preview_medium.pdf"
VIBRATION_QUERY = "Symptom C excessive vibration levels possible causes and solutions"
START_PAGE = 8
END_PAGE = 26
CHUNK_SIZE = 2500
OVERLAP = 200
INDEX_VERSION = 2
DEFAULT_TOP_K = 4
MIN_SCORE = 0.65

PROHIBITED_QUERY_TERMS = (
    "剩余寿命",
    "寿命",
    "确定故障根因",
    "确定根因",
    "remaining useful life",
    "exact root cause",
)

CHINESE_DOMAIN_MAP = (
    (("振动", "振幅", "震动", "rms"), "Symptom C excessive vibration levels possible causes and solutions"),
    (("温度", "发热", "过热", "温升"), "Bearing excessive temperature causes and troubleshooting"),
    (("噪声", "噪音", "异响", "声音"), "Symptom B excessive noise monitoring vibration"),
    (("润滑", "缺油", "油脂"), "lubrication bearing troubleshooting excessive vibration"),
    (("松动", "配合", "安装", "间隙"), "loose bearing fit mounting troubleshooting"),
    (("对中", "不平衡", "偏心"), "misalignment unbalance excessive vibration"),
)


def is_prohibited_query(query: str) -> bool:
    lowered = query.lower()
    return any(term in lowered for term in PROHIBITED_QUERY_TERMS)


def normalize_query(query: str) -> str:
    """Map supported Chinese bearing-maintenance queries to controlled English terms."""
    cleaned = query.strip()
    if is_prohibited_query(cleaned):
        return ""
    if not re.search(r"[\u4e00-\u9fff]", cleaned):
        return cleaned
    mapped = [eng for keys, eng in CHINESE_DOMAIN_MAP if any(k in cleaned.lower() for k in keys)]
    return " ".join(dict.fromkeys(mapped))


def search_for_question(query: str, top_k: int = DEFAULT_TOP_K, min_score: float = MIN_SCORE,
                        index_dir: Path = INDEX_DIR, embedder=None) -> list[dict]:
    """Retrieve manual chunks for a controlled English or supported Chinese query."""
    normalized = normalize_query(query)
    if not normalized:
        return []
    return search(normalized, top_k=top_k, min_score=min_score, index_dir=index_dir, embedder=embedder)


def evidence_hash_valid(item: dict) -> bool:
    text = item.get("text")
    digest = item.get("text_hash")
    return (isinstance(text, str) and isinstance(digest, str)
            and hashlib.sha256(text.encode("utf-8")).hexdigest() == digest)


def evidence_source_valid(item: dict, pdf_path=None) -> bool:
    path = pdf_path or PDF_PATH
    return (item.get("source_url") == PDF_SOURCE_URL
            and isinstance(item.get("source_pdf_sha256"), str)
            and path.is_file()
            and item["source_pdf_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest())


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_scores(query: str, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    query_terms = _tokenize(query)
    n_docs = len(chunks)
    if not query_terms or n_docs == 0:
        return np.zeros(n_docs, dtype=np.float32)
    doc_tokens = [_tokenize(item["text"]) for item in chunks]
    avgdl = sum(len(toks) for toks in doc_tokens) / n_docs
    if avgdl == 0:
        return np.zeros(n_docs, dtype=np.float32)
    doc_freqs = Counter(term for toks in doc_tokens for term in set(toks))
    scores = np.zeros(n_docs, dtype=np.float32)
    for idx, toks in enumerate(doc_tokens):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs[term]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1.0)) / denom
        scores[idx] = score
    return scores


def _vibration_column(layout: str) -> str:
    boundary = next((line.find("Symptom D") for line in layout.splitlines() if "Symptom D" in line), -1)
    if boundary < 0 or "Symptom C" not in layout:
        raise ValueError("SKF PDF 第 12 页表格布局已变化，请检查切分")
    return " ".join(" ".join(line[:boundary] for line in layout.splitlines()).split())


def extract_chunks(pdf_path: Path = PDF_PATH) -> list[dict]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"缺少 {pdf_path.name}；请从 SKF 官方媒体库下载")
    reader = PdfReader(pdf_path)
    chunks = []
    for page_number in range(START_PAGE, min(END_PAGE, len(reader.pages)) + 1):
        page = reader.pages[page_number - 1]
        if page_number == 12:
            # SKF page 12 has adjacent Symptom C and D tables. The default
            # extractor interleaves both columns, so retain only the left one.
            layout = page.extract_text(extraction_mode="layout") or ""
            text = _vibration_column(layout)
        else:
            text = " ".join((page.extract_text() or "").split())
        if not text:
            continue
        start = 0
        chunk_number = 0
        while start < len(text):
            part = text[start : start + CHUNK_SIZE]
            chunk_number += 1
            chunks.append({
                "chunk_id": f"skf-p{page_number:03d}-c{chunk_number:02d}",
                "title": "SKF bearing inspection and troubleshooting",
                "page_number": page_number,
                "text": part,
                "text_hash": hashlib.sha256(part.encode("utf-8")).hexdigest(),
            })
            if start + CHUNK_SIZE >= len(text):
                break
            start += CHUNK_SIZE - OVERLAP
    if not chunks:
        raise ValueError("SKF PDF 指定章节未能提取文字")
    return chunks


def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(ROOT / "models"))


def build_index(index_dir: Path = INDEX_DIR, pdf_path: Path = PDF_PATH, embedder=None) -> int:
    chunks = extract_chunks(pdf_path)
    model = embedder or _embedder()
    vectors = np.asarray(list(model.embed([item["text"] for item in chunks])), dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(chunks) or not np.isfinite(vectors).all():
        raise ValueError("embedding 输出与手册片段不匹配")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("embedding 包含零向量")
    vectors /= norms
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "meta.json").write_text(json.dumps({
        "model_name": MODEL_NAME,
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "chunk_count": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "index_version": INDEX_VERSION,
    }), encoding="utf-8")
    return len(chunks)


def search(query: str, top_k: int = DEFAULT_TOP_K, min_score: float = MIN_SCORE,
           index_dir: Path = INDEX_DIR, embedder=None) -> list[dict]:
    if not query.strip() or len(query) > 300:
        raise ValueError("查询应为 1 到 300 字")
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    if (meta["model_name"] != MODEL_NAME or meta["pdf_sha256"] != hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
            or meta.get("chunk_size") != CHUNK_SIZE or meta.get("index_version") != INDEX_VERSION):
        raise ValueError("手册或 embedding 模型已变化，请重建索引")
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    vectors = np.load(index_dir / "vectors.npy", allow_pickle=False)
    if len(chunks) != len(vectors) or meta["chunk_count"] != len(chunks):
        raise ValueError("检索索引不完整，请重建")
    if not all(isinstance(item, dict) and evidence_hash_valid(item) for item in chunks):
        raise ValueError("手册片段文本与哈希不符，请重建索引")
    model = embedder or _embedder()
    query_vector = np.asarray(next(iter(model.embed([query]))), dtype=np.float32)
    query_norm = np.linalg.norm(query_vector)
    if not np.isfinite(query_norm) or query_norm == 0:
        raise ValueError("查询 embedding 无效")
    query_vector /= query_norm
    scores = vectors @ query_vector
    bm25 = _bm25_scores(query, chunks)
    dense_ranks = np.empty(len(chunks), dtype=np.int64)
    dense_ranks[np.argsort(scores)[::-1]] = np.arange(1, len(chunks) + 1)
    rrf = 1.0 / (60.0 + dense_ranks)
    if np.any(bm25 > 0):
        bm25_ranks = np.empty(len(chunks), dtype=np.int64)
        bm25_ranks[np.argsort(bm25)[::-1]] = np.arange(1, len(chunks) + 1)
        rrf = np.where(bm25 > 0, rrf + 1.0 / (60.0 + bm25_ranks), rrf)
    order = sorted(
        (i for i in range(len(chunks)) if float(scores[i]) >= min_score),
        key=lambda i: (float(rrf[i]), float(scores[i])),
        reverse=True,
    )[:top_k]
    return [{**chunks[int(i)], "score": float(scores[i]), "bm25_score": float(bm25[i]),
             "rrf_score": float(rrf[i]), "source_url": PDF_SOURCE_URL,
             "source_pdf_sha256": meta["pdf_sha256"]}
            for i in order]


def search_vibration(min_score: float = MIN_SCORE) -> list[dict]:
    """Retrieve the manual evidence for the fixed MVP vibration workflow."""
    candidates = search(VIBRATION_QUERY, top_k=100, min_score=min_score)
    symptom = [item for item in candidates if item["page_number"] == 12]
    monitoring = [item for item in candidates if item["page_number"] == 9 and "Monitoring noise and vibration" in item["text"]]
    return symptom[:1] + monitoring[:1]
