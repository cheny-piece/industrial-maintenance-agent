"""Evaluate SKF manual retrieval across in-scope, out-of-scope, and cross-lingual queries."""

import json
from pathlib import Path

from app.retrieval import DEFAULT_TOP_K, MIN_SCORE, VIBRATION_QUERY, search, search_for_question


OUT = Path(__file__).resolve().parents[1] / "logs" / "retrieval_evaluation.json"

IN_SCOPE_QUERIES = [
    {"query": VIBRATION_QUERY, "expected_pages": [12]},
    {"query": "Table 1c excessive vibration", "expected_pages": [12]},
    {"query": "What should be checked when bearing vibration is elevated?", "expected_pages": [8, 9, 12]},
    {"query": "Monitoring noise and vibration in rolling bearings", "expected_pages": [9]},
    {"query": "Bearing excessive temperature causes and troubleshooting", "expected_pages": [10, 11, 23]},
]

IN_SCOPE_CHINESE_QUERIES = [
    {"query": "样本振动偏高，按手册应该优先排查哪些原因和检查项？", "expected_pages": [12]},
    {"query": "轴承温度过高应该检查什么？", "expected_pages": [10, 11, 23]},
]

OUT_OF_SCOPE_QUERIES = [
    {"query": "How to configure a PostgreSQL database connection pool?"},
    {"query": "Quarterly financial revenue forecast for retail stores"},
    {"query": "这台设备的精确剩余寿命是多少小时？"},
    {"query": "今天北京天气怎么样？"},
]


def evaluate(min_score: float = MIN_SCORE, top_k: int = DEFAULT_TOP_K,
             search_fn=search, question_search_fn=search_for_question) -> dict:
    """Evaluate retrieval precision and rejection behavior across English and Chinese queries."""
    in_scope_results = []
    for item in IN_SCOPE_QUERIES:
        matches = search_fn(item["query"], top_k=top_k, min_score=min_score)
        pages = [m["page_number"] for m in matches]
        top_score = matches[0]["score"] if matches else None
        hit = any(p in item["expected_pages"] for p in pages)
        in_scope_results.append({
            "query": item["query"],
            "expected_pages": item["expected_pages"],
            "returned_pages": pages,
            "top_score": round(top_score, 4) if top_score is not None else None,
            "pass": bool(matches) and hit,
        })

    chinese_in_scope_results = []
    for item in IN_SCOPE_CHINESE_QUERIES:
        matches = question_search_fn(item["query"], top_k=top_k, min_score=min_score)
        pages = [m["page_number"] for m in matches]
        top_score = matches[0]["score"] if matches else None
        hit = any(p in item["expected_pages"] for p in pages)
        chinese_in_scope_results.append({
            "query": item["query"],
            "expected_pages": item["expected_pages"],
            "returned_pages": pages,
            "top_score": round(top_score, 4) if top_score is not None else None,
            "pass": bool(matches) and hit,
        })

    out_of_scope_results = []
    for item in OUT_OF_SCOPE_QUERIES:
        filtered = question_search_fn(item["query"], top_k=top_k, min_score=min_score)
        out_of_scope_results.append({
            "query": item["query"],
            "returned_count": len(filtered),
            "pass": len(filtered) == 0,
        })

    in_scope_pass = all(r["pass"] for r in in_scope_results)
    chinese_pass = all(r["pass"] for r in chinese_in_scope_results)
    out_of_scope_pass = all(r["pass"] for r in out_of_scope_results)
    return {
        "min_score": min_score,
        "top_k": top_k,
        "in_scope": in_scope_results,
        "in_scope_chinese": chinese_in_scope_results,
        "out_of_scope": out_of_scope_results,
        "automatic_pass": in_scope_pass and chinese_pass and out_of_scope_pass,
    }


def main() -> None:
    report = evaluate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
