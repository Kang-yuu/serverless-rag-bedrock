"""E1 검색 정확도 채점: Hit@1/3/5, MRR@5, page-hit. 전체 / qtype별 / has_table별.

python src/evaluate.py bm25            # 로컬 어휘 기준선 (AWS 호출 없음)
python src/evaluate.py dense           # data/emb_*.npy 필요 (src/embed.py로 생성)
결과: results/<타임스탬프>_e1_<retriever>/ (summary.json, per_question.csv)
"""
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import BM25, cosine_topk, rrf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STRATEGIES = ["A", "B500", "B1000"]
KS = [1, 3, 5]
norm = lambda s: re.sub(r"\s+", "", s)


EVAL_CSV = ROOT / "data/eval_questions_v2.csv"


def load_questions():
    return list(csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig")))


def load_chunks(strategy):
    return [json.loads(l) for l in open(ROOT / f"data/chunks_{strategy}.jsonl", encoding="utf-8")]


def phrases(q):
    """gold_text를 `|`로 나눈 문구 목록(공백 제거)."""
    return [norm(x) for x in q["gold_text"].split("|") if x.strip()]


def score(questions, chunks, ranked):
    """ranked: 질문별 [(chunk index, score)] (길이 >= max(KS)). 문항별 결과 목록.
    rank: 문구가 하나라도 든 첫 조각 순위(Hit, MRR) / full_rank: 상위 r개 안에서 모든 문구가 찾아지는 최소 r(Full-Hit)."""
    rows = []
    for q, hits in zip(questions, ranked):
        ph = phrases(q)
        gold_pages = {int(x) for x in re.findall(r"\d+", q["gold_pages"])}
        top = [chunks[i] for i, _ in hits[: max(KS)]]
        texts = [norm(c["text"]) for c in top]
        first = next((r + 1 for r, t in enumerate(texts) if any(p in t for p in ph)), None)
        full = next((r + 1 for r in range(len(texts)) if all(any(p in t for t in texts[: r + 1]) for p in ph)), None)
        first_page = next((r + 1 for r, c in enumerate(top) if gold_pages & set(c["pdf_pages"])), None)
        rows.append({
            "qid": q["qid"], "qtype": q["qtype"], "has_table": q["has_table"], "n_phrases": len(ph),
            "rank": first, "full_rank": full, "page_rank": first_page,
            "top5": [chunks[i]["chunk_id"] for i, _ in hits[: max(KS)]],
            "scores": [round(s, 4) for _, s in hits[: max(KS)]],
        })
    return rows


def metrics(rows):
    n = len(rows)
    out = {"n": n}
    for k in KS:
        out[f"hit@{k}"] = round(sum(r["rank"] is not None and r["rank"] <= k for r in rows) / n, 4)
        out[f"full_hit@{k}"] = round(sum(r["full_rank"] is not None and r["full_rank"] <= k for r in rows) / n, 4)
        out[f"page_hit@{k}"] = round(sum(r["page_rank"] is not None and r["page_rank"] <= k for r in rows) / n, 4)
    out["mrr@5"] = round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 4)
    return out


def grouped(rows):
    res = {"all": metrics(rows)}
    for key in ("qtype", "has_table"):
        for v in sorted({r[key] for r in rows}):
            res[f"{key}={v}"] = metrics([r for r in rows if r[key] == v])
    res["multi_phrase"] = metrics([r for r in rows if r["n_phrases"] > 1])  # Hit와 Full-Hit가 갈리는 문항
    return res


def retrieve(retriever, strategy, questions, chunks, k):
    if retriever == "bm25":
        bm = BM25([c["text"] for c in chunks])
        return [bm.topk(q["question"], k) for q in questions]
    mat = np.load(ROOT / f"data/emb_{strategy}.npy")
    qmat = np.load(ROOT / "data/emb_questions.npy")
    assert len(mat) == len(chunks) and len(qmat) == len(questions)
    if retriever == "dense":
        return [cosine_topk(qv, mat, k) for qv in qmat]
    assert retriever == "hybrid", retriever
    bm = BM25([c["text"] for c in chunks])
    return [rrf([(mat @ qv).tolist(), bm.scores(q["question"])], k, rrf_k=60) for q, qv in zip(questions, qmat)]


def main(retrievers, allow_unverified=False):
    """retrievers 여러 개면 한 폴더(results/<ts>_e1_compare)에 retriever별 summary와 per_question을 함께 저장."""
    if len(retrievers) > 1:
        questions = load_questions()
        unverified = [q["qid"] for q in questions if q["verified"].strip().upper() != "Y"]
        if unverified and not allow_unverified:
            raise SystemExit(f"검수 안 된 문항 {len(unverified)}개. 정식 측정은 verified=Y 필요")
        out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e1_compare{'_unverified' if unverified else ''}"
        out_dir.mkdir(parents=True)
        summary, all_rows = {}, []
        for r in retrievers:
            summary[r] = {}
            for s in STRATEGIES:
                chunks = load_chunks(s)
                rows = score(questions, chunks, retrieve(r, s, questions, chunks, max(KS)))
                summary[r][s] = grouped(rows)
                all_rows += [{"retriever": r, "strategy": s, **x} for x in rows]
                a = summary[r][s]["all"]
                print(f"{r:6} {s:6} " + " ".join(f"{k}={a[k]:.3f}" for k in
                      ["hit@1", "hit@3", "hit@5", "full_hit@1", "full_hit@3", "full_hit@5", "mrr@5"]))
        (out_dir / "summary.json").write_text(json.dumps(
            {"retrievers": retrievers, "rrf_k": 60, "bm25": "어절 내부 글자 bigram, k1=1.5, b=0.75",
             "eval_csv": EVAL_CSV.name, "unverified": unverified, "ts": datetime.now().isoformat(),
             "metrics": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
        with open(out_dir / "per_question.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f"-> {out_dir}")
        return
    retriever = retrievers[0]
    questions = load_questions()
    unverified = [q["qid"] for q in questions if q["verified"].strip().upper() != "Y"]
    if unverified and not allow_unverified:
        raise SystemExit(f"검수 안 된 문항 {len(unverified)}개({unverified[:5]}...). 정식 측정은 verified=Y 필요. "
                         "예비 측정은 --unverified")
    tag = "_unverified" if unverified else ""
    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e1_{retriever}{tag}"
    out_dir.mkdir(parents=True)
    summary, all_rows = {}, []
    for s in STRATEGIES:
        chunks = load_chunks(s)
        rows = score(questions, chunks, retrieve(retriever, s, questions, chunks, max(KS)))
        summary[s] = grouped(rows)
        all_rows += [{"strategy": s, **r} for r in rows]
        a = summary[s]["all"]
        print(f"{retriever:5} {s:6} " + " ".join(f"{k}={a[k]:.3f}" for k in
              ["hit@1", "hit@3", "hit@5", "full_hit@1", "full_hit@3", "full_hit@5", "mrr@5"]))
    (out_dir / "summary.json").write_text(json.dumps(
        {"retriever": retriever, "eval_csv": EVAL_CSV.name, "unverified": unverified,
         "ts": datetime.now().isoformat(), "metrics": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    with open(out_dir / "per_question.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    # 채점 자체 확인
    q = {"qid": "T", "qtype": "x", "has_table": "N", "gold_text": "최대 720 만원|2년간", "gold_pages": "24"}
    cs = [{"chunk_id": "c0", "text": "무관", "pdf_pages": [30]},
          {"chunk_id": "c1", "text": "최대720만원 지원", "pdf_pages": [24]},
          {"chunk_id": "c2", "text": "근로자에게 2년 간", "pdf_pages": [24]}]
    m = metrics(score([q], cs, [[(1, .9), (0, .5), (2, .1)]]))
    assert m["hit@1"] == 1 and m["full_hit@1"] == 0 and m["full_hit@3"] == 1  # 문구가 다른 조각에 나뉘어도 Full-Hit
    m = metrics(score([q], cs, [[(0, .9), (1, .5), (2, .1)]]))
    assert m["mrr@5"] == 0.5 and m["hit@1"] == 0
    args = sys.argv[1:]
    main([a for a in args if not a.startswith("--")] or ["bm25"], "--unverified" in args)
