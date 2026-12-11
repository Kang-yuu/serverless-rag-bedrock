"""사용자가 채점한 RAG vs No-RAG 평가 CSV를 집계한다. 비율에는 항상 "n/30"을 함께 적는다.

python scripts/e2_quality.py results/<ts>_e2_no_rag/rag_vs_no_rag_for_review_confirm.csv
python scripts/e2_quality.py results/<ts>_e2_micro/lite_vs_micro_for_review_confirm.csv lite micro
(두 비교 대상의 열 이름 접두어. 기본 rag no_rag. 원본 검토용 파일 = 같은 이름에서 _confirm을 뺀 것)
결과: results/<ts>_e2_quality/ summary.json, summary.md, per_question.csv
"""
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["정답", "부분 정답", "오답"]


def col(row, prefix):
    return next(v.strip() for k, v in row.items() if k.startswith(prefix))


A, B = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("rag", "no_rag")


def table(rows, key=None):
    groups = {"전체": rows} if key is None else {
        f"{key}={g}": [r for r in rows if r[key] == g] for g in sorted({r[key] for r in rows})}
    out = {}
    for g, rs in groups.items():
        n = len(rs)
        out[g] = {"n": n, **{f"{m}_{lab}": f"{c}/{n} ({c / n:.3f})" for m in (A, B)
                             for lab in LABELS for c in [sum(r[m] == lab for r in rs)]}}
    return out


if __name__ == "__main__":
    src = Path(sys.argv[1])
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    for r in rows:
        r[A], r[B] = col(r, f"{A}_평가"), col(r, f"{B}_평가")
        assert r[A] in LABELS and r[B] in LABELS, (r["qid"], r[A], r[B])
    assert len(rows) == 30
    # 원본 검토용 파일과 답변 열이 같은지(편집 중 변형 확인)
    orig = {r["qid"]: r for r in csv.DictReader(open(src.with_name(src.name.replace("_confirm", "")), encoding="utf-8-sig"))}
    changed = [(r["qid"], k) for r in rows for k in ("question", "gold_answer", f"{A}_answer", f"{B}_answer")
               if r[k] != orig[r["qid"]][k]]
    pair = Counter((r[A], r[B]) for r in rows)
    out = {"source": src.resolve().relative_to(ROOT).as_posix(), "changed_cells_vs_original": changed,
           "overall": table(rows), "by_qtype": table(rows, "qtype"), "by_has_table": table(rows, "has_table"),
           f"pair_{A}_x_{B}": {f"{a} / {b}": f"{c}/30" for (a, b), c in sorted(pair.items())}}
    d = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e2_quality_{A}_vs_{B}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(d / "per_question.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "qtype", "has_table", A, B, "메모"])
        for r in rows:
            w.writerow([r["qid"], r["qtype"], r["has_table"], r[A], r[B], r.get("메모", "")])
    print("->", d)
