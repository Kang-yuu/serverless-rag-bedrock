"""검색 없는 기준선(No-RAG): 평가셋 30문항을 같은 생성 모델(config gen_model_id)에 질문만 넣어 답을 받고,
7단계 RAG 답변(answers_for_review.csv)과 나란히 놓은 평가용 CSV를 만든다.

python scripts/e2_no_rag.py results/<ts>_e2_answers [--dry]
고정 조건: 모델, maxTokens, temperature 미지정(기본값), 질문 문장. 바뀌는 것: 검색 조각 유무(+ 그에 맞춘 시스템 프롬프트).
결과: results/<ts>_e2_no_rag/ answers.jsonl, rag_vs_no_rag_for_review.csv
"""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import bedrock  # noqa: E402

# RAG 프롬프트에서 <자료>에 묶인 규칙(1~3)만 뺐다. 역할 설명과 수치 규칙은 그대로 둔다.
SYSTEM_NO_RAG = """당신은 고용노동부 「2026 한 권으로 통하는 고용노동정책」 안내 도우미입니다.
규칙:
1. 금액·나이·기간 같은 수치는 정확히 적습니다.
2. 확실히 모르면 모른다고 답합니다."""


def ask(question):
    cfg = bedrock.config()
    t0 = time.perf_counter()
    resp = bedrock.client().converse(
        modelId=cfg["gen_model_id"], system=[{"text": SYSTEM_NO_RAG}],
        messages=[{"role": "user", "content": [{"text": f"질문: {question}"}]}],
        inferenceConfig={"maxTokens": cfg.get("gen_max_tokens", 512)})
    u = resp["usage"]
    return {"answer": "".join(b.get("text", "") for b in resp["output"]["message"]["content"]),
            "input_tokens": u["inputTokens"], "output_tokens": u["outputTokens"],
            "ms": round((time.perf_counter() - t0) * 1000), "retries": resp["ResponseMetadata"].get("RetryAttempts", 0),
            "model_id": cfg["gen_model_id"]}


if __name__ == "__main__":
    rag_dir = Path(sys.argv[1])
    rag = list(csv.DictReader(open(rag_dir / "answers_for_review.csv", encoding="utf-8-sig")))
    assert len(rag) == 30, len(rag)
    if "--dry" in sys.argv:
        print(SYSTEM_NO_RAG, "\n---\n질문:", rag[0]["question"])
        sys.exit()
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e2_no_rag"
    out.mkdir(parents=True)
    rows = []
    with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
        for r in rag:
            try:
                a = ask(r["question"])
            except Exception as e:  # 실패도 기록
                a = {"answer": None, "error": f"{type(e).__name__}: {e}"}
            a = {"qid": r["qid"], **a}
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
            rows.append(a)
            print(a["qid"], a.get("ms"), a.get("error", ""))
    with open(out / "rag_vs_no_rag_for_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "qtype", "has_table", "question", "gold_answer",
                    "rag_answer", "rag_sources", "no_rag_answer",
                    "rag_평가(정답/부분 정답/오답)", "no_rag_평가(정답/부분 정답/오답)", "메모"])
        for r, a in zip(rag, rows):
            w.writerow([r["qid"], r["qtype"], r["has_table"], r["question"], r["gold_answer"],
                        r["answer"], r["sources"], a["answer"] or a.get("error"), "", "", ""])
    ok = [a for a in rows if a["answer"] is not None]
    print(json.dumps({"ok": f"{len(ok)}/30", "input_tokens": sum(a["input_tokens"] for a in ok),
                      "output_tokens": sum(a["output_tokens"] for a in ok)}, ensure_ascii=False))
    print("->", out)
