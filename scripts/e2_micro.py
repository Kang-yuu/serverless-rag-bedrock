"""생성 모델 비교: 7단계 RAG(Nova Lite, Lambda)와 같은 30문항·같은 검색 조각·같은 프롬프트에 모델만 Nova Micro로 바꿔 생성한다.

python scripts/e2_micro.py results/<ts>_e2_answers results/<ts>_e2_no_rag/rag_vs_no_rag_for_review_confirm.csv [--dry]
- 검색 조각: Lambda 로그의 retrieved(chunk_id 순서 그대로) -> data/chunks_A.jsonl에서 본문을 가져온다.
- 프롬프트·maxTokens: src/bedrock.py(SYSTEM_PROMPT, build_prompt, generate) 그대로. Lambda와 같은 파일이다.
결과: results/<ts>_e2_micro/ answers.jsonl, lite_vs_micro_for_review.csv
"""
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
os.environ["GEN_MODEL_ID"] = CFG["gen_model_id_alt"]  # 바꾸는 조건은 이것 하나
import bedrock  # noqa: E402

if __name__ == "__main__":
    ans_dir, graded = Path(sys.argv[1]), Path(sys.argv[2])
    logs = {r["qid"]: r for r in map(json.loads, open(ans_dir / "merged.jsonl", encoding="utf-8"))}
    lite = list(csv.DictReader(open(graded, encoding="utf-8-sig")))
    chunks = {c["chunk_id"]: c for c in map(json.loads, open(ROOT / "data/chunks_A.jsonl", encoding="utf-8"))}
    assert len(lite) == 30 and bedrock.config()["gen_model_id"] == CFG["gen_model_id_alt"]
    if "--dry" in sys.argv:
        q = lite[0]
        ids = [x["chunk_id"] for x in logs[q["qid"]]["retrieved"]]
        print(bedrock.config()["gen_model_id"], ids)
        print(bedrock.build_prompt(q["question"], [chunks[i] for i in ids])[:600])
        sys.exit()
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e2_micro"
    out.mkdir(parents=True)
    rows = []
    with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
        for q in lite:
            ids = [x["chunk_id"] for x in logs[q["qid"]]["retrieved"]]
            try:
                text, tin, tout, ms, model = bedrock.generate(q["question"], [chunks[i] for i in ids])
                a = {"answer": text, "input_tokens": tin, "output_tokens": tout, "ms": round(ms),
                     "retries": bedrock.LAST["gen_retries"], "model_id": model}
            except Exception as e:  # 실패도 기록
                a = {"answer": None, "error": f"{type(e).__name__}: {e}"}
            a = {"qid": q["qid"], "chunk_ids": ids, "lite_input_tokens": logs[q["qid"]]["input_tokens"], **a}
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
            rows.append(a)
            print(a["qid"], a.get("ms"), a.get("input_tokens"), a["lite_input_tokens"], a.get("error", ""))
    lite_col = next(k for k in lite[0] if k.startswith("rag_평가"))
    with open(out / "lite_vs_micro_for_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "qtype", "has_table", "question", "gold_answer", "sources", "lite_answer",
                    "lite_평가(채점 완료)", "micro_answer", "micro_평가(정답/부분 정답/오답)", "메모"])
        for q, a in zip(lite, rows):
            w.writerow([q["qid"], q["qtype"], q["has_table"], q["question"], q["gold_answer"], q["rag_sources"],
                        q["rag_answer"], q[lite_col], a["answer"] or a.get("error"), "", ""])
    ok = [a for a in rows if a["answer"] is not None]
    print(json.dumps({"ok": f"{len(ok)}/30", "input_tokens": sum(a["input_tokens"] for a in ok),
                      "output_tokens": sum(a["output_tokens"] for a in ok),
                      "input_tokens_equal_lite": sum(a["input_tokens"] == a["lite_input_tokens"] for a in ok)},
                     ensure_ascii=False))
    print("->", out)
