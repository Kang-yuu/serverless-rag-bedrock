"""Bedrock 연결 테스트: 임베딩 1회 + 생성 1회 (Q01, BM25 top-3 조각을 근거로). 결과: results/<ts>_conn_test/result.json"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import bedrock  # noqa: E402
from evaluate import load_chunks, load_questions  # noqa: E402
from search import BM25  # noqa: E402

q = load_questions()[0]
out = {"region": bedrock.config()["region"], "question": q["question"], "gold_answer": q["answer"]}

vec, tokens, ms = bedrock.embed(q["question"])
out["embed"] = {"model_id": bedrock.config()["embed_model_id"], "dim": len(vec),
                "norm": round(sum(v * v for v in vec) ** 0.5, 4), "input_tokens": tokens,
                "chars": len(q["question"]), "ms": round(ms)}
print("embed:", out["embed"])

chunks = load_chunks("A")
top = [chunks[i] for i, _ in BM25([c["text"] for c in chunks]).topk(q["question"], 3)]
try:
    ans, it, ot, ms, model = bedrock.generate(q["question"], top)
    out["generate"] = {"model_id": model, "input_tokens": it, "output_tokens": ot, "ms": round(ms),
                       "retrieved": [c["chunk_id"] for c in top], "answer": ans}
    print("generate:", {k: v for k, v in out["generate"].items() if k != "answer"})
    print("answer:", ans)
except Exception as e:  # 실패도 결과로 남긴다(권한·모델 접근 문제 기록용)
    out["generate"] = {"model_id": bedrock.config()["gen_model_id"], "error": f"{type(e).__name__}: {e}"}
    print("generate FAILED:", out["generate"]["error"])

d = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_conn_test"
d.mkdir(parents=True)
(d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("->", d)
