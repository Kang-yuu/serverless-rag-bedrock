"""5단계 생성 테스트: 질문 임베딩(Bedrock) -> 검색(로컬) -> 생성(Bedrock). 단계별 시간·토큰을 기록한다.

python src/generate.py --dry Q01 Q05                    # 호출 없이 프롬프트만 출력
python src/generate.py --sample 5                       # seed 42로 5문항 무작위 선택
python src/generate.py Q01 Q05 --strategy A --retriever hybrid --k 3
생성 모델은 config.json의 gen_model_id. 환경 변수 GEN_MODEL_ID로 덮어쓸 수 있다.
결과: results/<ts>_generate/answers.jsonl
"""
import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bedrock  # noqa: E402
from evaluate import load_chunks, load_questions  # noqa: E402
from search import BM25, cosine_topk, rrf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def search(retriever, qvec, question, mat, bm, k):
    if retriever == "dense":
        return cosine_topk(qvec, mat, k)
    if retriever == "bm25":
        return bm.topk(question, k)
    q = np.asarray(qvec, dtype=np.float32)
    return rrf([(mat @ q).tolist(), bm.scores(question)], k, rrf_k=60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("qids", nargs="*")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--strategy", default="A")
    ap.add_argument("--retriever", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    questions = load_questions()
    qs = random.Random(42).sample(questions, a.sample) if a.sample else [q for q in questions if q["qid"] in set(a.qids)]
    chunks = load_chunks(a.strategy)
    mat = np.load(ROOT / f"data/emb_{a.strategy}.npy")
    t = time.perf_counter()
    bm = BM25([c["text"] for c in chunks])
    t_bm25_build = (time.perf_counter() - t) * 1000

    if a.dry:
        qmat = np.load(ROOT / "data/emb_questions.npy")
        for q in qs:
            qv = qmat[[x["qid"] for x in questions].index(q["qid"])]
            top = [chunks[i] for i, _ in search(a.retriever, qv, q["question"], mat, bm, a.k)]
            print(f"===== {q['qid']}\n{bedrock.build_prompt(q['question'], top)}\n")
        sys.exit()

    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_generate"
    out_dir.mkdir(parents=True)
    meta = {"strategy": a.strategy, "retriever": a.retriever, "k": a.k, "rrf_k": 60,
            "embed_model_id": bedrock.config()["embed_model_id"], "gen_model_id": bedrock.config()["gen_model_id"],
            "t_bm25_build_ms": round(t_bm25_build, 1), "qids": [q["qid"] for q in qs]}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta)
    with open(out_dir / "answers.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            t0 = time.perf_counter()
            qv, et, t_embed = bedrock.embed(q["question"])
            t = time.perf_counter()
            hits = search(a.retriever, qv, q["question"], mat, bm, a.k)
            t_search = (time.perf_counter() - t) * 1000
            top = [chunks[i] for i, _ in hits]
            ans, it, ot, t_gen, model = bedrock.generate(q["question"], top)
            rec = {
                "qid": q["qid"], "qtype": q["qtype"], "question": q["question"], "gold_answer": q["answer"],
                "answer": ans, "model_id": model,
                "sources": [{"chunk_id": c["chunk_id"], "item_title": c["item_title"], "pdf_pages": c["pdf_pages"],
                             "score": round(s, 5)} for c, (_, s) in zip(top, hits)],
                "gold_in_context": any(p in "".join(c["text"].split()) for c in top
                                       for p in ("".join(x.split()) for x in q["gold_text"].split("|") if x.strip())),
                "embed_tokens": et, "input_tokens": it, "output_tokens": ot,
                "t_embed_ms": round(t_embed), "t_search_ms": round(t_search, 2), "t_generate_ms": round(t_gen),
                "t_total_ms": round((time.perf_counter() - t0) * 1000),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(json.dumps(rec, ensure_ascii=False))
    print(f"-> {out_dir}")
