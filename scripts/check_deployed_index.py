"""배포된 인덱스(S3 index/chunks.json, index/embeddings.npy)를 내려받아 로컬 채점기로 E1 지표를 다시 계산하고,
로컬 인덱스(data/chunks_A.jsonl, data/emb_A.npy)로 낸 결과와 문항별로 비교한다. 검색 방식: 하이브리드(RRF k=60), 청킹 A.

python scripts/check_deployed_index.py
결과: results/<ts>_deployed_index_check/ (내려받은 인덱스 + compare.json)
"""
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import bedrock  # noqa: E402
from evaluate import grouped, load_chunks, load_questions, score  # noqa: E402
from search import BM25, rrf  # noqa: E402

K = 5


def hybrid(chunks, mat, questions, qmat):
    bm = BM25([c["text"] for c in chunks])
    return [rrf([(mat @ qv).tolist(), bm.scores(q["question"])], K, rrf_k=60) for q, qv in zip(questions, qmat)]


if __name__ == "__main__":
    env = dict(l.strip().split("=", 1) for l in open(ROOT / ".env", encoding="utf-8") if "=" in l and not l.startswith("#"))
    import boto3
    s3 = boto3.client("s3", region_name=bedrock.config()["region"])
    d = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_deployed_index_check"
    d.mkdir(parents=True)
    raw = {k: s3.get_object(Bucket=env["BUCKET_NAME"].strip(), Key=f"index/{k}")["Body"].read()
           for k in ("chunks.json", "embeddings.npy")}
    for k, v in raw.items():
        (d / k).write_bytes(v)
    dep_chunks = json.loads(raw["chunks.json"])
    dep_mat = np.load(io.BytesIO(raw["embeddings.npy"]))
    loc_chunks, loc_mat = load_chunks("A"), np.load(ROOT / "data/emb_A.npy")
    qs, qmat = load_questions(), np.load(ROOT / "data/emb_questions.npy")

    res = {}
    for name, ch, mat in (("deployed", dep_chunks, dep_mat), ("local", loc_chunks, loc_mat)):
        rows = score(qs, ch, hybrid(ch, mat, qs, qmat))
        res[name] = {"summary": grouped(rows)["all"], "rows": rows}
    keys = ("rank", "full_rank", "page_rank")
    per_q_diff = [(a["qid"], {k: (a[k], b[k]) for k in keys if a[k] != b[k]})
                  for a, b in zip(res["deployed"]["rows"], res["local"]["rows"]) if any(a[k] != b[k] for k in keys)]
    text_diff = [c["chunk_id"] for c, l in zip(dep_chunks, loc_chunks) if c != l]
    out = {"n_chunks": {"deployed": len(dep_chunks), "local": len(loc_chunks)},
           "embeddings_shape": {"deployed": list(dep_mat.shape), "local": list(loc_mat.shape)},
           "embeddings_max_abs_diff": float(np.abs(dep_mat - loc_mat).max()) if dep_mat.shape == loc_mat.shape else None,
           "chunks_differing": text_diff, "metrics_deployed": res["deployed"]["summary"],
           "metrics_local": res["local"]["summary"], "per_question_rank_diff": per_q_diff,
           "all_30_equal": not per_q_diff and res["deployed"]["summary"] == res["local"]["summary"]}
    (d / "compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items()}, ensure_ascii=False, indent=1, default=str))
    print("->", d)
