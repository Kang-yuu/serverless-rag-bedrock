"""Lambda 핸들러 로컬 테스트. Bedrock·S3를 가짜로 바꿔 AWS 호출 없이 전체 흐름을 돌린다.
확인: raw/ 트리거 -> index/ 저장, 조각이 로컬 chunks_A.jsonl과 동일, 질의 응답 형식, 콜드/웜 플래그, 잘못된 입력 400."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lambda")]
import bedrock  # noqa: E402
import index_handler  # noqa: E402
import query_handler  # noqa: E402


class FakeS3:
    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket, Key, Body, **_):
        self.objects[(Bucket, Key)] = Body


def fake_embed(text):
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
    v = np.random.default_rng(seed).standard_normal(1024).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist(), len(text), 1.0


def fake_generate(question, chunks):
    return f"(가짜 답) {chunks[0]['item_title'][0]}", 100, 10, 1.0, "fake-model"


class Ctx:
    aws_request_id = "req-test"


if __name__ == "__main__":
    s3 = FakeS3()
    index_handler._s3 = query_handler._s3 = s3
    bedrock.embed, bedrock.generate = fake_embed, fake_generate
    pdf = (ROOT / "data/2026_한_권으로_통하는_고용노동정책.pdf").read_bytes()
    s3.objects[("bkt", "raw/policy.pdf")] = pdf

    ev = lambda key: {"Records": [{"s3": {"bucket": {"name": "bkt"}, "object": {"key": key}}}]}
    assert index_handler.handler(ev("index/x.pdf"), Ctx()) == {"indexed": []}  # raw/ 밖은 무시
    out = index_handler.handler(ev("raw/policy.pdf"), Ctx())["indexed"][0]
    print("index log:", out)

    chunks = json.loads(s3.objects[("bkt", "index/chunks.json")])
    local = [json.loads(l) for l in open(ROOT / "data/chunks_A.jsonl", encoding="utf-8")]
    assert chunks == local, "Lambda 조각이 로컬 chunks_A와 다름"
    assert np.load(io.BytesIO(s3.objects[("bkt", "index/embeddings.npy")])).shape == (len(chunks), 1024)

    import os
    os.environ["INDEX_BUCKET"] = "bkt"
    q = chunks[10]["text"][:200]  # 가짜 임베딩이라 검색 순위는 의미 없음. 형식·흐름만 확인
    r1 = query_handler.handler({"body": json.dumps({"question": q, "top_k": 3})}, Ctx())
    r2 = query_handler.handler({"body": json.dumps({"question": q})}, Ctx())
    body = json.loads(r1["body"])
    assert r1["statusCode"] == 200 and len(body["sources"]) == 3 and "answer" in body
    assert query_handler.handler({"body": "{}"}, Ctx())["statusCode"] == 400
    ok_gen = bedrock.generate

    def boom(*_):
        raise RuntimeError("ThrottlingException 흉내")
    bedrock.generate = boom
    r_err = query_handler.handler({"body": json.dumps({"question": q})}, Ctx())
    assert r_err["statusCode"] == 503 and json.loads(r_err["body"])["request_id"] == "req-test"
    bedrock.generate = ok_gen
    print("query response:", body)

    # --- 검색 일치 확인: 실제 임베딩(emb_A.npy, emb_questions.npy)으로 인덱스를 채우고,
    #     30문항 top-5가 4단계 비교 결과(하이브리드, 청킹 A)와 같은지 본다. Bedrock 호출 없음.
    import csv
    sys.path.insert(0, str(ROOT / "src"))
    from evaluate import load_questions  # noqa: E402
    buf = io.BytesIO()
    np.save(buf, np.load(ROOT / "data/emb_A.npy"))
    s3.objects[("bkt", "index/embeddings.npy")] = buf.getvalue()
    s3.objects[("bkt", "index/chunks.json")] = json.dumps(local, ensure_ascii=False).encode("utf-8")
    query_handler._INDEX, query_handler._COLD = None, True  # 새 콜드 스타트
    qs = load_questions()
    qvec = dict(zip((q["question"] for q in qs), np.load(ROOT / "data/emb_questions.npy").tolist()))
    bedrock.embed = lambda text: (qvec[text], 0, 0.0)
    ref_dir = sorted(ROOT.glob("results/*_e1_compare"))[-1]
    ref = {r["qid"]: eval(r["top5"]) for r in csv.DictReader(open(ref_dir / "per_question.csv", encoding="utf-8-sig"))
           if r["retriever"] == "hybrid" and r["strategy"] == "A"}
    mismatch = []
    for q in qs:
        b = json.loads(query_handler.handler({"body": json.dumps({"question": q["question"], "top_k": 5})}, Ctx())["body"])
        got = [s["chunk_id"] for s in b["sources"]]
        if got != ref[q["qid"]]:
            mismatch.append((q["qid"], got, ref[q["qid"]]))
    assert not mismatch, mismatch
    print(f"ok: 하이브리드 top-5가 {ref_dir.name}(hybrid, A)와 30/30 일치")
    print("ok: index==local chunks_A, query 200/400, cold->warm 로그 위 참고")
