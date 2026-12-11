"""질의 Lambda (Function URL, 인증 AWS_IAM).
POST {"question": "...", "top_k": 3} -> {answer, sources[{item_title, pdf_pages, score}], request_id}

검색: RETRIEVER=hybrid(기본, Dense+BM25 RRF k=60) | dense | bm25. 2026-11-18 E1 판단 규칙으로 hybrid 결정.
인덱스(index/chunks.json, index/embeddings.npy)와 BM25 통계는 콜드 스타트에서 한 번 만들어 전역 변수에 캐시한다.
환경 변수: INDEX_BUCKET, INDEX_PREFIX(기본 index/), STRATEGY(로그용, 기본 A), RETRIEVER. 제한 시간 30초.
SKIP_GENERATE=1: 시험 모드. 생성(Bedrock Converse)을 건너뛰고 answer=null을 돌려준다(Bedrock 생성 할당량과 분리한
Lambda 확장성 측정용, 2026-11-18). 기본은 꺼짐.
"""
import base64
import io
import json
import os
import time
from datetime import datetime, timezone

import numpy as np

import bedrock
from search import BM25, cosine_topk, rrf

_INDEX = None  # (chunks, matrix, bm25)
_T_BM25_BUILD = None
_COLD = True
_s3 = None


def s3():
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def load_index():
    global _INDEX, _T_BM25_BUILD
    if _INDEX is None:
        bucket, prefix = os.environ["INDEX_BUCKET"], os.environ.get("INDEX_PREFIX", "index/")
        chunks = json.loads(s3().get_object(Bucket=bucket, Key=f"{prefix}chunks.json")["Body"].read())
        mat = np.load(io.BytesIO(s3().get_object(Bucket=bucket, Key=f"{prefix}embeddings.npy")["Body"].read()))
        assert len(chunks) == len(mat)
        t = time.perf_counter()
        bm = BM25([c["text"] for c in chunks])
        _T_BM25_BUILD = (time.perf_counter() - t) * 1000
        _INDEX = (chunks, mat, bm)
    return _INDEX


def response(status, body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json; charset=utf-8"},
            "body": json.dumps(body, ensure_ascii=False)}


def handler(event, context):
    global _COLD
    cold, _COLD = _COLD, False
    request_id = getattr(context, "aws_request_id", None)
    t0 = time.perf_counter()
    try:
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw).decode("utf-8")
        req = json.loads(raw)
        question = str(req["question"]).strip()
        top_k = int(req.get("top_k", bedrock.config().get("top_k", 3)))
        assert question and len(question) <= 1000 and 1 <= top_k <= 10
    except (KeyError, ValueError, AssertionError, json.JSONDecodeError):
        return response(400, {"error": "body는 {\"question\": 1~1000자, \"top_k\": 1~10} 형식이어야 합니다"})

    t = time.perf_counter()
    chunks, mat, bm = load_index()  # 콜드 스타트에서만 S3 로드 + BM25 구축
    t_load = (time.perf_counter() - t) * 1000
    try:
        return _answer(question, top_k, chunks, mat, bm, cold, request_id, t0, t_load)
    except Exception as e:  # Bedrock 스로틀링 등: 분류해 기록하고 503으로 돌려준다(request_id 포함)
        err = {"request_id": request_id, "ts": datetime.now(timezone.utc).isoformat(), "cold_start": cold,
               "error_type": type(e).__name__, "error": str(e)[:300],
               "t_total_ms": round((time.perf_counter() - t0) * 1000, 1)}
        print(json.dumps(err, ensure_ascii=False))
        return response(503, {"error": err["error_type"], "detail": err["error"], "request_id": request_id})


def _answer(question, top_k, chunks, mat, bm, cold, request_id, t0, t_load):
    qv, embed_tokens, t_embed = bedrock.embed(question)
    t = time.perf_counter()
    retriever = os.environ.get("RETRIEVER", "hybrid")
    if retriever == "dense":
        hits = cosine_topk(qv, mat, top_k)
    elif retriever == "bm25":
        hits = bm.topk(question, top_k)
    else:
        hits = rrf([(mat @ np.asarray(qv, dtype=np.float32)).tolist(), bm.scores(question)], top_k, rrf_k=60)
    t_search = (time.perf_counter() - t) * 1000
    top = [chunks[i] for i, _ in hits]
    skip = os.environ.get("SKIP_GENERATE") == "1"
    if skip:
        answer, in_tok, out_tok, t_gen, model_id = None, 0, 0, 0.0, "skipped"
        bedrock.LAST.update(gen_retries=0, gen_latency_ms=None)
    else:
        answer, in_tok, out_tok, t_gen, model_id = bedrock.generate(question, top)

    log = {
        "request_id": request_id, "ts": datetime.now(timezone.utc).isoformat(), "cold_start": cold,
        "skip_generate": skip, "strategy": os.environ.get("STRATEGY", "A"), "retriever": retriever, "top_k": top_k,
        "t_load_ms": round(t_load, 1), "t_bm25_build_ms": round(_T_BM25_BUILD, 1) if cold else 0, "t_embed_ms": round(t_embed, 1), "t_search_ms": round(t_search, 2), "t_generate_ms": round(t_gen, 1),
        "t_total_ms": round((time.perf_counter() - t0) * 1000, 1),
        "embed_retries": bedrock.LAST["embed_retries"], "gen_retries": bedrock.LAST["gen_retries"],
        "gen_latency_ms": bedrock.LAST["gen_latency_ms"],
        "embed_tokens": embed_tokens, "input_tokens": in_tok, "output_tokens": out_tok, "model_id": model_id,
        "retrieved": [{"chunk_id": c["chunk_id"], "score": round(s, 5)} for c, (_, s) in zip(top, hits)],
    }
    print(json.dumps(log, ensure_ascii=False))
    return response(200, {
        "answer": answer, "request_id": request_id,
        "sources": [{"chunk_id": c["chunk_id"], "item_title": c["item_title"], "pdf_pages": c["pdf_pages"], "score": round(s, 5)}
                    for c, (_, s) in zip(top, hits)],
    })
