"""인덱싱 Lambda: s3://<bucket>/raw/*.pdf 업로드 이벤트 -> 추출 -> 정제 -> 청킹 -> 임베딩
-> s3://<bucket>/index/chunks.json, index/embeddings.npy

환경 변수: STRATEGY(기본 A), INDEX_PREFIX(기본 index/). 제한 시간 900초.
"""
import io
import json
import os
import time
import urllib.parse
from datetime import datetime, timezone

import numpy as np

import bedrock
from chunk import build_chunks
from extract import extract_pages

RAW_PREFIX = "raw/"
_s3 = None


def s3():
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def handler(event, context):
    index_prefix = os.environ.get("INDEX_PREFIX", "index/")
    strategy = os.environ.get("STRATEGY", "A")
    # 무한 루프 방지: 쓰기 위치가 트리거 위치와 겹치면 시작하지 않는다.
    assert not index_prefix.startswith(RAW_PREFIX), "INDEX_PREFIX가 raw/ 아래에 있으면 안 됨"
    results = []
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        if not key.startswith(RAW_PREFIX) or not key.lower().endswith(".pdf"):
            print(json.dumps({"skip": key}))
            continue
        t0 = time.perf_counter()
        pdf = s3().get_object(Bucket=bucket, Key=key)["Body"].read()

        t = time.perf_counter()
        pages = {p["pdf_page"]: p["text"] for p in extract_pages(pdf)}
        t_extract = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        chunks = build_chunks(pages, pdf=pdf, strategies=(strategy,))[strategy]
        t_chunk = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        vecs, tokens = [], 0
        for c in chunks:
            v, n, _ = bedrock.embed(c["text"])
            vecs.append(v)
            tokens += n
        t_embed = (time.perf_counter() - t) * 1000

        buf = io.BytesIO()
        np.save(buf, np.asarray(vecs, dtype=np.float32))
        s3().put_object(Bucket=bucket, Key=f"{index_prefix}embeddings.npy", Body=buf.getvalue())
        s3().put_object(Bucket=bucket, Key=f"{index_prefix}chunks.json",
                        Body=json.dumps(chunks, ensure_ascii=False).encode("utf-8"),
                        ContentType="application/json; charset=utf-8")
        log = {
            "request_id": getattr(context, "aws_request_id", None),
            "ts": datetime.now(timezone.utc).isoformat(),
            "source_key": key, "strategy": strategy,
            "n_pages": len(pages), "n_chunks": len(chunks), "embed_tokens_total": tokens,
            "t_extract_ms": round(t_extract), "t_chunk_ms": round(t_chunk), "t_embed_ms": round(t_embed),
            "t_total_ms": round((time.perf_counter() - t0) * 1000),
        }
        print(json.dumps(log, ensure_ascii=False))  # CloudWatch: REPORT 줄과 request_id로 대조
        results.append(log)
    return {"indexed": results}
