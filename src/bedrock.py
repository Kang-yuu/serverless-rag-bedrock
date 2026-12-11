"""Bedrock 호출 (boto3, Lambda 런타임 내장). 임베딩: Titan v2 InvokeModel / 생성: Converse API(모델 공통).

로컬 테스트는 embed/generate를 가짜 함수로 바꿔 끼운다(scripts/test_lambda_local.py).
"""
import json
import os
import time
from functools import lru_cache
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# 로컬: 프로젝트 루트 / Lambda zip: 코드와 같은 폴더(/var/task)
CONFIG_PATH = next((p for p in (_HERE.parent / "config.json", _HERE / "config.json") if p.exists()), None)


# 마지막 호출의 부가 정보(측정용): 재시도 횟수(botocore RetryAttempts), Bedrock 측 지연(Converse metrics.latencyMs)
LAST = {"embed_retries": None, "gen_retries": None, "gen_latency_ms": None}


@lru_cache(maxsize=1)
def config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH else {}
    cfg.setdefault("region", os.environ.get("AWS_REGION"))
    # Lambda 환경 변수가 설정 파일보다 우선
    for key in ("region", "embed_model_id", "gen_model_id"):
        if os.environ.get(key.upper()):
            cfg[key] = os.environ[key.upper()]
    return cfg


@lru_cache(maxsize=1)
def client():
    import boto3  # Lambda에는 내장. 로컬은 pip install boto3 필요
    from botocore.config import Config
    return boto3.client("bedrock-runtime", region_name=config()["region"],
                        config=Config(retries={"max_attempts": 5, "mode": "adaptive"}))


def embed(text):
    """-> (vector list[float], inputTextTokenCount, ms)"""
    cfg = config()
    t0 = time.perf_counter()
    resp = client().invoke_model(
        modelId=cfg["embed_model_id"],
        body=json.dumps({"inputText": text, "dimensions": cfg.get("embed_dimensions", 1024), "normalize": True}),
    )
    body = json.loads(resp["body"].read())
    LAST["embed_retries"] = resp["ResponseMetadata"].get("RetryAttempts", 0)
    return body["embedding"], body["inputTextTokenCount"], (time.perf_counter() - t0) * 1000


SYSTEM_PROMPT = """당신은 고용노동부 「2026 한 권으로 통하는 고용노동정책」 안내 도우미입니다.
규칙:
1. 아래 <자료>에 있는 내용만 근거로 답합니다. 자료 밖의 지식이나 추측을 쓰지 않습니다.
2. 자료에 답이 없으면 "제공된 자료에서 찾을 수 없습니다."라고만 답합니다.
3. 답 끝에 근거 출처를 "출처: 항목명 (PDF n쪽)" 형식으로 적습니다.
4. 금액·나이·기간 같은 수치는 자료의 표현 그대로 옮깁니다."""


def build_prompt(question, chunks):
    docs = "\n\n".join(
        f"[자료 {i + 1}] 항목: {', '.join(c['item_title'])} / PDF 쪽: {', '.join(map(str, c['pdf_pages']))}\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return f"<자료>\n{docs}\n</자료>\n\n질문: {question}"


def generate(question, chunks):
    """-> (answer, input_tokens, output_tokens, ms, model_id)"""
    cfg = config()
    t0 = time.perf_counter()
    resp = client().converse(
        modelId=cfg["gen_model_id"],
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": build_prompt(question, chunks)}]}],
        # temperature는 넣지 않는다: 최신 Claude 모델은 기본값 외 샘플링 파라미터를 400으로 거부한다.
        inferenceConfig={"maxTokens": cfg.get("gen_max_tokens", 512)},
    )
    text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
    u = resp["usage"]
    LAST["gen_retries"] = resp["ResponseMetadata"].get("RetryAttempts", 0)
    LAST["gen_latency_ms"] = resp.get("metrics", {}).get("latencyMs")
    return text, u["inputTokens"], u["outputTokens"], (time.perf_counter() - t0) * 1000, cfg["gen_model_id"]
