"""E2 지연 시간: Function URL(AWS_IAM)에 SigV4 서명 요청을 동시 1·5·10·20으로 보낸다.

python scripts/load_test.py <function_url> --levels 1 5 10 20 --per-level 20 [--cold <function_name>]
--cold: 단계마다 함수 환경 변수를 바꿔 새 실행 환경(콜드 스타트)을 강제한다(lambda:UpdateFunctionConfiguration 권한 필요).
결과: results/<ts>_e2/requests.jsonl (클라이언트 측 지연, 상태 코드, request_id -> CloudWatch 로그와 대조)
비용: 요청 1건 = 임베딩 1회 + 생성 1회. 실행 전 요청 수 × 단가를 확인할 것.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import bedrock  # noqa: E402
from evaluate import load_questions  # noqa: E402


def signed_post(url, payload, region):
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    data = json.dumps(payload).encode("utf-8")
    req = AWSRequest(method="POST", url=url, data=data, headers={"Content-Type": "application/json"})
    SigV4Auth(boto3.Session().get_credentials(), "lambda", region).add_auth(req)
    return urllib.request.Request(url, data=data, headers=dict(req.headers), method="POST")


def call(url, question, region):
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(signed_post(url, {"question": question}, region), timeout=60) as r:
            status, body = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, body = e.code, {"error": e.read().decode("utf-8", "replace")[:300]}
    return {"status": status, "client_ms": round((time.perf_counter() - t0) * 1000, 1),
            "request_id": body.get("request_id"), "error": body.get("error"),
            "throttled": status == 429}


def force_cold(function_name, region):
    import boto3
    lam = boto3.client("lambda", region_name=region)
    env = lam.get_function_configuration(FunctionName=function_name).get("Environment", {}).get("Variables", {})
    env["COLD_NONCE"] = str(time.time())
    lam.update_function_configuration(FunctionName=function_name, Environment={"Variables": env})
    lam.get_waiter("function_updated_v2").wait(FunctionName=function_name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 5, 10, 20])
    ap.add_argument("--per-level", type=int, default=20)
    ap.add_argument("--cold", metavar="FUNCTION_NAME")
    a = ap.parse_args()
    region = bedrock.config()["region"]
    questions = [q["question"] for q in load_questions()]
    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e2"
    out_dir.mkdir(parents=True)
    with open(out_dir / "requests.jsonl", "w", encoding="utf-8") as f:
        for level in a.levels:
            if a.cold:
                force_cold(a.cold, region)
            qs = [questions[i % len(questions)] for i in range(a.per_level)]
            with ThreadPoolExecutor(level) as pool:
                rows = list(pool.map(lambda q: call(a.url, q, region), qs))
            for r in rows:
                f.write(json.dumps({"concurrency": level, "forced_cold": bool(a.cold), **r}, ensure_ascii=False) + "\n")
            ok = sorted(r["client_ms"] for r in rows if r["status"] == 200)
            p = lambda q: ok[min(int(q * len(ok)), len(ok) - 1)] if ok else None
            print(f"c={level:2} ok={len(ok)}/{len(rows)} throttled={sum(r['throttled'] for r in rows)} "
                  f"p50={p(.5)} p95={p(.95)} ms")
    print(f"-> {out_dir}")
