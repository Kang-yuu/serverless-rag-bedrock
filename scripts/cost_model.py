"""E3 비용 모델: 실측 평균(토큰·Billed Duration)과 config.json의 단가로 요청당 비용, 월 비용, EC2 손익분기점 계산.

python scripts/cost_model.py --embed-tokens 20 --input-tokens 3000 --output-tokens 200 \
       --billed-ms 1500 --memory-mb 512
단가가 config.json에 비어 있으면(null) --price key=value 로 넘긴다. 무료 사용량(프리 티어)은 반영하지 않는다(보수적).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MONTHLY = [1_000, 10_000, 100_000, 1_000_000]


def per_request(p, embed_tokens, input_tokens, output_tokens, billed_ms, memory_mb):
    parts = {
        "embed": embed_tokens / 1000 * p["embed_per_1k_tokens"],
        "gen_in": input_tokens / 1000 * p["gen_input_per_1k_tokens"],
        "gen_out": output_tokens / 1000 * p["gen_output_per_1k_tokens"],
        "lambda_compute": billed_ms / 1000 * memory_mb / 1024 * p["lambda_per_gb_second"],
        "lambda_request": p["lambda_per_1m_requests"] / 1_000_000,
    }
    return parts, sum(parts.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("embed-tokens", "input-tokens", "output-tokens", "billed-ms", "memory-mb"):
        ap.add_argument(f"--{k}", type=float, required=True)
    ap.add_argument("--price", nargs="*", default=[], help="key=value, config.json prices_usd 덮어쓰기")
    a = ap.parse_args()
    prices = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["prices_usd"]
    prices.update({k: float(v) for k, v in (s.split("=") for s in a.price)})
    missing = [k for k, v in prices.items() if not k.startswith("_") and v is None]
    if missing:
        raise SystemExit(f"단가 미기입: {missing} (config.json 또는 --price)")
    parts, total = per_request(prices, a.embed_tokens, a.input_tokens, a.output_tokens, a.billed_ms, a.memory_mb)
    print("요청당 비용(USD):", {k: f"{v:.8f}" for k, v in parts.items()}, f"합계 {total:.8f}")
    # EC2로 같은 기능을 돌려도 Bedrock 토큰 비용은 똑같이 든다. 차이는 Lambda 비용 vs EC2 고정비뿐.
    bedrock_cost = parts["embed"] + parts["gen_in"] + parts["gen_out"]
    lam = parts["lambda_compute"] + parts["lambda_request"]
    ec2 = prices["ec2_monthly_baseline"]
    for n in MONTHLY:
        print(f"월 {n:>9,}건: 서버리스 ${n * total:,.4f}  vs  EC2 ${ec2 + n * bedrock_cost:,.4f} (고정 {ec2:,.2f} + Bedrock)")
    print(f"손익분기점: 월 {ec2 / lam:,.0f}건 (Lambda 비용 = EC2 고정비 지점, S3 저장·로그 비용 제외)")
