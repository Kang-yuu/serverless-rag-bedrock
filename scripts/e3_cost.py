"""E3 비용: 7단계 측정 로그(merged.jsonl)의 Billed Duration·토큰으로 요청당 실측 비용을 계산하고,
가장 작은 EC2(t4g.nano) 24시간 운영과 비교해 월 요청 수별 비용과 손익분기점을 낸다.

python scripts/e3_cost.py results/<ts>_e2_answers results/<ts>_e2_coldwarm results/<ts>_e2_concurrency
단가: config.json prices_usd (출처·미확인 여부는 config.json 참고). 결과: results/<ts>_e3_cost/cost.json
"""
import json
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["prices_usd"]
MONTHLY = [1_000, 10_000, 100_000, 1_000_000]
FREE_REQ, FREE_GBS = 1_000_000, 400_000  # Lambda 상시 무료 사용량(월). 계정 플랜에 따라 다를 수 있음 -> 표에서 따로 표시


def req_cost(r, gen_in=None, gen_out=None):
    gb_s = r["billed_ms"] / 1000 * r["mem_mb"] / 1024
    c = {
        "embed": r["embed_tokens"] / 1000 * P["embed_per_1k_tokens"],
        "gen_in": r["input_tokens"] / 1000 * (gen_in or P["gen_input_per_1k_tokens"]),
        "gen_out": r["output_tokens"] / 1000 * (gen_out or P["gen_output_per_1k_tokens"]),
        "lambda_compute": gb_s * P["lambda_per_gb_second"],
        "lambda_request": P["lambda_per_1m_requests"] / 1e6,
    }
    return c, gb_s


if __name__ == "__main__":
    args = sys.argv[1:]
    extra = []
    if "--extra-billed-ms" in args:
        i = args.index("--extra-billed-ms")
        args, extra = args[:i], [int(x) for x in args[i + 1:]]
    rows, failed = [], []
    for d in args:
        for l in open(Path(d) / "merged.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["status"] == 200 and r.get("billed_ms") is not None and r.get("input_tokens") is not None:
                rows.append({**r, "run": Path(d).name})
            elif r["status"] != 200:
                failed.append(r)
    # 실패 요청도 Lambda 실행 시간은 과금된다(스로틀링 재시도 대기, 시간 초과). Bedrock은 스로틀된 호출을 과금하지 않는다고 보고
    # 토큰 비용은 0으로 둔다. request_id가 없는 실패(시간 초과 502)는 REPORT 줄의 Billed를 --extra-billed-ms로 넘긴다.
    failed_billed = [r["billed_ms"] for r in failed if r.get("billed_ms") is not None] + extra
    failed_lambda_cost = sum(b / 1000 * 1024 / 1024 * P["lambda_per_gb_second"] + P["lambda_per_1m_requests"] / 1e6
                             for b in failed_billed)
    per = [req_cost(r)[0] for r in rows]
    gbs = [req_cost(r)[1] for r in rows]
    keys = list(per[0])
    mean = {k: st.mean(c[k] for c in per) for k in keys}
    total_req = sum(mean.values())
    bedrock = mean["embed"] + mean["gen_in"] + mean["gen_out"]
    lam = mean["lambda_compute"] + mean["lambda_request"]
    # 비교용 Nova Micro로 같은 토큰 수를 처리했다고 가정한 비용(출력 길이는 모델마다 다르므로 참고치)
    micro = st.mean(sum(req_cost(r, P["gen_alt_input_per_1k_tokens"], P["gen_alt_output_per_1k_tokens"])[0].values()) for r in rows)
    ec2 = P["ec2_monthly_baseline"]
    mean_gbs = st.mean(gbs)

    table = []
    for n in MONTHLY:
        lam_free = max(n - FREE_REQ, 0) * mean["lambda_request"] + max(n * mean_gbs - FREE_GBS, 0) * P["lambda_per_gb_second"]
        table.append({"monthly_requests": n, "serverless_total": n * total_req,
                      "serverless_total_with_lambda_free_tier": n * bedrock + lam_free,
                      "ec2_total": ec2 + n * bedrock, "ec2_fixed": ec2, "bedrock_part": n * bedrock})
    out = {
        "n_requests": len(rows), "runs": sorted({r["run"] for r in rows}), "prices": P,
        "mean_billed_ms": st.mean(r["billed_ms"] for r in rows), "mean_gb_s": mean_gbs,
        "mean_tokens": {k: st.mean(r[k] for r in rows) for k in ["embed_tokens", "input_tokens", "output_tokens"]},
        "per_request_usd": mean, "per_request_total_usd": total_req, "per_request_bedrock_usd": bedrock,
        "per_request_lambda_usd": lam, "per_request_total_if_nova_micro_usd": micro,
        "measured_experiment_cost_usd": sum(sum(c.values()) for c in per) + failed_lambda_cost,
        "failed_requests": len(failed_billed), "failed_billed_ms_total": sum(failed_billed),
        "failed_requests_lambda_cost_usd": failed_lambda_cost,
        "break_even_monthly_requests_no_free_tier": ec2 / lam,
        "break_even_monthly_requests_with_free_tier": None,  # 아래에서 계산
        "monthly_table": table,
    }
    # 무료 사용량 반영 손익분기점: Lambda 비용(무료분 초과) = EC2 고정비가 되는 n
    lo, hi = 0, 10**10
    f = lambda n: max(n - FREE_REQ, 0) * mean["lambda_request"] + max(n * mean_gbs - FREE_GBS, 0) * P["lambda_per_gb_second"]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if f(mid) < ec2 else (lo, mid)
    out["break_even_monthly_requests_with_free_tier"] = hi
    d = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e3_cost"
    d.mkdir(parents=True)
    (d / "cost.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("prices",)}, ensure_ascii=False, indent=1))
    print("->", d)
