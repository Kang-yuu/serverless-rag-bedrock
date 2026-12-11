"""CloudWatch 로그에서 질의 Lambda의 JSON 측정 줄과 REPORT 줄을 request_id로 묶는다.

python scripts/lambda_logs.py <results_dir>   # <results_dir>/requests.jsonl의 request_id와 대조 -> merged.jsonl
requests.jsonl 각 줄: {"request_id", "client_ms", "status", ...} (클라이언트 측 기록)
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import bedrock  # noqa: E402

REPORT = re.compile(
    r"REPORT RequestId: (?P<rid>\S+)\s+Duration: (?P<duration>[\d.]+) ms\s+Billed Duration: (?P<billed>\d+) ms\s+"
    r"Memory Size: (?P<mem>\d+) MB\s+Max Memory Used: (?P<maxmem>\d+) MB(?:\s+Init Duration: (?P<init>[\d.]+) ms)?")


def fetch(function_name, start_ms, end_ms):
    """-> {request_id: {...JSON 측정 필드, duration_ms, billed_ms, init_ms, max_mem_mb}}"""
    import boto3
    logs = boto3.client("logs", region_name=bedrock.config()["region"])
    out, kw = {}, {"logGroupName": f"/aws/lambda/{function_name}", "startTime": start_ms, "endTime": end_ms}
    while True:
        r = logs.filter_log_events(**kw)
        for e in r["events"]:
            msg = e["message"].strip()
            m = REPORT.search(msg)
            if m:
                d = out.setdefault(m["rid"], {})
                d.update(duration_ms=float(m["duration"]), billed_ms=int(m["billed"]), mem_mb=int(m["mem"]),
                         max_mem_mb=int(m["maxmem"]), init_ms=float(m["init"]) if m["init"] else None)
            elif msg.startswith("{") and '"request_id"' in msg:
                j = json.loads(msg)
                out.setdefault(j["request_id"], {}).update(j)
        if "nextToken" not in r:
            return out
        kw["nextToken"] = r["nextToken"]


def merge(results_dir, function_name="rag-query", wait_s=180):
    """requests.jsonl의 모든 request_id에 REPORT와 JSON 줄이 붙을 때까지(최대 wait_s) 기다렸다가 merged.jsonl 저장."""
    d = Path(results_dir)
    reqs = [json.loads(l) for l in open(d / "requests.jsonl", encoding="utf-8")]
    ids = {r["request_id"] for r in reqs if r.get("request_id")}
    t0 = min(r["t_start_epoch_ms"] for r in reqs) - 60_000
    t1 = max(r["t_start_epoch_ms"] for r in reqs) + 120_000
    deadline = time.time() + wait_s
    while True:
        logs = fetch(function_name, t0, t1)
        missing = [i for i in ids if not ({"billed_ms", "t_total_ms"} <= set(logs.get(i, {})))]
        if not missing or time.time() > deadline:
            break
        time.sleep(15)
    with open(d / "merged.jsonl", "w", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps({**r, **{f"lambda_{k}" if k in r else k: v
                                        for k, v in logs.get(r.get("request_id"), {}).items()}},
                               ensure_ascii=False) + "\n")
    print(f"merged {len(reqs)} requests, 로그 누락 {len(missing)}: {missing[:5]}")
    return missing


if __name__ == "__main__":
    m = REPORT.search("REPORT RequestId: abc\tDuration: 1422.94 ms\tBilled Duration: 2079 ms\tMemory Size: 1024 MB\t"
                      "Max Memory Used: 125 MB\tInit Duration: 655.65 ms")
    assert m["billed"] == "2079" and m["init"] == "655.65"
    merge(sys.argv[1])
