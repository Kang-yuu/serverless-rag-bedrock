"""7단계 측정 실행기. 질의 Lambda Function URL을 SigV4로 호출하고, CloudWatch 로그와 request_id로 대조한다.

python scripts/e2_run.py answers  <url>                     # 30문항 1회씩(순차) + 평가용 CSV
python scripts/e2_run.py coldwarm <url> --fn rag-query --n 10   # 콜드 n회(환경 변수 변경으로 강제) + 웜 n회
python scripts/e2_run.py concurrency <url> --levels 1 5 10 20 --per-level 30 [--tag skipgen]
결과: results/<ts>_e2_<mode>/ requests.jsonl(클라이언트) + merged.jsonl(클라이언트+Lambda 로그) + summary.json
"""
import argparse
import csv
import json
import statistics as st
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import bedrock  # noqa: E402
from evaluate import load_questions  # noqa: E402
from lambda_logs import merge  # noqa: E402
from load_test import force_cold, signed_post  # noqa: E402

REGION = bedrock.config()["region"]


def call(url, q, **extra):
    t_start = time.time()
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(signed_post(url, {"question": q["question"]}, REGION), timeout=60) as r:
            status, body = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode("utf-8", "replace")
        try:  # 핸들러가 돌려준 503 JSON(error, detail, request_id)
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw[:500]}
    except Exception as e:  # 연결 오류·시간 초과도 기록
        status, body = None, {"error": f"{type(e).__name__}: {e}"}
    return {"qid": q["qid"], "status": status, "client_ms": round((time.perf_counter() - t0) * 1000, 1),
            "t_start_epoch_ms": int(t_start * 1000), "request_id": body.get("request_id"),
            "throttled": status == 429 or "Throttling" in str(body.get("error")),
            "error": body.get("error"), "error_detail": body.get("detail"), "answer": body.get("answer"),
            "sources": body.get("sources"), **extra}


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(int(p * len(xs)), len(xs) - 1)], 1) if xs else None


def stats(rows, key):
    xs = [r.get(key) for r in rows if r.get(key) is not None]
    return {"n": len(xs), "mean": round(st.mean(xs), 1) if xs else None, "p50": pct(xs, .5), "p95": pct(xs, .95),
            "min": round(min(xs), 1) if xs else None, "max": round(max(xs), 1) if xs else None}


TIME_KEYS = ["client_ms", "init_ms", "duration_ms", "billed_ms", "t_load_ms", "t_embed_ms", "t_search_ms",
             "t_generate_ms", "t_total_ms"]


def summarize(rows, group_key):
    out = {}
    for g in sorted({r[group_key] for r in rows}, key=str):
        rs = [r for r in rows if r[group_key] == g]
        ok = [r for r in rs if r["status"] == 200]
        out[str(g)] = {"requests": len(rs), "ok": len(ok), "throttled": sum(r["throttled"] for r in rs),
                       "errors": sum(r["status"] != 200 for r in rs),
                       "cold_starts": sum(bool(r.get("cold_start")) for r in rs),
                       **{k: stats(ok, k) for k in TIME_KEYS},
                       "input_tokens": stats(ok, "input_tokens"), "output_tokens": stats(ok, "output_tokens")}
    return out


def save(out_dir, rows):
    with open(out_dir / "requests.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    merge(out_dir)
    return [json.loads(l) for l in open(out_dir / "merged.jsonl", encoding="utf-8")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["answers", "coldwarm", "concurrency"])
    ap.add_argument("url")
    ap.add_argument("--fn", default="rag-query")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 5, 10, 20])
    ap.add_argument("--per-level", type=int, default=30)
    ap.add_argument("--tag", default="", help="결과 폴더 접미어(예: skipgen)")
    a = ap.parse_args()
    qs = load_questions()
    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_e2_{a.mode}{'_' + a.tag if a.tag else ''}"
    out_dir.mkdir(parents=True)

    if a.mode == "answers":
        rows = save(out_dir, [call(a.url, q, phase="answers") for q in qs])
        by = {q["qid"]: q for q in qs}
        with open(out_dir / "answers_for_review.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["qid", "qtype", "has_table", "question", "gold_answer", "answer", "sources",
                        "embed_tokens", "input_tokens", "output_tokens", "request_id", "status",
                        "평가(정답/부분 정답/오답)", "메모"])
            for r in rows:
                q = by[r["qid"]]
                src = "; ".join(f"{'/'.join(s['item_title'])} (p.{','.join(map(str, s['pdf_pages']))})"
                                for s in r.get("sources") or [])
                w.writerow([r["qid"], q["qtype"], q["has_table"], q["question"], q["answer"], r.get("answer"), src,
                            r.get("embed_tokens"), r.get("input_tokens"), r.get("output_tokens"),
                            r.get("request_id"), r["status"], "", ""])
        summary = summarize(rows, "phase")

    elif a.mode == "coldwarm":
        rows = []
        for i in range(a.n):  # 매번 환경 변수를 바꿔 새 실행 환경을 강제
            force_cold(a.fn, REGION)
            rows.append(call(a.url, qs[i % len(qs)], phase="cold", seq=i))
        for i in range(a.n):  # 직전 호출로 데워진 환경에 순차 호출
            rows.append(call(a.url, qs[(a.n + i) % len(qs)], phase="warm", seq=i))
        rows = save(out_dir, rows)
        summary = summarize(rows, "phase")
        summary["_check"] = {"cold_phase_cold_start_true": sum(bool(r.get("cold_start")) for r in rows if r["phase"] == "cold"),
                             "warm_phase_cold_start_true": sum(bool(r.get("cold_start")) for r in rows if r["phase"] == "warm")}

    else:
        rows, k = [], 0
        for level in a.levels:
            n = max(a.per_level, level)  # 요청 수가 동시 수보다 적으면 그 동시 수를 채울 수 없으므로 동시 수만큼 보낸다
            batch = [qs[(k + i) % len(qs)] for i in range(n)]
            k += n
            t0 = time.perf_counter()
            with ThreadPoolExecutor(level) as pool:
                got = list(pool.map(lambda q: call(a.url, q, concurrency=level), batch))
            wall = (time.perf_counter() - t0) * 1000
            for r in got:
                r["level_wall_ms"] = round(wall)
            rows += got
            print(f"c={level}: ok={sum(r['status'] == 200 for r in got)}/{len(got)} "
                  f"throttled={sum(r['throttled'] for r in got)} wall={wall:.0f}ms")
        rows = save(out_dir, rows)
        summary = summarize(rows, "concurrency")

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:4000])
    print("->", out_dir)
