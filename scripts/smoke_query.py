"""질의 Lambda 1회 호출(종단 간 확인). SigV4(AWS_IAM) 서명.
python scripts/smoke_query.py <function_url> [qid]   ->  results/<ts>_smoke_query/result.json
"""
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import bedrock  # noqa: E402
from evaluate import load_questions  # noqa: E402
from load_test import signed_post  # noqa: E402

url = sys.argv[1]
qid = sys.argv[2] if len(sys.argv) > 2 else "Q01"
q = next(x for x in load_questions() if x["qid"] == qid)
t0 = time.perf_counter()
try:
    with urllib.request.urlopen(signed_post(url, {"question": q["question"]}, bedrock.config()["region"]), timeout=60) as r:
        status, body = r.status, json.loads(r.read())
except urllib.error.HTTPError as e:
    status, body = e.code, {"error": e.read().decode("utf-8", "replace")}
client_ms = (time.perf_counter() - t0) * 1000
out = {"ts": datetime.now().isoformat(), "qid": qid, "question": q["question"], "gold_answer": q["answer"],
       "status": status, "client_ms": round(client_ms, 1), "response": body}
d = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_smoke_query"
d.mkdir(parents=True)
(d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
print("->", d)
