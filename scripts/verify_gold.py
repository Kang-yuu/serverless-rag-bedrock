"""평가셋 v2 gold_text 검증 (공백 모두 제거 후 포함 여부).
gold_text는 `|`로 나눈 문구별로 검사한다.
1) data/pages.jsonl의 gold_pages 쪽 텍스트에 각 문구가 있는지
2) data/chunks_*.jsonl에서 문구별 / 전체 문구가 조각 하나 안에 있는지(Hit·Full-Hit 상한)."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
norm = lambda s: re.sub(r"\s+", "", s)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]

pages = {p["pdf_page"]: norm(p["text"]) for p in load(ROOT / "data/pages.jsonl")}
rows = list(csv.DictReader(open(ROOT / "data/eval_questions_v2.csv", encoding="utf-8-sig")))
phrases = lambda r: [x for x in r["gold_text"].split("|") if x.strip()]

total = ok = 0
for r in rows:
    gold_pages = [int(x) for x in re.findall(r"\d+", r["gold_pages"])]
    for x in phrases(r):
        g = norm(x)
        total += 1
        in_gold = any(g in pages.get(p, "") for p in gold_pages)
        ok += in_gold
        if not in_gold:
            found = [p for p, t in pages.items() if g in t]
            print(f"{r['qid']} MISS gold_pages={r['gold_pages']} 다른 쪽에서 발견={found} {x[:40]}")
print(f"문구: gold_pages 쪽에서 {ok}/{total} 찾음 (문항 {len(rows)}, 문구 2개 이상 {sum(len(phrases(r)) > 1 for r in rows)})")

for path in sorted((ROOT / "data").glob("chunks_*.jsonl")):
    cs = [(norm(c["text"]), c["item_no"]) for c in load(path)]
    ph_miss = [(r["qid"], x) for r in rows for x in phrases(r) if not any(norm(x) in t for t, _ in cs)]
    full = [r["qid"] for r in rows if any(all(norm(x) in t for x in phrases(r)) for t, _ in cs)]
    print(f"{path.stem}: 문구가 어느 조각에든 있음 {total - len(ph_miss)}/{total} | "
          f"문항 전체 문구가 조각 하나에 {len(full)}/{len(rows)}")
