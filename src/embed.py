"""조각·질문 임베딩 (로컬에서 Bedrock 호출) -> data/emb_{strategy}.npy, data/emb_questions.npy

python src/embed.py --estimate      # 호출 없이 글자 수·예상 토큰·예상 비용만 출력
python src/embed.py A B500 B1000 questions
호출 로그(토큰·지연)는 results/<ts>_embed/log.jsonl 에 남긴다.
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bedrock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["A", "B500", "B1000", "questions"]


def texts_for(target):
    if target == "questions":
        return [r["question"] for r in csv.DictReader(open(ROOT / "data/eval_questions_v2.csv", encoding="utf-8-sig"))]
    return [json.loads(l)["text"] for l in open(ROOT / f"data/chunks_{target}.jsonl", encoding="utf-8")]


def estimate():
    price = bedrock.config().get("prices_usd", {}).get("embed_per_1k_tokens")
    total = 0
    for t in TARGETS:
        n_chars = sum(len(x) for x in texts_for(t))
        total += n_chars
        print(f"{t:9} calls={len(texts_for(t)):4} chars={n_chars}")
    # Titan 한국어 실측 참고치 1글자 ≈ 1.4토큰(CLAUDE.md). 공백·기호 비율에 따라 ±30% 범위로 잡는다.
    lo, hi = int(total * 1.0), int(total * 1.8)
    cost = f"${lo / 1000 * price:.4f} ~ ${hi / 1000 * price:.4f}" if price else "config.json prices_usd.embed_per_1k_tokens 미기입"
    print(f"total chars={total} est tokens={lo}~{hi} est cost={cost}")


def run(targets):
    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_embed"
    out_dir.mkdir(parents=True)
    with open(out_dir / "log.jsonl", "w", encoding="utf-8") as log:
        for t in targets:
            path = ROOT / "data" / f"emb_{t}.npy"
            if path.exists():
                print(f"{t}: {path.name} 있음, 건너뜀 (다시 하려면 지우고 실행)")
                continue
            vecs, tokens, ms = [], 0, []
            for i, text in enumerate(texts_for(t)):
                v, n, dt = bedrock.embed(text)
                vecs.append(v)
                tokens += n
                ms.append(dt)
                log.write(json.dumps({"target": t, "i": i, "tokens": n, "ms": round(dt, 1)}) + "\n")
            np.save(path, np.asarray(vecs, dtype=np.float32))
            print(f"{t}: n={len(vecs)} tokens={tokens} ms median={sorted(ms)[len(ms) // 2]:.0f} -> {path.name}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--estimate"]:
        estimate()
    else:
        run(args or TARGETS)
