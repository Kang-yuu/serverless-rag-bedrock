"""검색: 임베딩 코사인 top-k (Lambda 질의 경로와 동일) + 로컬 어휘 기준선(BM25, 글자 bigram)."""
import math
import re
from collections import Counter

import numpy as np


def cosine_topk(query_vec, matrix, k):
    """matrix: (n, d) 정규화된 임베딩. 반환 [(index, score)] 점수 내림차순."""
    q = np.asarray(query_vec, dtype=np.float32)
    scores = matrix @ (q / np.linalg.norm(q))
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx]


def bigrams(text):
    # 한국어는 형태소 분석기 없이 공백 단위 어절 내부의 글자 bigram을 토큰으로 쓴다.
    return [w[i:i + 2] for w in re.findall(r"\w+", text.lower()) for i in range(max(len(w) - 1, 1))]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(bigrams(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(tok for t in self.tf for tok in t)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = set(bigrams(query))
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out

    def topk(self, query, k):
        scores = self.scores(query)
        idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(i, scores[i]) for i in idx]


def rrf(score_lists, k, rrf_k=60):
    """Reciprocal Rank Fusion: 문서마다 sum 1/(rrf_k + 순위). 순위는 각 검색기의 전체 순위(1부터). 가중치 없음."""
    fused = [0.0] * len(score_lists[0])
    for scores in score_lists:
        for rank, i in enumerate(sorted(range(len(scores)), key=lambda i: (-scores[i], i)), start=1):
            fused[i] += 1.0 / (rrf_k + rank)
    idx = sorted(range(len(fused)), key=lambda i: (-fused[i], i))[:k]
    return [(i, fused[i]) for i in idx]


if __name__ == "__main__":
    m = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    assert [i for i, _ in cosine_topk([1, 0.1], m, 2)] == [0, 1]
    bm = BM25(["청년 일자리 도약 장려금", "산재근로자 생활안정자금 융자", "장애인 고용 장려금"])
    assert bm.topk("산재 융자", 1)[0][0] == 1
    # RRF: 두 검색기에서 모두 2위인 문서가 한쪽 1위·다른 쪽 꼴찌인 문서보다 앞선다
    a, b = [3, 2, 1], [1, 2, 3]  # 문서0: 1위/3위, 문서1: 2위/2위, 문서2: 3위/1위
    r = rrf([a, b], 3)
    assert abs(r[0][1] - (1 / 61 + 1 / 63)) < 1e-12 and r[0][0] in (0, 2) and r[2][0] == 1
    print("ok")
