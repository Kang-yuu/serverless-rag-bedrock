"""README용 그림(SVG)을 results/의 실측값으로 만든다. 외부 패키지 없이 표준 라이브러리만 쓴다.

python scripts/make_figures.py  ->  docs/e1_hit3.svg, docs/latency.svg, docs/cost.svg
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs"
E1 = ROOT / "results/20261118_100521_e1_compare/summary.json"
E2 = ROOT / "results/20261118_113515_e2_coldwarm/summary.json"
E3 = ROOT / "results/20261118_115847_e3_cost/cost.json"
FONT = "font-family='Malgun Gothic, Apple SD Gothic Neo, sans-serif'"
C = ["#2a6fdb", "#e8833a", "#3aa76d", "#9b59b6", "#c0392b", "#7f8c8d"]


def svg(w, h, body):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>"
            f"<rect width='{w}' height='{h}' fill='white'/>{''.join(body)}</svg>")


def text(x, y, s, size=13, anchor="middle", weight="normal", fill="#222"):
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' font-weight='{weight}' fill='{fill}'>{s}</text>"


def e1():
    m = json.loads(E1.read_text(encoding="utf-8"))["metrics"]
    rets, strats = ["hybrid", "bm25", "dense"], ["A", "B500", "B1000"]
    names = {"A": "A (항목 단위)", "B500": "B (500자)", "B1000": "B (1000자)"}
    W, H, L, B, T = 640, 340, 50, 280, 50
    b = [text(W / 2, 24, "E1 검색 정확도: Hit@3 (30문항)", 16, weight="bold")]
    for v in (0, 0.25, 0.5, 0.75, 1):
        y = B - v * (B - T)
        b += [f"<line x1='{L}' x2='{W - 20}' y1='{y}' y2='{y}' stroke='#ddd'/>", text(L - 8, y + 4, f"{v:.2f}", 11, "end")]
    gw = (W - L - 20) / 3
    for gi, r in enumerate(rets):
        for si, s in enumerate(strats):
            v = m[r][s]["all"]["hit@3"]
            x, bw = L + gi * gw + 20 + si * (gw - 40) / 3, (gw - 40) / 3 - 6
            y = B - v * (B - T)
            b += [f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw:.1f}' height='{B - y:.1f}' fill='{C[si]}'/>",
                  text(x + bw / 2, y - 5, f"{round(v * 30)}/30", 11)]
        b.append(text(L + gi * gw + gw / 2, B + 20, r, 13, weight="bold"))
    for si, s in enumerate(strats):
        x = L + 20 + si * 150
        b += [f"<rect x='{x}' y='{H - 26}' width='12' height='12' fill='{C[si]}'/>", text(x + 18, H - 16, names[s], 12, "start")]
    return svg(W, H, b)


def latency():
    s = json.loads(E2.read_text(encoding="utf-8"))
    parts = [("Init", "init_ms"), ("인덱스 로드", "t_load_ms"), ("임베딩", "t_embed_ms"),
             ("검색", "t_search_ms"), ("생성", "t_generate_ms"), ("네트워크·기타", None)]
    W, H, L, R = 720, 230, 70, 40
    scale = (W - L - R) / max(s[k]["client_ms"]["p50"] for k in ("cold", "warm"))
    b = [text(W / 2, 24, "E2 지연 시간 구성 (p50, 한국 → 시드니, 각 10회)", 16, weight="bold")]
    for row, (k, label) in enumerate((("cold", "콜드"), ("warm", "웜"))):
        y, x = 50 + row * 60, L
        known = 0
        for i, (_, key) in enumerate(parts):
            v = s[k][key]["p50"] if key else s[k]["client_ms"]["p50"] - known
            v = v or 0
            known += v
            b.append(f"<rect x='{x:.1f}' y='{y}' width='{v * scale:.1f}' height='34' fill='{C[i]}'/>")
            x += v * scale
        b += [text(L - 10, y + 22, label, 13, "end", "bold"), text(x + 6, y + 22, f"{s[k]['client_ms']['p50']:,.0f} ms", 12, "start")]
    for i, (name, _) in enumerate(parts):
        x = L + i * 105
        b += [f"<rect x='{x}' y='{H - 36}' width='12' height='12' fill='{C[i]}'/>", text(x + 17, H - 26, name, 12, "start")]
    b.append(text(L, H - 6, "※ 구간별 p50을 이어 붙인 근사치. 네트워크·기타 = 클라이언트 왕복 p50 − 측정 구간 합", 11, "start", fill="#666"))
    return svg(W, H, b)


def cost():
    c = json.loads(E3.read_text(encoding="utf-8"))
    rows = c["monthly_table"]
    series = [("서버리스 (Lambda 무료 사용량 반영)", "serverless_total_with_lambda_free_tier", C[0]),
              ("EC2 t4g.nano 상시 운영", "ec2_total", C[1])]
    W, H, L, B, T, R = 640, 360, 70, 290, 50, 30
    xs = [r["monthly_requests"] for r in rows]
    lx0, lx1, ly0, ly1 = math.log10(xs[0]), math.log10(xs[-1]), -1, 3
    px = lambda v: L + (math.log10(v) - lx0) / (lx1 - lx0) * (W - L - R)
    py = lambda v: B - (math.log10(v) - ly0) / (ly1 - ly0) * (B - T)
    b = [text(W / 2, 24, "E3 월 비용: 서버리스 vs EC2 (USD, 로그 축)", 16, weight="bold")]
    for e in range(ly0, ly1 + 1):
        b += [f"<line x1='{L}' x2='{W - R}' y1='{py(10 ** e)}' y2='{py(10 ** e)}' stroke='#ddd'/>",
              text(L - 8, py(10 ** e) + 4, f"${10 ** e:g}", 11, "end")]
    for v in xs:
        b.append(text(px(v), B + 18, f"{v:,}", 11))
    b.append(text((L + W - R) / 2, B + 38, "월 요청 수", 12))
    for name, key, col in series:
        pts = " ".join(f"{px(r['monthly_requests']):.1f},{py(r[key]):.1f}" for r in rows)
        b.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='2.5'/>")
        b += [f"<circle cx='{px(r['monthly_requests']):.1f}' cy='{py(r[key]):.1f}' r='4' fill='{col}'/>" for r in rows]
    be = c["break_even_monthly_requests_with_free_tier"]
    b += [f"<line x1='{px(be):.1f}' x2='{px(be):.1f}' y1='{T}' y2='{B}' stroke='#888' stroke-dasharray='4 4'/>",
          text(px(be) - 6, T + 14, f"손익분기 약 {be / 10000:.0f}만 요청/월", 12, "end", fill="#555")]
    for i, (name, _, col) in enumerate(series):
        x = L + 10 + i * 280
        b += [f"<rect x='{x}' y='{H - 22}' width='12' height='12' fill='{col}'/>", text(x + 18, H - 12, name, 12, "start")]
    return svg(W, H, b)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn in (("e1_hit3", e1), ("latency", latency), ("cost", cost)):
        (OUT / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print(OUT / f"{name}.svg")
