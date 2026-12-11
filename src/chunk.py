"""data/pages.jsonl -> 청킹 A(항목) / B500 / B1000 -> data/chunks_{strategy}.jsonl

조각: {chunk_id, strategy, item_no[], item_title[], pdf_pages[], text, char_len}
item_no/item_title는 조각이 걸친 항목 목록(A는 항상 1개, B는 여러 개일 수 있음).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import raw_pages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "2026_한_권으로_통하는_고용노동정책.pdf"
PAGES = ROOT / "data" / "pages.jsonl"
OFFSET = 22  # PDF 쪽 = 책 쪽 + 22
# 목차에 점선이 없는 부록 장(12, 13). 시작 PDF 쪽은 본문에서 확인.
APPENDIX = [("A12", "2026년부터 이렇게 달라집니다", 316), ("A13", "고용노동부 소속기관 안내", 324)]


def toc_items(pdf=PDF, backend="pymupdf"):
    """목차(PDF 2~11쪽)의 `N. 항목명 ····· 책쪽` -> [(item_no, title, start_pdf_page)]"""
    t = "\n".join(raw_pages(pdf, 2, 11, backend))
    # 점선이 짧거나(64) 아예 없는(95) 항목이 있어, 번호를 1부터 차례로 찾아 다음 번호 전까지를 자른다.
    items, pos, n = [], 0, 1
    starts = []
    while (m := re.compile(rf"(?<!\d){n}\. ").search(t, pos)):
        starts.append(m)
        pos, n = m.end(), n + 1
    for i, m in enumerate(starts):
        seg = t[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(t)]
        # 쪽 번호: 앞이 숫자·'.'가 아닌 독립 숫자(제목 속 "4.5"의 5 제외)
        title, page = re.match(r"\s*(.+?)[\s·]*(?<![\d.])(\d+)\s", seg + " ", re.S).groups()
        items.append((i + 1, " ".join(title.split()), int(page) + OFFSET))
    pages = [p for _, _, p in items]
    bad = [items[i] for i in range(1, len(items)) if pages[i] < pages[i - 1]]
    assert not bad, f"목차 쪽 번호가 단조 증가하지 않음: {bad}"
    return items + APPENDIX


def item_ranges(pages, items):
    """[(item_no, title, [pdf_pages])]. 항목 끝 = 다음 항목 시작 - 1."""
    last = max(pages)
    out = []
    for i, (no, title, start) in enumerate(items):
        end = items[i + 1][2] - 1 if i + 1 < len(items) else last
        if isinstance(no, int):  # 본문 첫 줄이 "01 제목" / "172 제목" 형식인지 확인
            assert re.match(rf"0?{no} ", pages[start]), (no, pages[start][:30])
        out.append((no, title, list(range(start, end + 1))))
    assert out[0][2][0] == min(pages)
    return out


def flatten(pages, ranges):
    """전체 텍스트 + 글자 위치별 (pdf_page, item 인덱스). 쪽 사이는 '\n'으로 잇는다."""
    text, page_of, item_of = [], [], []
    for idx, (_, _, pgs) in enumerate(ranges):
        for p in pgs:
            if not pages[p]:
                continue
            s = pages[p] + "\n"
            text.append(s)
            page_of += [p] * len(s)
            item_of += [idx] * len(s)
    return "".join(text), page_of, item_of


def windows(n, size, overlap):
    step = size - overlap
    starts = range(0, max(n - overlap, 1), step)
    return [(s, min(s + size, n)) for s in starts]


def make_chunk(strategy, k, text, page_of, item_of, s, e, ranges):
    body = text[s:e].strip()
    idxs = sorted(set(item_of[s:e]))
    return {
        "chunk_id": f"{strategy}-{k:04d}",
        "strategy": strategy,
        "item_no": [ranges[i][0] for i in idxs],
        "item_title": [ranges[i][1] for i in idxs],
        "pdf_pages": sorted(set(page_of[s:e])),
        "text": body,
        "char_len": len(body),
    }


def chunk_items(pages, ranges, size=1500, overlap=200):
    text, page_of, item_of = flatten(pages, ranges)
    out = []
    for idx in range(len(ranges)):
        lo = item_of.index(idx)
        hi = len(item_of) - item_of[::-1].index(idx)
        for s, e in windows(hi - lo, size, overlap) if hi - lo > size else [(0, hi - lo)]:
            out.append(make_chunk("A", len(out), text, page_of, item_of, lo + s, lo + e, ranges))
    return out


def chunk_fixed(pages, ranges, size, overlap=100):
    text, page_of, item_of = flatten(pages, ranges)
    return [make_chunk(f"B{size}", k, text, page_of, item_of, s, e, ranges)
            for k, (s, e) in enumerate(windows(len(text), size, overlap))]


STRATEGIES = {
    "A": chunk_items,
    "B500": lambda p, r: chunk_fixed(p, r, 500),
    "B1000": lambda p, r: chunk_fixed(p, r, 1000),
}


def build_chunks(pages, pdf=PDF, backend="pymupdf", strategies=tuple(STRATEGIES)):
    """pages: {pdf_page: 정제 텍스트} -> {strategy: [chunk]}. Lambda 인덱서도 이 함수를 쓴다."""
    ranges = item_ranges(pages, toc_items(pdf, backend))
    return {s: STRATEGIES[s](pages, ranges) for s in strategies}


if __name__ == "__main__":
    assert windows(10, 4, 1) == [(0, 4), (3, 7), (6, 10)]
    pages = {p["pdf_page"]: p["text"] for p in map(json.loads, open(PAGES, encoding="utf-8"))}
    for name, chunks in build_chunks(pages).items():
        with open(ROOT / "data" / f"chunks_{name}.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        lens = sorted(c["char_len"] for c in chunks)
        print(f"{name}: n={len(chunks)} len min/median/max={lens[0]}/{lens[len(lens)//2]}/{lens[-1]}")
