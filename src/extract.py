"""PDF 텍스트 추출·정제. 기본 백엔드 pymupdf(Lambda에서도 동작), 비교용 pdftotext.

python src/extract.py [pymupdf|pdftotext]  ->  data/pages.jsonl ({pdf_page, text})
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "2026_한_권으로_통하는_고용노동정책.pdf"
OUT = ROOT / "data" / "pages.jsonl"
FIRST, LAST = 24, 335

HEADER = re.compile(r"^\d{2}\. .+ - ")  # 홀수 쪽 머리말
PAGE_NO = re.compile(r"^\d+$")          # 숫자만 있는 쪽 번호 줄
CHAPTER = re.compile(r"^\d{2}\. \S")


def raw_pages(pdf, first, last, backend="pymupdf"):
    """pdf: 경로 또는 bytes. 1부터 센 PDF 쪽 first~last의 원문 텍스트 목록."""
    if backend == "pymupdf":
        import pymupdf
        doc = pymupdf.open(stream=pdf) if isinstance(pdf, bytes) else pymupdf.open(pdf)
        return [doc[i].get_text() for i in range(first - 1, last)]
    raw = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", "-f", str(first), "-l", str(last), str(pdf), "-"],
        capture_output=True, check=True,
    ).stdout
    # pdftotext는 기호 글꼴의 사설영역 문자(U+F02EF 등)를 서로게이트 쌍(CESU-8)으로 내보낸다 -> 쌍 결합
    raw = raw.decode("utf-8", "surrogatepass").encode("utf-16", "surrogatepass").decode("utf-16")
    pages = raw.split("\f")[: last - first + 1]  # 마지막 \f 뒤 빈 문자열 제거
    assert len(pages) == last - first + 1, len(pages)
    return pages


def extract_pages(pdf=PDF, first=FIRST, last=LAST, backend="pymupdf"):
    pages = raw_pages(pdf, first, last, backend)
    # 하위 절 없는 장은 머리말에 " - "가 없다("02. 외국인력 제도 운영 및 지원", 끝에 쪽 번호가 붙기도 함).
    # ponytail: 3쪽 이상 반복되는 "NN. 제목" 줄을 머리말로 본다. 장 제목이 본문에 3번 이상 나오면 오탐.
    counts = Counter(
        k for t in pages for k in {chapter_key(l) for l in t.splitlines()} if k
    )
    running = {k for k, n in counts.items() if n >= 3}
    return [{"pdf_page": first + i, "text": clean(t, running)} for i, t in enumerate(pages)]


def chapter_key(line):
    line = line.strip()
    return re.sub(r" \d+$", "", line) if CHAPTER.match(line) else None


def clean(text, running=frozenset()):
    lines = [l.strip() for l in text.splitlines()]
    lines = [
        l for l in lines
        if l and not HEADER.match(l) and not PAGE_NO.match(l) and chapter_key(l) not in running
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    assert clean("01. 취업 취약계층 고용안정 및 취업지원 - ❶ 청년\n2\n❒ 사업목적") == "❒ 사업목적"
    backend = sys.argv[1] if len(sys.argv) > 1 else "pymupdf"
    pages = extract_pages(backend=backend)
    with OUT.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    n_chars = sum(len(p["text"]) for p in pages)
    empty = [p["pdf_page"] for p in pages if not p["text"]]
    print(f"[{backend}] pages={len(pages)} chars={n_chars} empty_pages={empty} -> {OUT}", file=sys.stderr)
