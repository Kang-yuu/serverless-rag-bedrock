"""평가셋 대상 항목 추출 재현 스크립트.
초기(2026-11) 이 방식으로 목차(PDF 2~11쪽)를 파싱해 172개 항목 표본틀을 만들고,
장별 배분에 따라 seed 42로 층화 무작위 추출하였다.
※ 이 파싱은 실제 174개 항목 중 2개를 놓친다(표본틀 172개). 재현을 위해 그대로 둔다.
사용법: python sample_eval_items.py <PDF 경로>   (poppler-utils의 pdftotext 필요)
"""
import subprocess, re, random, sys, json
from collections import Counter

pdf = sys.argv[1]
t = subprocess.run(['pdftotext', '-f', '2', '-l', '11', pdf, '-'], capture_output=True, text=True).stdout
t = re.sub(r'[·.]{3,}', ' @', t); t = ' '.join(t.split())
toks = re.split(r'(?=\b\d{2} [가-힣])|(?=[\U000F0000-\U000FFFFF])|(?=\b\d{1,3}\. )', t)
items = []; ch = ''
for s in toks:
    s = s.strip()
    if not s: continue
    m = re.match(r'^(\d{1,3})\. (.+?) @ ?(\d+)', s)
    if m:
        items.append(dict(ch=ch, no=int(m[1]), title=m[2].strip(), book=int(m[3]), pdf=int(m[3]) + 22)); continue
    if re.match(r'^\d{2} [가-힣]', s): ch = s[:2]

alloc = {'01':6,'02':2,'03':2,'04':4,'05':3,'06':3,'07':2,'08':2,'09':2,'10':2,'11':2}
random.seed(42)
pick = []
for c, n in alloc.items():
    pool = [it for it in items if it['ch'] == c]
    pick += sorted(random.sample(pool, n), key=lambda x: x['no'])

cnt = Counter(it['ch'] for it in items)
print('표본틀 항목 수:', len(items))
print('장별 항목 수:', dict(sorted(cnt.items())))
missing = sorted(set(range(1, 175)) - {it['no'] for it in items})
print('목차 번호 1~174 중 파싱에서 빠진 번호:', missing)
print('추출된 item_no:', [it['no'] for it in pick])
