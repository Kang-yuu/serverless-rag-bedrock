"""발표·논문 캡처용 로컬 시연 화면. rag-query Function URL(AWS_IAM)을 SigV4로 서명해 호출하는 클라이언트일 뿐이다.

streamlit run app/app.py
- 자격 증명: aws configure(boto3 기본 체인). 키를 코드·파일에 쓰지 않는다.
- URL: 프로젝트 루트 .env 의 FUNCTION_URL
"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import bedrock  # noqa: E402
from load_test import signed_post  # noqa: E402

st.set_page_config(page_title="서버리스 RAG 시연", page_icon="📘")
env = dict(l.strip().split("=", 1) for l in open(ROOT / ".env", encoding="utf-8") if "=" in l and not l.startswith("#"))
URL = env.get("FUNCTION_URL", "").strip().strip("\"'")
if not URL:
    st.error(".env에 FUNCTION_URL=... 줄을 추가하세요.")
    st.stop()

ss = st.session_state
ss.setdefault("busy", False)


def ask(question):
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(signed_post(URL, {"question": question}, bedrock.config()["region"]), timeout=60) as r:
            status, body = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw[:500]}
        status = e.code
    except Exception as e:  # 네트워크 오류, 타임아웃, 자격 증명 없음
        status, body = None, {"error": f"{type(e).__name__}: {e}"}
    return {"question": question, "status": status, "body": body, "client_ms": (time.perf_counter() - t0) * 1000}


st.title("📘 2026 고용노동정책 RAG")
st.caption("AWS Lambda + Bedrock(Titan 임베딩, Nova Lite 생성) · 리전 ap-southeast-2")

with st.form("ask"):
    st.text_area("질문", key="q", height=100,
                 placeholder="예: 청년도약장려금의 지원 대상은 누구인가요?")
    st.form_submit_button("응답 대기 중…" if ss.busy else "전송", type="primary", disabled=ss.busy,
                          on_click=lambda: ss.update(pending=ss.q.strip(), busy=bool(ss.q.strip())))

if ss.busy:  # 버튼이 비활성화된 상태로 다시 그려진 뒤 호출한다
    try:
        with st.spinner("검색·생성 중…"):
            # 콜백 시점에 저장한 질문을 쓴다(disabled 변경으로 위젯이 다시 만들어지면 ss.q가 비어 400이 났음)
            ss.result = ask(ss.pending)
    finally:
        ss.busy = False
    st.rerun()

res = ss.get("result")
if res:
    body = res["body"]
    st.metric("응답 시간 (클라이언트 왕복)", f"{res['client_ms']:,.0f} ms")
    if res["status"] == 200:
        st.subheader("답변")
        st.markdown(body.get("answer") or "_(답변 없음)_")
        st.subheader("출처")
        st.dataframe(
            [{"순위": i + 1, "항목명": ", ".join(s["item_title"]),
              "PDF 쪽": ", ".join(map(str, s["pdf_pages"])), "검색 점수": s["score"]}
             for i, s in enumerate(body.get("sources", []))],
            hide_index=True, width="stretch")
    else:
        hint = " (스로틀링: 잠시 후 다시 시도)" if res["status"] in (429, 503) else ""
        st.error(f"HTTP {res['status']}{hint}\n\n{body.get('error')} {body.get('detail', '')}")
    if body.get("request_id"):
        st.caption(f"request_id: {body['request_id']}")
