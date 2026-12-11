# AWS Bedrock 기반 서버리스 RAG(검색 증강 생성) 질의응답 파이프라인 설계 및 구현

대규모 언어 모델을 공공 정책 안내에 활용하려면 최신 문서를 근거로 답하게 하는 검색 증강 생성(RAG)이 필요하다. 그러나 일반적인 RAG 구성은 벡터 데이터베이스와 애플리케이션 서버를 계속 실행 상태로 두어야 하므로, 요청이 많지 않은 서비스에서도 고정 비용이 발생한다. 본 연구는 상시 가동하는 서버 없이 AWS Lambda와 Amazon Bedrock만으로 RAG 기반 질의응답 시스템을 구축하고, 이 시스템이 실제 정책 안내서를 대상으로 실사용 가능한 수준의 답변 정확도, 응답 시간, 운영 비용, 확장성을 갖추는지를 실측으로 검증하였다.

- 문서: [『2026 한 권으로 통하는 고용노동정책』](https://www.moel.go.kr/info/publicdata/majorpublish/majorPublishView.do?bbs_seq=20260201254)(335쪽, 정책 항목 174개). 인덱싱 범위는 PDF 24~335쪽.
- 리전: `ap-southeast-2`(시드니)
- 임베딩: `amazon.titan-embed-text-v2:0` (1024차원)
- 생성: `amazon.nova-lite-v1:0` (비교용 `amazon.nova-micro-v1:0`)
- 검색: Dense(코사인) + BM25(글자 bigram)의 RRF 결합(hybrid), 청킹 A(항목 단위)

## 배경

대규모 언어 모델(LLM)은 일상적인 말로 된 질문에도 자연스러운 문장으로 답할 수 있어, 공공부문에서도 민원 대응 등으로 활용 범위가 넓어지고 있다.

그러나 LLM은 학습 데이터에 담긴 지식만으로 답하므로 학습 시점 이후에 바뀐 정보를 알지 못하고, 근거와 맞지 않는 내용을 그럴듯하게 만들어 내는 환각(hallucination) 현상도 보인다.

이를 보완하는 검색 증강 생성(RAG)은 질문과 관련된 문서를 찾아 근거로 제시하지만, 일반적인 구성은 벡터 데이터베이스와 애플리케이션 서버를 계속 실행 상태로 두어야 한다.

그 결과 요청이 없는 시간에도 비용이 발생하고 보안 패치·장애 대응 같은 서버 관리 업무가 뒤따르며, 전담 운영 인력이 없는 소규모 기관에는 이 부담이 도입의 장벽이 된다.

대안으로, 요청이 들어올 때만 실행 시간만큼 과금하는 서버리스 컴퓨팅과 사용한 토큰만큼 과금하는 관리형 LLM 서비스(Amazon Bedrock)를 결합하면 상시 가동 서버 없이 쓴 만큼만 비용이 드는 RAG를 구성할 수 있다.

## 아키텍처

![아키텍처](docs/architecture.png)

- 인덱스는 콜드 스타트에서 한 번 읽어 전역 변수에 캐시합니다.
- Knowledge Bases·OpenSearch·VPC를 쓰지 않아 상시 요금이 없습니다.

## 주요 결과 (평가셋 30문항)

**E1 검색 정확도** (`results/20261118_100521_e1_compare/`)

| 검색기 | 청킹 | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|---|
| hybrid | A (항목) | 0.767 (23/30) | 0.967 (29/30) | 1.000 (30/30) | 0.869 |
| BM25 | A | 0.800 (24/30) | 1.000 (30/30) | 1.000 (30/30) | 0.900 |
| dense | A | 0.700 (21/30) | 0.867 (26/30) | 0.900 (27/30) | 0.768 |
| dense | B500 | 0.433 (13/30) | 0.600 (18/30) | 0.733 (22/30) | 0.538 |
| dense | B1000 | 0.367 (11/30) | 0.500 (15/30) | 0.633 (19/30) | 0.447 |

![E1 Hit@3](docs/e1_hit3.svg)

**답변 정확도** (사람 채점, `results/20261118_154512_e2_quality_rag_vs_no_rag/`): RAG 29/30 정답, 검색 없는 같은 모델은 4/30.

**E2 지연 시간** (`results/20261118_113515_e2_coldwarm/`, 한국 클라이언트 → 시드니, p50)

| | 클라이언트 왕복 | Lambda Duration |
|---|---|---|
| 콜드 (10회) | 3,525 ms | 1,706 ms |
| 웜 (10회) | 1,841 ms | 1,002 ms |

![E2 지연 시간 구성](docs/latency.svg)

**E3 비용** (`results/20261118_115847_e3_cost/`): 요청당 약 $0.00036. 측정 실험 전체 비용은 약 $0.058. 같은 기능을 EC2(t4g.nano) 상시 운영으로 할 때(월 $8.29 고정)와 비교한 손익분기점은 월 약 11만 요청입니다(Lambda 무료 사용량 반영 시 약 20만).

![E3 월 비용](docs/cost.svg)

## 폴더

```
src/       추출·청킹·임베딩·검색·평가·생성 공통 코드
lambda/    index_handler.py, query_handler.py
scripts/   배포·측정·집계 스크립트
app/       Streamlit 시연 화면 (Function URL 호출 클라이언트)
docs/      README 그림 (그래프는 scripts/make_figures.py로 생성)
data/      평가셋 eval_questions_v2.csv (원문 PDF는 포함하지 않음)
results/   실험 결과 (타임스탬프 폴더별)
config.json  리전·모델 ID·단가(출처 포함)
```

## 재현 방법

Python 3.12, AWS CLI, 그리고 Bedrock 모델 접근 권한이 있는 IAM 사용자가 필요합니다.

```bash
pip install -r requirements.txt
```

**1. 원문 준비**: [고용노동부 주요 발간물](https://www.moel.go.kr/info/publicdata/majorpublish/majorPublishView.do?bbs_seq=20260201254)에서 PDF를 받아 `data/2026_한_권으로_통하는_고용노동정책.pdf`로 저장합니다. 저작권 때문에 이 저장소에는 포함하지 않았습니다.

**2. 로컬 파이프라인** (2~3번 단계만 Bedrock을 호출하며, 비용은 수 센트 이하입니다)

```bash
python src/extract.py                       # data/pages.jsonl
python scripts/verify_gold.py               # 평가셋 정답 문구가 원문에 있는지 확인
python src/chunk.py                         # data/chunks_{A,B500,B1000}.jsonl
python src/embed.py --estimate              # 예상 토큰·비용만 출력
python src/embed.py A B500 B1000 questions  # data/emb_*.npy
python src/evaluate.py bm25                 # E1 (AWS 호출 없음)
python src/evaluate.py dense
python src/generate.py --sample 5           # 생성 테스트
```

**3. 배포** (AWS CLI만 사용합니다. 먼저 `.env`에 `BUCKET_NAME=...`을 적습니다)

```bash
python scripts/test_lambda_local.py   # AWS 호출 없이 핸들러 점검
python scripts/package_lambda.py      # build/*.zip
bash scripts/setup_iam.sh <버킷이름>   # 최소 권한 정책·실행 역할 (관리자 권한 필요)
bash scripts/deploy_index.sh
bash scripts/deploy_query.sh          # 출력된 Function URL을 .env의 FUNCTION_URL에 적는다
python scripts/smoke_query.py <function_url>
```

**4. 측정**: `scripts/e2_run.py`(지연 시간·동시성), `scripts/e3_cost.py`(비용), `scripts/e2_no_rag.py`(검색 없는 기준선)를 차례로 실행합니다.

**5. 시연**: `streamlit run app/app.py`

## 비용·보안 주의

- Function URL은 `AWS_IAM` 인증만 사용합니다. `NONE`으로 공개하지 마세요.
- 인덱싱 트리거는 `raw/`에만 걸고, 결과는 `index/`에 씁니다. 두 위치가 겹치면 무한 루프가 생깁니다.
- 로그 그룹 보존 기간은 14일입니다.
- 실험이 끝나면 Lambda 함수, Function URL, 로그 그룹, S3 객체를 삭제하세요.

## 한계

- PDF 표는 추출할 때 칸이 깨집니다. 표 관련 질문의 오답은 한계로 분석했습니다.
- 평가셋은 30문항으로 규모가 작습니다.
