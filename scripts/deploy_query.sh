#!/usr/bin/env bash
# rag-query 배포 (AWS CLI만 사용). 실행 전 build/query_lambda.zip 필요(scripts/package_lambda.py).
# 만드는 리소스: 로그 그룹(보존 14일), Lambda 함수 rag-query(VPC 없음), Function URL(AWS_IAM), 호출 권한(myGraduation만)
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash 경로 변환 방지
cd "$(dirname "$0")/.."
REGION=ap-southeast-2
BUCKET=$(grep -E '^BUCKET_NAME=' .env | cut -d= -f2- | tr -d '\r"'"'"' ')
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
CALLER=$(aws sts get-caller-identity --query Arn --output text)   # 이 IAM 사용자만 URL 호출 허용
ROLE_ARN=arn:aws:iam::${ACCOUNT}:role/rag-lambda-exec-role
FN=rag-query

# 1) 로그 그룹 + 보존 14일
aws logs create-log-group --log-group-name /aws/lambda/$FN --region $REGION 2>/dev/null || true
aws logs put-retention-policy --log-group-name /aws/lambda/$FN --retention-in-days 14 --region $REGION

# 2) 함수: Python 3.12, x86_64, 1024MB, 30초, VPC 없음. 검색 = 청킹 A + 하이브리드, 생성 모델은 config.json(nova-lite)
aws lambda create-function --function-name $FN --region $REGION \
  --runtime python3.12 --architectures x86_64 --handler query_handler.handler \
  --role "$ROLE_ARN" --zip-file fileb://build/query_lambda.zip \
  --memory-size 1024 --timeout 30 \
  --environment "Variables={INDEX_BUCKET=$BUCKET,INDEX_PREFIX=index/,STRATEGY=A,RETRIEVER=hybrid}" \
  --query '[FunctionArn,State]' --output text
aws lambda wait function-active-v2 --function-name $FN --region $REGION

# 3) Function URL: 인증 AWS_IAM (NONE 금지)
aws lambda create-function-url-config --function-name $FN --region $REGION --auth-type AWS_IAM \
  --query '[FunctionUrl,AuthType]' --output text

# 4) URL 호출 권한: 현재 IAM 사용자 하나에만
aws lambda add-permission --function-name $FN --region $REGION \
  --statement-id url-invoke-caller --action lambda:InvokeFunctionUrl --principal "$CALLER" \
  --function-url-auth-type AWS_IAM --query Statement --output text
aws lambda add-permission --function-name $FN --region $REGION \
  --statement-id url-invoke-caller-fn --action lambda:InvokeFunction --principal "$CALLER" \
  --invoked-via-function-url --query Statement --output text || echo "(InvokeFunction 문 추가 실패: 위 오류 확인)"
echo "deploy_query done"
