#!/usr/bin/env bash
# rag-index 배포 (AWS CLI만 사용). 실행 전 build/index_lambda.zip 필요(scripts/package_lambda.py).
# 만드는 리소스: 로그 그룹(보존 14일), Lambda 함수 rag-index(VPC 없음), S3 호출 권한, 버킷 알림(raw/*.pdf -> rag-index)
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash(Windows)가 /aws/lambda/... 를 C:/Program Files/Git/... 로 바꾸는 것 방지
cd "$(dirname "$0")/.."
REGION=ap-southeast-2
BUCKET=$(grep -E '^BUCKET_NAME=' .env | cut -d= -f2- | tr -d '\r"'"'"' ')
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ROLE_ARN=arn:aws:iam::${ACCOUNT}:role/rag-lambda-exec-role
FN=rag-index

# 1) 로그 그룹을 먼저 만들고 보존 14일 (함수가 자동 생성하면 보존 기간이 무기한이 됨)
aws logs create-log-group --log-group-name /aws/lambda/$FN --region $REGION 2>/dev/null || true
aws logs put-retention-policy --log-group-name /aws/lambda/$FN --retention-in-days 14 --region $REGION

# 2) 함수 생성: Python 3.12, x86_64, 메모리 1024MB, 제한 시간 900초, VPC 설정 없음
aws lambda create-function --function-name $FN --region $REGION \
  --runtime python3.12 --architectures x86_64 --handler index_handler.handler \
  --role "$ROLE_ARN" --zip-file fileb://build/index_lambda.zip \
  --memory-size 1024 --timeout 900 \
  --environment "Variables={STRATEGY=A,INDEX_PREFIX=index/}" \
  --query '[FunctionArn,State]' --output text
aws lambda wait function-active-v2 --function-name $FN --region $REGION

# 3) S3가 이 함수를 호출할 수 있게 허용 (이 버킷, 이 계정에서 온 이벤트만)
aws lambda add-permission --function-name $FN --region $REGION \
  --statement-id s3-raw-trigger --action lambda:InvokeFunction --principal s3.amazonaws.com \
  --source-arn arn:aws:s3:::$BUCKET --source-account $ACCOUNT --query Statement --output text

# 4) 버킷 알림: raw/ 접두사 + .pdf 접미사의 ObjectCreated만 (index/ 쓰기는 트리거 안 됨)
FN_ARN=$(aws lambda get-function --function-name $FN --region $REGION --query Configuration.FunctionArn --output text)
aws s3api put-bucket-notification-configuration --bucket "$BUCKET" --region $REGION --notification-configuration "{
  \"LambdaFunctionConfigurations\": [{
    \"Id\": \"rag-index-raw-pdf\",
    \"LambdaFunctionArn\": \"$FN_ARN\",
    \"Events\": [\"s3:ObjectCreated:*\"],
    \"Filter\": {\"Key\": {\"FilterRules\": [{\"Name\": \"prefix\", \"Value\": \"raw/\"}, {\"Name\": \"suffix\", \"Value\": \".pdf\"}]}}
  }]}"
aws s3api get-bucket-notification-configuration --bucket "$BUCKET" --region $REGION
echo "deploy_index done"
