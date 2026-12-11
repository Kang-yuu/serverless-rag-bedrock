#!/bin/bash
# 사용법: bash setup_iam.sh 버킷이름
set -e
B="$1"; R=ap-southeast-2
if [ -z "$B" ]; then echo "사용법: bash setup_iam.sh 버킷이름"; exit 1; fi
if ! [[ "$B" =~ ^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$ ]]; then echo "버킷 이름은 소문자, 숫자, 하이픈만, 3~63자"; exit 1; fi
ACCT=$(aws sts get-caller-identity --query Account --output text)
PARN=arn:aws:iam::$ACCT:policy/rag-user-policy
mkdir -p ~/rag-iam && cd ~/rag-iam

cat > user.json << 'EOF'
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "BedrockInvoke", "Effect": "Allow",
     "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
     "Resource": ["arn:aws:bedrock:*::foundation-model/*", "arn:aws:bedrock:*:ACCOUNT_ID:inference-profile/*"]},
    {"Sid": "BedrockRead", "Effect": "Allow",
     "Action": ["bedrock:ListFoundationModels", "bedrock:GetFoundationModel", "bedrock:ListInferenceProfiles", "bedrock:GetInferenceProfile"],
     "Resource": "*"},
    {"Sid": "S3Bucket", "Effect": "Allow",
     "Action": ["s3:CreateBucket", "s3:DeleteBucket", "s3:ListBucket", "s3:GetBucketLocation", "s3:GetBucketNotification", "s3:PutBucketNotification"],
     "Resource": "arn:aws:s3:::BUCKET_NAME"},
    {"Sid": "S3Objects", "Effect": "Allow",
     "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
     "Resource": "arn:aws:s3:::BUCKET_NAME/*"},
    {"Sid": "LambdaFunctions", "Effect": "Allow",
     "Action": ["lambda:CreateFunction", "lambda:DeleteFunction", "lambda:GetFunction", "lambda:GetFunctionConfiguration",
                "lambda:UpdateFunctionCode", "lambda:UpdateFunctionConfiguration", "lambda:InvokeFunction",
                "lambda:AddPermission", "lambda:RemovePermission", "lambda:GetPolicy",
                "lambda:CreateFunctionUrlConfig", "lambda:GetFunctionUrlConfig", "lambda:UpdateFunctionUrlConfig",
                "lambda:DeleteFunctionUrlConfig", "lambda:InvokeFunctionUrl"],
     "Resource": "arn:aws:lambda:ap-southeast-2:ACCOUNT_ID:function:rag-*"},
    {"Sid": "LambdaLayers", "Effect": "Allow",
     "Action": ["lambda:PublishLayerVersion", "lambda:GetLayerVersion", "lambda:DeleteLayerVersion", "lambda:ListLayerVersions"],
     "Resource": ["arn:aws:lambda:ap-southeast-2:ACCOUNT_ID:layer:rag-*", "arn:aws:lambda:ap-southeast-2:ACCOUNT_ID:layer:rag-*:*"]},
    {"Sid": "AwsManagedNumpyLayer", "Effect": "Allow",
     "Action": "lambda:GetLayerVersion",
     "Resource": "arn:aws:lambda:ap-southeast-2:336392948345:layer:AWSSDKPandas-Python312:*"},
    {"Sid": "LambdaList", "Effect": "Allow",
     "Action": ["lambda:ListFunctions", "lambda:ListLayers", "lambda:GetAccountSettings"],
     "Resource": "*"},
    {"Sid": "PassExecRoleToLambdaOnly", "Effect": "Allow",
     "Action": "iam:PassRole",
     "Resource": "arn:aws:iam::ACCOUNT_ID:role/rag-lambda-exec-role",
     "Condition": {"StringEquals": {"iam:PassedToService": "lambda.amazonaws.com"}}},
    {"Sid": "ReadExecRole", "Effect": "Allow",
     "Action": "iam:GetRole",
     "Resource": "arn:aws:iam::ACCOUNT_ID:role/rag-lambda-exec-role"},
    {"Sid": "LogsOwnGroups", "Effect": "Allow",
     "Action": ["logs:DescribeLogStreams", "logs:GetLogEvents", "logs:FilterLogEvents", "logs:StartQuery",
                "logs:PutRetentionPolicy", "logs:CreateLogGroup", "logs:DeleteLogGroup"],
     "Resource": ["arn:aws:logs:ap-southeast-2:ACCOUNT_ID:log-group:/aws/lambda/rag-*",
                  "arn:aws:logs:ap-southeast-2:ACCOUNT_ID:log-group:/aws/lambda/rag-*:*"]},
    {"Sid": "LogsAndMetricsRead", "Effect": "Allow",
     "Action": ["logs:DescribeLogGroups", "logs:GetQueryResults", "logs:StopQuery",
                "cloudwatch:GetMetricData", "cloudwatch:GetMetricStatistics", "cloudwatch:ListMetrics"],
     "Resource": "*"},
    {"Sid": "CostReadOptional", "Effect": "Allow",
     "Action": ["ce:GetCostAndUsage", "budgets:ViewBudget"],
     "Resource": "*"}
  ]
}
EOF
cat > trust.json << 'EOF'
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}
  ]
}
EOF
cat > exec.json << 'EOF'
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "Logs", "Effect": "Allow",
     "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
     "Resource": ["arn:aws:logs:ap-southeast-2:ACCOUNT_ID:log-group:/aws/lambda/rag-*",
                  "arn:aws:logs:ap-southeast-2:ACCOUNT_ID:log-group:/aws/lambda/rag-*:*"]},
    {"Sid": "S3Read", "Effect": "Allow",
     "Action": ["s3:GetObject"],
     "Resource": "arn:aws:s3:::BUCKET_NAME/*"},
    {"Sid": "S3WriteIndexOnly", "Effect": "Allow",
     "Action": ["s3:PutObject"],
     "Resource": "arn:aws:s3:::BUCKET_NAME/index/*"},
    {"Sid": "S3List", "Effect": "Allow",
     "Action": "s3:ListBucket",
     "Resource": "arn:aws:s3:::BUCKET_NAME"},
    {"Sid": "Bedrock", "Effect": "Allow",
     "Action": ["bedrock:InvokeModel"],
     "Resource": ["arn:aws:bedrock:*::foundation-model/*", "arn:aws:bedrock:*:ACCOUNT_ID:inference-profile/*"]}
  ]
}
EOF
sed -i "s/ACCOUNT_ID/$ACCT/g; s/BUCKET_NAME/$B/g" user.json exec.json

echo "[1/4] 버킷 생성: $B"
if aws s3api head-bucket --bucket "$B" 2>/dev/null; then
  echo "  이미 내 계정에 있는 버킷이라 건너뜀"
else
  aws s3api create-bucket --bucket "$B" --region $R --create-bucket-configuration LocationConstraint=$R > /dev/null
  echo "  생성 완료"
fi

echo "[2/4] rag-user-policy 갱신"
for v in $(aws iam list-policy-versions --policy-arn $PARN --query 'Versions[?IsDefaultVersion==`false`].VersionId' --output text); do
  aws iam delete-policy-version --policy-arn $PARN --version-id $v
done
aws iam create-policy-version --policy-arn $PARN --policy-document file://user.json --set-as-default > /dev/null
echo "  완료"

echo "[3/4] rag-lambda-exec-role 생성"
if aws iam get-role --role-name rag-lambda-exec-role > /dev/null 2>&1; then
  echo "  이미 있어서 생성은 건너뜀"
else
  aws iam create-role --role-name rag-lambda-exec-role --assume-role-policy-document file://trust.json > /dev/null
  echo "  생성 완료"
fi
aws iam put-role-policy --role-name rag-lambda-exec-role --policy-name rag-lambda-exec-policy --policy-document file://exec.json
echo "  인라인 정책 rag-lambda-exec-policy 연결 완료"

echo "[4/4] 확인"
V=$(aws iam get-policy --policy-arn $PARN --query Policy.DefaultVersionId --output text)
echo "== rag-user-policy"
aws iam get-policy-version --policy-arn $PARN --version-id $V --output json | grep -oE 'arn:aws:s3:::[^"]*|ap-(northeast|southeast)-2' | sort -u
echo "== rag-lambda-exec-role"
aws iam get-role-policy --role-name rag-lambda-exec-role --policy-name rag-lambda-exec-policy --output json | grep -oE 'arn:aws:s3:::[^"]*|ap-(northeast|southeast)-2' | sort -u
echo "== rag-user-policy가 연결된 사용자"
aws iam list-entities-for-policy --policy-arn $PARN --query 'PolicyUsers[].UserName' --output text
echo
echo ".env에 넣을 줄:  BUCKET_NAME=$B"
