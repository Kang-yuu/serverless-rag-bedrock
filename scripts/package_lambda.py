"""Lambda 배포 zip 생성 (python 3.12, x86_64). AWS 호출 없음. 리눅스용 wheel을 PyPI에서 받는다.

python scripts/package_lambda.py  ->  build/index_lambda.zip, build/query_lambda.zip
- numpy: 두 함수 모두 zip에 직접 넣는다(로컬과 같은 1.26.2). AWS SDK for pandas 레이어는 시드니에서 사용 가능하나
  (AWSSDKPandas-Python312:32, zip 61MB) pandas·pyarrow 등 불필요한 패키지까지 실려 콜드 스타트가 커지고,
  index 함수는 pymupdf와 합쳐 250MB(압축 해제) 한도에 가까워질 위험이 있어 쓰지 않는다.
- pymupdf: index 함수만. boto3: Lambda 런타임 내장.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
COMMON = ["src/bedrock.py", "src/search.py", "config.json"]
TARGETS = {
    # pymupdf는 로컬과 같은 버전으로 고정. 미고정 시 manylinux2014 태그 기준 1.26.0이 설치돼
    # 조각 1개(A-0109)에 공백 1자 차이가 났다(2026-11-18). 1.28.x는 manylinux_2_28 wheel이라 태그를 함께 준다.
    "index_lambda": (COMMON + ["src/extract.py", "src/chunk.py", "lambda/index_handler.py"], ["numpy==1.26.2", "pymupdf==1.28.2"]),
    "query_lambda": (COMMON + ["lambda/query_handler.py"], ["numpy==1.26.2"]),
}


def zip_dir(src, dest):
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(src))


def dir_size(d):
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


if __name__ == "__main__":
    shutil.rmtree(BUILD, ignore_errors=True)
    for name, (files, pkgs) in TARGETS.items():
        d = BUILD / name
        d.mkdir(parents=True)
        for f in files:
            shutil.copy(ROOT / f, d / Path(f).name)
        subprocess.run([sys.executable, "-m", "pip", "install", *pkgs, "--target", str(d), "--quiet",
                        "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_28_x86_64",
                        "--python-version", "3.12",
                        "--only-binary=:all:", "--no-deps"], check=True)
        zip_dir(d, BUILD / f"{name}.zip")
        print(f"{name}.zip {(BUILD / f'{name}.zip').stat().st_size / 1e6:.1f} MB (압축 해제 {dir_size(d) / 1e6:.1f} MB)")
