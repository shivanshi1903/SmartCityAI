from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_UPLOADS_DIR = DATA_DIR / "sample_uploads"
MODELS_DIR = PROJECT_ROOT / "models"

for _d in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_UPLOADS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def resolve_database_url() -> str:
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    sqlite_path = PROJECT_ROOT / "data" / "smartcity_local.db"
    return f"sqlite:///{sqlite_path.as_posix()}"


DATABASE_URL = resolve_database_url()
IS_POSTGRES = DATABASE_URL.startswith("postgresql")

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "smartcity-ai-dev-secret-change-in-production-2026")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "720"))

# Optional AWS configuration (used only when credentials / resources are configured)
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET", "")
AWS_BEDROCK_MODEL_ID = os.getenv("AWS_BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
AWS_SAGEMAKER_ENDPOINT_PREFIX = os.getenv("AWS_SAGEMAKER_ENDPOINT_PREFIX", "")
AWS_COGNITO_USER_POOL_ID = os.getenv("AWS_COGNITO_USER_POOL_ID", "")
