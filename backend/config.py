import os
import shutil
import tempfile
from pathlib import Path
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLES_DATA_DIR = DATA_DIR / "samples"
MODELS_DIR = ROOT_DIR / "models"

IS_SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME")) or not os.access(ROOT_DIR, os.W_OK)


def _resolve_sqlite_path() -> Path:
    bundled_db = ROOT_DIR / "smartcity_local.db"
    if not IS_SERVERLESS:
        return bundled_db
    tmp_db = Path(tempfile.gettempdir()) / "smartcity_local.db"
    if bundled_db.exists() and not tmp_db.exists():
        try:
            shutil.copy2(bundled_db, tmp_db)
        except OSError:
            pass
    return tmp_db


class Settings:
    app_name: str = os.getenv("APP_NAME", "SmartCity AI")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    environment: str = os.getenv("ENVIRONMENT", "vercel" if IS_SERVERLESS else "local")

    # PostgreSQL primary URL (AWS RDS / Docker Postgres); falls back to writable SQLite path
    database_url: str = os.getenv("DATABASE_URL", "")
    local_sqlite_path: Path = _resolve_sqlite_path()

    # JWT Auth
    jwt_secret: str = os.getenv("JWT_SECRET", "smartcity-ai-dev-jwt-secret-change-in-prod")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    access_token_expire_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "720"))

    # AWS Integration (optional in local mode, active when configured)
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    aws_s3_bucket: str = os.getenv("AWS_S3_BUCKET", "")
    aws_bedrock_model_id: str = os.getenv("AWS_BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
    aws_sagemaker_endpoint_prefix: str = os.getenv("AWS_SAGEMAKER_ENDPOINT_PREFIX", "")
    aws_cognito_user_pool_id: str = os.getenv("AWS_COGNITO_USER_POOL_ID", "")
    aws_cognito_client_id: str = os.getenv("AWS_COGNITO_CLIENT_ID", "")
    cloudwatch_log_group: str = os.getenv("CLOUDWATCH_LOG_GROUP", "/smartcity-ai/inference")

    # Upload constraints
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))

    @property
    def effective_database_url(self) -> str:
        if self.database_url and self.database_url.strip():
            return self.database_url.strip()
        return f"sqlite:///{self.local_sqlite_path.as_posix()}"

    @property
    def is_postgres(self) -> bool:
        return self.effective_database_url.startswith("postgresql")


settings = Settings()
if not IS_SERVERLESS:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DATA_DIR.mkdir(parents=True, exist_ok=True)
