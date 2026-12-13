from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import settings


class AWSAdapter:
    """AWS architecture adapter (S3, SageMaker, Bedrock, CloudWatch, Cognito) with safe local no-op mode."""

    def __init__(self) -> None:
        self._boto3 = None
        self._checked_boto3 = False

    def _get_boto3(self):
        if not self._checked_boto3:
            self._checked_boto3 = True
            try:
                import boto3  # type: ignore

                self._boto3 = boto3
            except Exception:
                self._boto3 = None
        return self._boto3

    def status(self) -> Dict[str, Any]:
        return {
            "boto3_available": self._get_boto3() is not None if settings.aws_s3_bucket else False,
            "region": settings.aws_region,
            "s3_configured": bool(settings.aws_s3_bucket),
            "s3_bucket": settings.aws_s3_bucket or None,
            "sagemaker_configured": bool(settings.aws_sagemaker_endpoint_prefix),
            "bedrock_model_id": settings.aws_bedrock_model_id,
            "cognito_configured": bool(settings.aws_cognito_user_pool_id and settings.aws_cognito_client_id),
            "rds_postgres_active": settings.is_postgres,
            "cloudwatch_log_group": settings.cloudwatch_log_group,
        }

    def upload_file_to_s3(self, local_path: Path, s3_key: str) -> Optional[str]:
        boto3 = self._get_boto3()
        if not settings.aws_s3_bucket or boto3 is None:
            return None
        try:
            s3 = boto3.client("s3", region_name=settings.aws_region)
            s3.upload_file(str(local_path), settings.aws_s3_bucket, s3_key)
            return f"s3://{settings.aws_s3_bucket}/{s3_key}"
        except Exception:
            return None

    def publish_cloudwatch_metric(self, metric_name: str, value: float, unit: str = "Count") -> bool:
        if not settings.aws_s3_bucket:
            return False
        boto3 = self._get_boto3()
        if boto3 is None:
            return False
        try:
            cw = boto3.client("cloudwatch", region_name=settings.aws_region)
            cw.put_metric_data(
                Namespace="SmartCityAI",
                MetricData=[{"MetricName": metric_name, "Value": float(value), "Unit": unit}],
            )
            return True
        except Exception:
            return False

    def invoke_bedrock(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        if not settings.aws_s3_bucket and not settings.aws_bedrock_model_id:
            return None
        # Only attempt Bedrock if AWS credentials exist in environment
        import os

        if not (os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE")):
            return None
        boto3 = self._get_boto3()
        if boto3 is None:
            return None
        try:
            client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
            body = json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 600,
                    "temperature": 0.2,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
            )
            resp = client.invoke_model(modelId=settings.aws_bedrock_model_id, body=body)
            payload = json.loads(resp["body"].read().decode("utf-8"))
            content = payload.get("content", [])
            if content and isinstance(content, list):
                return content[0].get("text")
            return None
        except Exception:
            return None


aws_adapter = AWSAdapter()
