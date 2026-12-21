"""Liveness probe: answers as long as the process serves requests."""

from typing import Literal

import structlog
from fastapi import APIRouter
from pydantic import BaseModel

logger = structlog.get_logger(__name__)

router = APIRouter()


class HealthResponse(BaseModel):
    status: Literal["ok"]


@router.get("/health")
def check_health() -> HealthResponse:
    logger.info("health_checked")
    return HealthResponse(status="ok")
