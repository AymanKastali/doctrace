"""Health probes: liveness (the process serves requests) and readiness (its dependencies do)."""

from http import HTTPStatus
from typing import Literal

import structlog
from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from doctrace_api.readiness.probe import ReadinessReport, check_readiness

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/health")


class LivenessResponse(BaseModel):
    status: Literal["ok"]


@router.get("/live")
def check_liveness() -> LivenessResponse:
    logger.info("liveness_checked")
    return LivenessResponse(status="ok")


@router.get("/ready")
async def check_readiness_of_dependencies(request: Request, response: Response) -> ReadinessReport:
    """Answer 200 when every dependency is usable, 503 naming the ones that are not."""
    state = request.app.state
    report = await check_readiness(
        state.readiness_checks, state.health_timeout_seconds, state.tracer
    )
    logger.info(
        "readiness_checked", status=report.status, unavailable=report.unavailable_dependencies
    )
    if not report.is_ready:
        response.status_code = HTTPStatus.SERVICE_UNAVAILABLE
    return report
