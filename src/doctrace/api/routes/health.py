"""Health probes: liveness (the process can do its work) and readiness (its dependencies can)."""

from http import HTTPStatus
from typing import Literal

import structlog
from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from doctrace.api.readiness.probe import ReadinessReport, check_readiness

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/health")


class LivenessResponse(BaseModel):
    status: Literal["ok", "unavailable"]


@router.get("/live")
def check_liveness(request: Request, response: Response) -> LivenessResponse:
    """Answer 200 while the process can do its work, 503 once the ingestion worker has stopped."""
    worker_stopped = request.app.state.ingestion_task.done()
    if worker_stopped:
        logger.error("liveness_failed", reason="ingestion worker stopped")
        response.status_code = HTTPStatus.SERVICE_UNAVAILABLE
        return LivenessResponse(status="unavailable")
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
