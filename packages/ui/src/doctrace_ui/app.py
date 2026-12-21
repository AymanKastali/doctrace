"""Streamlit entry point: a stub page until upload and chat arrive."""

import streamlit as st
import structlog

from doctrace_core.observability import configure_observability
from doctrace_core.settings import CoreSettings

SERVICE_NAME = "doctrace-ui"

logger = structlog.get_logger(__name__)


@st.cache_resource
def _init_observability() -> None:
    """Configure logging and tracing once per process, not on every rerun."""
    configure_observability(SERVICE_NAME, CoreSettings())
    logger.info("ui_started")


_init_observability()
st.title("doctrace")
st.caption("Upload and chat arrive in later tasks.")
