"""Streamlit app: upload a PDF in the sidebar, chat with it, open any answer's pipeline trace."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import streamlit as st
from pydantic_core import to_jsonable_python

from doctrace.pipeline import Answer, RagPipeline
from doctrace.settings import Settings
from doctrace.steps.chunk import ChunkWithoutPageError
from doctrace.steps.parse import NoTextLayerError
from doctrace.steps.rewrite import Turn

if TYPE_CHECKING:
    from doctrace.pipeline_trace import Trace


@dataclass(frozen=True)
class Exchange:
    question: str
    answer: Answer


@st.cache_resource(show_spinner="Loading the local models…")
def load_pipeline() -> RagPipeline:
    return RagPipeline.from_settings(Settings())


def show_trace(trace: Trace) -> None:
    for step in trace.steps:
        with st.expander(f"{step.name} · {step.elapsed_ms:,.0f} ms"):
            st.json(to_jsonable_python(step.output), expanded=2)


def show_answer(answer: Answer) -> None:
    # Images are escaped: a PDF could steer the model into one that calls a remote server.
    text_without_images = answer.text.replace("![", r"!\[")
    st.markdown(text_without_images)
    for number, source in enumerate(answer.sources, start=1):
        with st.expander(f"[{number}] {source.chunk.filename}, page {source.chunk.page}"):
            st.text(source.chunk.text)  # not markdown: a PDF's text could load remote images
    if answer.is_unchecked:
        st.info("The grounding judge's reply was unreadable, so this answer is unchecked.")
    if answer.is_ungrounded:
        st.warning("The grounding judge found claims the sources do not support (see the trace).")
    with st.expander("Pipeline trace"):
        show_trace(answer.trace)


def index_uploaded_pdf(pipeline: RagPipeline) -> None:
    with st.sidebar:
        st.header("Documents")
        pdf = st.file_uploader("Upload a text-based PDF", type="pdf")
        if pdf is None:
            return
        content = pdf.getvalue()
        button_slot = st.empty()
        is_indexed = pipeline.is_indexed(content, pdf.name)
        if not button_slot.button("Index it", disabled=is_indexed):
            return
        with st.status(f"Indexing {pdf.name}…") as status:
            try:
                trace = pipeline.ingest(content, pdf.name)
            except (NoTextLayerError, ChunkWithoutPageError) as error:
                status.update(label=str(error), state="error")
                return
            show_trace(trace)
            status.update(label=f"Indexed {pdf.name}", state="complete")
        # Redrawn, since it was drawn enabled before the file was indexed; a new key is required.
        button_slot.button("Index it", key="already_indexed", disabled=True)


def show_chat(pipeline: RagPipeline) -> None:
    exchanges: list[Exchange] = st.session_state.setdefault("exchanges", [])
    for exchange in exchanges:
        st.chat_message("user").markdown(exchange.question)
        with st.chat_message("assistant"):
            show_answer(exchange.answer)
    has_documents = pipeline.has_documents()
    prompt = "Ask about your documents" if has_documents else "Upload and index a PDF first"
    question = st.chat_input(prompt, disabled=not has_documents)
    if not question:
        return
    st.chat_message("user").markdown(question)
    history = [
        Turn(question=exchange.question, answer=exchange.answer.text) for exchange in exchanges
    ]
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            answer = pipeline.ask(question, history)
        show_answer(answer)
    exchanges.append(Exchange(question, answer))


st.set_page_config(page_title="doctrace", layout="wide")
st.title("doctrace")
st.caption("Chat with a PDF. Every answer cites its pages and shows each RAG step it went through.")
rag_pipeline = load_pipeline()
index_uploaded_pdf(rag_pipeline)
show_chat(rag_pipeline)
