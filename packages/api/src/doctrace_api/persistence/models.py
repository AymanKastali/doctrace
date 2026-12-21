"""The app database's tables: documents and their versions, conversations, turns, citations.

The database enforces the integrity rules itself (keys, uniqueness, CHECKs), so every
writer gets them. The naming convention gives every constraint and index a deterministic
name, so later migrations can alter them by name.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.types import TypeEngine

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class VersionStatus(StrEnum):
    """Where a document version is in its ingestion lifecycle; stored as `text` + CHECK."""

    QUEUED = "queued"
    PROCESSING = "processing"
    INDEXED = "indexed"
    SUPERSEDED = "superseded"
    FAILED = "failed"


# A live version holds (or will hold) chunks in Qdrant; its file can't be uploaded again.
LIVE_VERSION_STATUSES = (VersionStatus.QUEUED, VersionStatus.PROCESSING, VersionStatus.INDEXED)

SHA256_HEX_PATTERN = "^[0-9a-f]{64}$"
TRACE_ID_HEX_PATTERN = "^[0-9a-f]{32}$"


def _sql_string_list(values: Iterable[str]) -> str:
    """Render values as a SQL list of string literals, for CHECKs and index predicates."""
    return ", ".join(f"'{value}'" for value in values)


UuidPrimaryKey = Annotated[
    uuid.UUID, mapped_column(primary_key=True, server_default=text("uuidv7()"))
]
CreatedAt = Annotated[datetime, mapped_column(server_default=func.now())]


class Base(DeclarativeBase):
    """Declarative base: shared metadata with the naming convention, `text` and `timestamptz`."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map: ClassVar[dict[type, TypeEngine[Any]]] = {
        str: Text(),
        datetime: DateTime(timezone=True),
    }


class Document(Base):
    """A logical document, identified by its filename; a re-upload becomes a new version."""

    __tablename__ = "documents"

    id: Mapped[UuidPrimaryKey]
    filename: Mapped[str] = mapped_column(unique=True)
    created_at: Mapped[CreatedAt]


class DocumentVersion(Base):
    """One uploaded file and its ingestion run: `queued → processing → indexed | failed`.

    A version replaced by a newer indexed one becomes `superseded`. A document has at most
    one `indexed` version, and a file (by hash) at most one live version.
    """

    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version_number"),
        CheckConstraint("version_number >= 1", name="version_number_positive"),
        CheckConstraint(f"sha256 ~ '{SHA256_HEX_PATTERN}'", name="sha256_hex"),
        CheckConstraint("size_bytes > 0", name="size_bytes_positive"),
        CheckConstraint(f"status IN ({_sql_string_list(VersionStatus)})", name="status_known"),
        CheckConstraint(
            f"(status = '{VersionStatus.FAILED}') = (failure_reason IS NOT NULL)",
            name="failure_reason_iff_failed",
        ),
        CheckConstraint(
            "page_count >= 0 AND chunk_count >= 0 AND chunks_embedded >= 0 AND chunks_deleted >= 0",
            name="counts_non_negative",
        ),
        Index(
            "uq_document_versions_one_indexed_per_document",
            "document_id",
            unique=True,
            postgresql_where=text(f"status = '{VersionStatus.INDEXED}'"),
        ),
        Index(
            "uq_document_versions_live_sha256",
            "sha256",
            unique=True,
            postgresql_where=text(f"status IN ({_sql_string_list(LIVE_VERSION_STATUSES)})"),
        ),
    )

    id: Mapped[UuidPrimaryKey]
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    version_number: Mapped[int]
    sha256: Mapped[str]
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(server_default=VersionStatus.QUEUED)
    failure_reason: Mapped[str | None]
    page_count: Mapped[int | None]
    chunk_count: Mapped[int | None]
    chunks_embedded: Mapped[int | None]
    chunks_deleted: Mapped[int | None]
    # Stage name → milliseconds; stages evolve, so no column per stage.
    stage_durations_ms: Mapped[dict[str, float]] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[CreatedAt]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class Conversation(Base):
    """A chat session: an ordered series of turns."""

    __tablename__ = "conversations"

    id: Mapped[UuidPrimaryKey]
    created_at: Mapped[CreatedAt]


class Turn(Base):
    """One question and its answer, with the documents it searched and its trace."""

    __tablename__ = "turns"
    __table_args__ = (
        UniqueConstraint("conversation_id", "position"),
        CheckConstraint("position >= 1", name="position_positive"),
        CheckConstraint(f"trace_id ~ '{TRACE_ID_HEX_PATTERN}'", name="trace_id_hex"),
        CheckConstraint("cardinality(document_ids) >= 1", name="document_ids_not_empty"),
    )

    id: Mapped[UuidPrimaryKey]
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE")
    )
    position: Mapped[int]
    question: Mapped[str]
    answer: Mapped[str]
    # A snapshot of the ids actually searched ("all" expanded), so no foreign key.
    document_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(Uuid))
    trace_id: Mapped[str]
    created_at: Mapped[CreatedAt]


class Citation(Base):
    """The source behind `[number]` in a turn's answer, kept after re-indexing or deletion."""

    __tablename__ = "citations"
    __table_args__ = (
        CheckConstraint("number >= 1", name="number_positive"),
        CheckConstraint("1 <= page_start AND page_start <= page_end", name="page_range"),
    )

    turn_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("turns.id", ondelete="CASCADE"), primary_key=True
    )
    number: Mapped[int] = mapped_column(primary_key=True)
    # Null once the source document is deleted; the snapshot below still resolves.
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), index=True
    )
    # The Qdrant point id at answer time; Qdrant isn't relational, so no foreign key.
    chunk_id: Mapped[uuid.UUID]
    filename: Mapped[str]
    page_start: Mapped[int]
    page_end: Mapped[int]
    chunk_text: Mapped[str]
