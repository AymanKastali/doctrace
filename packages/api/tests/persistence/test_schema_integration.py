import uuid

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, Connection, create_engine, delete, insert, select, text
from sqlalchemy.exc import IntegrityError

from doctrace_api.persistence.migrate import CONNECTION_ATTRIBUTE, upgrade_to_head
from doctrace_api.persistence.models import Citation, Conversation, Document, DocumentVersion, Turn
from doctrace_api.settings import PostgresSettings

from .conftest import throwaway_database, upgrade

pytestmark = pytest.mark.integration

HASH_X = "a" * 64
HASH_Y = "b" * 64
TRACE_ID = "0" * 32


def _document(connection: Connection, filename: str = "guide.pdf") -> uuid.UUID:
    return connection.execute(
        insert(Document).values(filename=filename).returning(Document.id)
    ).scalar_one()


def _version(connection: Connection, document_id: uuid.UUID, **values: object) -> uuid.UUID:
    row = {"version_number": 1, "sha256": HASH_X, "size_bytes": 10, **values}
    return connection.execute(
        insert(DocumentVersion).values(document_id=document_id, **row).returning(DocumentVersion.id)
    ).scalar_one()


def _conversation(connection: Connection) -> uuid.UUID:
    return connection.execute(insert(Conversation).returning(Conversation.id)).scalar_one()


def _turn(connection: Connection, conversation_id: uuid.UUID, **values: object) -> uuid.UUID:
    row = {
        "position": 1,
        "question": "q",
        "answer": "a [1]",
        "document_ids": [uuid.uuid4()],
        "trace_id": TRACE_ID,
        **values,
    }
    return connection.execute(
        insert(Turn).values(conversation_id=conversation_id, **row).returning(Turn.id)
    ).scalar_one()


def _citation(connection: Connection, turn_id: uuid.UUID, **values: object) -> None:
    row = {
        "number": 1,
        "document_id": None,
        "chunk_id": uuid.uuid4(),
        "filename": "guide.pdf",
        "page_start": 1,
        "page_end": 2,
        "chunk_text": "text",
        **values,
    }
    connection.execute(insert(Citation).values(turn_id=turn_id, **row))


def _assert_rejected_by(error: pytest.ExceptionInfo[IntegrityError], constraint: str) -> None:
    driver_error = error.value.orig
    assert isinstance(driver_error, psycopg.Error)
    assert driver_error.diag.constraint_name == constraint


def test_duplicate_filename_rejected(migrated_connection: Connection) -> None:
    _document(migrated_connection)
    with pytest.raises(IntegrityError) as error:
        _document(migrated_connection)
    _assert_rejected_by(error, "uq_documents_filename")


def test_duplicate_version_number_rejected(migrated_connection: Connection) -> None:
    document_id = _document(migrated_connection)
    _version(migrated_connection, document_id, status="failed", failure_reason="boom")
    with pytest.raises(IntegrityError) as error:
        _version(migrated_connection, document_id, sha256=HASH_Y)
    _assert_rejected_by(error, "uq_document_versions_document_id_version_number")


def test_second_live_version_with_same_hash_rejected(migrated_connection: Connection) -> None:
    first = _document(migrated_connection, "a.pdf")
    second = _document(migrated_connection, "b.pdf")
    _version(migrated_connection, first)
    with pytest.raises(IntegrityError) as error:
        _version(migrated_connection, second)
    _assert_rejected_by(error, "uq_document_versions_live_sha256")


@pytest.mark.parametrize(
    "earlier",
    [{"status": "failed", "failure_reason": "boom"}, {"status": "superseded"}],
)
def test_same_hash_allowed_after_failed_or_superseded(
    migrated_connection: Connection, earlier: dict[str, str]
) -> None:
    document_id = _document(migrated_connection)
    _version(migrated_connection, document_id, **earlier)
    _version(migrated_connection, document_id, version_number=2)


def test_revert_to_earlier_file_creates_new_version(migrated_connection: Connection) -> None:
    document_id = _document(migrated_connection)
    _version(migrated_connection, document_id, status="superseded")
    _version(migrated_connection, document_id, version_number=2, sha256=HASH_Y, status="indexed")
    _version(migrated_connection, document_id, version_number=3)


def test_second_indexed_version_rejected(migrated_connection: Connection) -> None:
    document_id = _document(migrated_connection)
    _version(migrated_connection, document_id, status="indexed")
    with pytest.raises(IntegrityError) as error:
        _version(
            migrated_connection, document_id, version_number=2, sha256=HASH_Y, status="indexed"
        )
    _assert_rejected_by(error, "uq_document_versions_one_indexed_per_document")


def test_unknown_status_rejected(migrated_connection: Connection) -> None:
    document_id = _document(migrated_connection)
    with pytest.raises(IntegrityError) as error:
        _version(migrated_connection, document_id, status="done")
    _assert_rejected_by(error, "ck_document_versions_status_known")


@pytest.mark.parametrize(
    "values",
    [{"status": "failed"}, {"status": "indexed", "failure_reason": "boom"}],
)
def test_failure_reason_iff_failed(migrated_connection: Connection, values: dict[str, str]) -> None:
    document_id = _document(migrated_connection)
    with pytest.raises(IntegrityError) as error:
        _version(migrated_connection, document_id, **values)
    _assert_rejected_by(error, "ck_document_versions_failure_reason_iff_failed")


@pytest.mark.parametrize("sha256", ["A" * 64, "a" * 63])
def test_malformed_sha256_rejected(migrated_connection: Connection, sha256: str) -> None:
    document_id = _document(migrated_connection)
    with pytest.raises(IntegrityError) as error:
        _version(migrated_connection, document_id, sha256=sha256)
    _assert_rejected_by(error, "ck_document_versions_sha256_hex")


def test_malformed_trace_id_rejected(migrated_connection: Connection) -> None:
    conversation_id = _conversation(migrated_connection)
    with pytest.raises(IntegrityError) as error:
        _turn(migrated_connection, conversation_id, trace_id="not-a-trace")
    _assert_rejected_by(error, "ck_turns_trace_id_hex")


def test_empty_document_ids_rejected(migrated_connection: Connection) -> None:
    conversation_id = _conversation(migrated_connection)
    with pytest.raises(IntegrityError) as error:
        _turn(migrated_connection, conversation_id, document_ids=[])
    _assert_rejected_by(error, "ck_turns_document_ids_not_empty")


def test_duplicate_turn_position_rejected(migrated_connection: Connection) -> None:
    conversation_id = _conversation(migrated_connection)
    _turn(migrated_connection, conversation_id)
    with pytest.raises(IntegrityError) as error:
        _turn(migrated_connection, conversation_id)
    _assert_rejected_by(error, "uq_turns_conversation_id_position")


@pytest.mark.parametrize(("page_start", "page_end"), [(0, 1), (3, 2)])
def test_invalid_page_range_rejected(
    migrated_connection: Connection, page_start: int, page_end: int
) -> None:
    turn_id = _turn(migrated_connection, _conversation(migrated_connection))
    with pytest.raises(IntegrityError) as error:
        _citation(migrated_connection, turn_id, page_start=page_start, page_end=page_end)
    _assert_rejected_by(error, "ck_citations_page_range")


def test_deleting_document_deletes_versions_and_keeps_citation_snapshot(
    migrated_connection: Connection,
) -> None:
    document_id = _document(migrated_connection)
    _version(migrated_connection, document_id)
    turn_id = _turn(migrated_connection, _conversation(migrated_connection))
    _citation(migrated_connection, turn_id, document_id=document_id)

    migrated_connection.execute(delete(Document))

    assert migrated_connection.execute(select(DocumentVersion)).all() == []
    citation = migrated_connection.execute(select(Citation)).one()
    assert citation.document_id is None
    assert (citation.filename, citation.page_start, citation.page_end, citation.chunk_text) == (
        "guide.pdf",
        1,
        2,
        "text",
    )


def test_deleting_conversation_deletes_turns_and_citations(
    migrated_connection: Connection,
) -> None:
    turn_id = _turn(migrated_connection, _conversation(migrated_connection))
    _citation(migrated_connection, turn_id)

    migrated_connection.execute(delete(Conversation))

    assert migrated_connection.execute(select(Turn)).all() == []
    assert migrated_connection.execute(select(Citation)).all() == []


def test_server_defaults(migrated_connection: Connection) -> None:
    version_id = _version(migrated_connection, _document(migrated_connection))

    version = migrated_connection.execute(
        select(DocumentVersion).where(DocumentVersion.id == version_id)
    ).one()

    assert uuid.UUID(str(version.id)).version == 7
    assert version.created_at is not None
    assert version.status == "queued"
    assert version.stage_durations_ms == {}


def test_downgrade_to_base_and_back(alembic_config: Config) -> None:
    with throwaway_database() as url:
        engine = create_engine(url)
        try:
            upgrade(alembic_config, engine)
            with engine.begin() as connection:
                alembic_config.attributes[CONNECTION_ATTRIBUTE] = connection
                command.downgrade(alembic_config, "base")
            with engine.connect() as connection:
                remaining_tables = connection.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables"
                        " WHERE table_schema = 'public'"
                    )
                ).scalars()
                assert list(remaining_tables) == ["alembic_version"]
            upgrade(alembic_config, engine)
        finally:
            engine.dispose()


def test_models_match_migrations(alembic_config: Config, migrated_connection: Connection) -> None:
    alembic_config.attributes[CONNECTION_ATTRIBUTE] = migrated_connection
    command.check(alembic_config)


@pytest.mark.anyio
async def test_upgrade_at_head_is_a_no_op() -> None:
    with throwaway_database() as url:
        settings = PostgresSettings().model_copy(update={"postgres_db": url.database})
        await upgrade_to_head(settings)
        revision_after_first_run = _current_revision(url)
        await upgrade_to_head(settings)
        assert _current_revision(url) == revision_after_first_run


def _current_revision(url: URL) -> str:
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            return connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    finally:
        engine.dispose()
