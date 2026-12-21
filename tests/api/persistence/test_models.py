from doctrace.api.persistence.models import Base

CONVENTION_PREFIXES = ("pk_", "fk_", "uq_", "ck_", "ix_")


def test_every_constraint_and_index_is_named() -> None:
    tables = Base.metadata.sorted_tables

    assert {table.name for table in tables} == {
        "documents",
        "document_versions",
        "conversations",
        "turns",
        "citations",
    }
    for table in tables:
        for item in (*table.constraints, *table.indexes):
            assert str(item.name).startswith(CONVENTION_PREFIXES), (table.name, item)
