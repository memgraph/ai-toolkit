"""Unit tests for which tables the analyzer treats as join tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from structured2graph.database.models import ColumnInfo, ForeignKeyInfo, TableInfo, TableType

from tests.test_hygm_export import _SakilaAnalyzer

ANALYZER = _SakilaAnalyzer({"database": "sakila"})


def _table(name, columns, fks, pks):
    return TableInfo(
        name=name,
        table_type=TableType.ENTITY,
        columns=[
            ColumnInfo(c, "int", is_nullable=False, is_primary_key=c in pks, is_foreign_key=c in {fk[0] for fk in fks})
            for c in columns
        ],
        foreign_keys=[ForeignKeyInfo(c, t, f"{t}_id") for c, t in fks],
        row_count=0,
        primary_keys=list(pks),
        indexes=[],
    )


FILM_ACTOR = _table(
    "film_actor",
    ["actor_id", "film_id", "last_update"],
    [("actor_id", "actor"), ("film_id", "film")],
    ["actor_id", "film_id"],
)
USER_ROLE = _table("user_role", ["id", "user_id", "role_id"], [("user_id", "user"), ("role_id", "role")], ["id"])
INVENTORY = _table(
    "inventory",
    ["inventory_id", "film_id", "store_id", "last_update"],
    [("film_id", "film"), ("store_id", "store")],
    ["inventory_id"],
)


def test_key_made_of_foreign_keys_is_a_join_table():
    assert ANALYZER.is_join_table(FILM_ACTOR)


def test_bare_id_key_is_still_a_join_table():
    assert ANALYZER.is_join_table(USER_ROLE)


def test_own_key_makes_a_table_an_entity():
    assert not ANALYZER.is_join_table(INVENTORY)


def test_a_referenced_table_is_never_a_join_table():
    assert not ANALYZER.is_join_table(USER_ROLE, referenced_tables={"user_role"})
