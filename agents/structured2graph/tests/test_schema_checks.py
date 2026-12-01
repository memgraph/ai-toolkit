"""Unit tests for partitioned tables, empty source columns in validation, and LLM models checked against the schema."""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from structured2graph.core.hygm.models.graph_models import (
    GraphConstraint,
    GraphIndex,
    GraphNode,
    GraphProperty,
    GraphRelationship,
)
from structured2graph.core.hygm.models.sources import PropertySource, RelationshipSource
from structured2graph.core.hygm.strategies.llm import LLMStrategy
from structured2graph.core.hygm.validation.base import ValidationSeverity
from structured2graph.core.hygm.validation.memgraph_data_validator import MemgraphDataValidator
from structured2graph.database.adapters.postgresql import PostgreSQLAnalyzer


class _Cursor:
    def __init__(self, rows):
        self.rows = rows
        self.params: Any = None

    def execute(self, query, params=None):
        self.params = params

    def fetchall(self):
        return self.rows

    def close(self):
        pass


class _Connection:
    def __init__(self, rows):
        self.cursor_ = _Cursor(rows)

    def cursor(self, *args, **kwargs):
        return self.cursor_


def test_partitioned_table_gets_the_foreign_keys_of_its_partitions_once():
    analyzer = PostgreSQLAnalyzer.__new__(PostgreSQLAnalyzer)
    analyzer.connection_config = {}
    analyzer._schema = "public"
    analyzer.connection = _Connection(
        [
            ("customer_id", "customer", "customer_id", "payment_p2022_01_customer_id_fkey"),
            ("rental_id", "rental", "rental_id", "payment_p2022_01_rental_id_fkey"),
            ("customer_id", "customer", "customer_id", "payment_p2022_02_customer_id_fkey"),
            ("rental_id", "rental", "rental_id", "payment_p2022_02_rental_id_fkey"),
        ]
    )
    analyzer._get_partition_names = lambda table_name: ["payment_p2022_01", "payment_p2022_02"]  # ty: ignore[invalid-assignment]

    foreign_keys = analyzer.get_foreign_keys("payment")

    assert [(fk.column_name, fk.referenced_table) for fk in foreign_keys] == [
        ("customer_id", "customer"),
        ("rental_id", "rental"),
    ]
    assert analyzer.connection.cursor_.params[1] == ["payment", "payment_p2022_01", "payment_p2022_02"]


def _validator(counts):
    return MemgraphDataValidator(None, count_source_values=lambda table, column: counts[f"{table}.{column}"])


def _severities(validator):
    return {issue.message: issue.severity for issue in validator.issues}


def test_property_missing_because_the_source_column_is_empty_is_info():
    validator = _validator({"staff.picture": 0, "staff.email": 2})
    expected = {
        "nodes": [
            {
                "labels": ["Staff"],
                "properties": {"picture": "String", "email": "String"},
                "property_sources": {"picture": "staff.picture", "email": "staff.email"},
            }
        ]
    }
    actual = {"nodes": [{"labels": ["Staff"], "properties": {}}]}

    validator._validate_node_properties(expected, actual)

    assert _severities(validator) == {
        "No property 'picture' on node ['Staff']: staff.picture is NULL in every row": ValidationSeverity.INFO,
        "Missing property 'email' on node ['Staff']": ValidationSeverity.CRITICAL,
    }


def test_relationship_missing_because_the_foreign_key_is_empty_is_info():
    validator = _validator({"film.original_language_id": 0, "rental.inventory_id": 16044})
    expected = {
        "relationships": [
            {"type": "FILM_TO_ORIGINAL_LANGUAGE", "properties": {}, "source_column": "film.original_language_id"},
            {"type": "RENTAL_TO_INVENTORY", "properties": {}, "source_column": "rental.inventory_id"},
        ]
    }

    validator._validate_relationships(expected, {"relationships": []})

    assert _severities(validator) == {
        "No FILM_TO_ORIGINAL_LANGUAGE relationships: film.original_language_id is NULL in every row": (
            ValidationSeverity.INFO
        ),
        "Missing relationship type: RENTAL_TO_INVENTORY": ValidationSeverity.CRITICAL,
    }


def test_without_source_counts_a_missing_property_stays_critical():
    validator = MemgraphDataValidator(None)
    expected = {
        "nodes": [
            {"labels": ["Staff"], "properties": {"picture": "String"}, "property_sources": {"picture": "staff.picture"}}
        ]
    }

    validator._validate_node_properties(expected, {"nodes": [{"labels": ["Staff"], "properties": {}}]})

    assert _severities(validator) == {"Missing property 'picture' on node ['Staff']": ValidationSeverity.CRITICAL}


def test_edge_source_column_is_the_foreign_key_or_the_join_table_column():
    one_to_many = GraphRelationship(
        "FILM_TO_LANGUAGE",
        ["Film"],
        ["Language"],
        source=RelationshipSource("table", "film", "", {"start_node": "film.language_id"}),
    )
    many_to_many = GraphRelationship(
        "FILM_ACTOR",
        ["Actor"],
        ["Film"],
        source=RelationshipSource(
            "many_to_many", "film_actor", "", {"join_table": "film_actor", "join_from_column": "actor_id"}
        ),
    )

    assert MemgraphDataValidator._edge_source_column(one_to_many) == "film.language_id"
    assert MemgraphDataValidator._edge_source_column(many_to_many) == "film_actor.actor_id"


def _llm_strategy():
    strategy = LLMStrategy.__new__(LLMStrategy)
    strategy._database_structure = {
        "entity_tables": {
            "payment": {"schema": [{"field": f} for f in ("payment_id", "amount", "customer_id")]},
            "customer": {"schema": [{"field": f} for f in ("customer_id", "email")]},
        }
    }
    return strategy


def _prop(table, key):
    return GraphProperty(key=key, source=PropertySource(field=f"{table}.{key}"))


def _relationship(edge_type, mapping):
    return GraphRelationship(edge_type, ["Payment"], ["Customer"], source=RelationshipSource("table", "", "", mapping))


def test_llm_model_drops_relationships_on_columns_that_dont_exist():
    good = _relationship(
        "MADE_BY", {"start_node": "payment.customer_id", "end_node": "customer.customer_id", "from_pk": "payment_id"}
    )
    made_up = _relationship(
        "PAID_FOR", {"start_node": "payment.id", "end_node": "customer.id", "from_pk": "payment_id"}
    )

    _, relationships, _, _ = _llm_strategy()._drop_unknown_columns([], [good, made_up], [], [])

    assert [rel.edge_type for rel in relationships] == ["MADE_BY"]


def test_llm_model_drops_properties_and_their_indexes_on_columns_that_dont_exist():
    node = GraphNode(labels=["Payment"], properties=[_prop("payment", "amount"), _prop("payment", "id")])
    index = GraphIndex(labels=["Payment"], properties=["id"])
    constraint = GraphConstraint(type="unique", labels=["Payment"], properties=["payment_id"])

    nodes, _, indexes, constraints = _llm_strategy()._drop_unknown_columns([node], [], [index], [constraint])

    assert [prop.key for prop in nodes[0].properties] == ["amount"]
    assert indexes == []
    assert constraints == [constraint]
