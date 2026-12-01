"""Unit tests for what the rules (deterministic) strategy builds from a schema."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from structured2graph.core.hygm.strategies.deterministic import DeterministicStrategy
from structured2graph.core.migration_agent import SQLToMemgraphAgent
from structured2graph.main import migration_failed
from structured2graph.query_generation.cypher_generator import CypherGenerator

from tests.test_hygm_export import _SakilaAnalyzer


def _sakila_model():
    structure = _SakilaAnalyzer({"database": "sakila"}).get_database_structure().to_hygm_format()
    return DeterministicStrategy().create_model(structure)


def _edge(model, edge_type):
    return next(edge for edge in model.edges if edge.edge_type == edge_type)


def test_join_table_becomes_a_many_to_many_relationship():
    edge = _edge(_sakila_model(), "FILM_ACTOR")

    assert edge.source.type == "many_to_many"
    mapping = edge.source.mapping
    assert mapping["join_table"] == "film_actor"
    assert (mapping["join_from_column"], mapping["join_to_column"]) in {
        ("actor_id", "film_id"),
        ("film_id", "actor_id"),
    }
    assert {mapping["from_table"], mapping["to_table"]} == {"actor", "film"}


def test_join_table_query_matches_each_end_by_its_own_column():
    edge = _edge(_sakila_model(), "FILM_ACTOR")
    agent = SQLToMemgraphAgent.__new__(SQLToMemgraphAgent)

    query = agent._generate_hygm_relationship_query(edge, "{}", {"database_type": "mysql"}, "migrate.mysql")

    from_label, to_label = edge.start_node_labels[0], edge.end_node_labels[0]
    from_fk = edge.source.mapping["join_from_column"]
    to_fk = edge.source.mapping["join_to_column"]
    assert f"SELECT {from_fk}, {to_fk} FROM film_actor" in query
    assert f"MATCH (from:{from_label} {{{from_fk}: row.{from_fk}}})" in query
    assert f"MATCH (to:{to_label} {{{to_fk}: row.{to_fk}}})" in query


def test_two_foreign_keys_to_the_same_table_get_different_edge_types():
    model = _sakila_model()
    film_to_language = {
        edge.edge_type
        for edge in model.edges
        if edge.start_node_labels == ["Film"] and edge.end_node_labels == ["Language"]
    }

    assert film_to_language == {"FILM_TO_LANGUAGE", "FILM_TO_ORIGINAL_LANGUAGE"}
    edge_types = [edge.edge_type for edge in model.edges]
    assert len(edge_types) == len(set(edge_types))


def test_a_single_foreign_key_keeps_its_name():
    assert _edge(_sakila_model(), "FILM_ACTOR")
    assert _edge(_sakila_model(), "ADDRESS_TO_CITY")


def _table(primary_keys, unique=()):
    columns = ["payment_id", "payment_date", "amount", *unique]
    return {
        "schema": [
            {"field": name, "key": "PRI" if name in primary_keys else "UNI" if name in unique else ""}
            for name in columns
        ]
    }


def test_composite_primary_key_becomes_one_composite_constraint():
    strategy = DeterministicStrategy()

    assert strategy._extract_constraints_from_table(_table(["payment_id", "payment_date"])) == [
        "UNIQUE(payment_id, payment_date)"
    ]
    assert strategy._extract_constraints_from_table(_table(["payment_id"], unique=["receipt"])) == [
        "UNIQUE(payment_id)",
        "UNIQUE(receipt)",
    ]


def test_composite_constraint_query_names_every_property():
    model = DeterministicStrategy().create_model(
        {
            "entity_tables": {"payment": {**_table(["payment_id", "payment_date"]), "primary_keys": ["payment_id"]}},
            "relationships": [],
        }
    )

    queries = CypherGenerator().generate_constraint_queries_from_hygm(model.node_constraints)

    assert queries == ["CREATE CONSTRAINT ON (n:Payment) ASSERT n.payment_id, n.payment_date IS UNIQUE"]


def test_migration_fails_when_a_step_or_query_failed():
    assert migration_failed({"success": False, "errors": ["Query execution failed: ..."]})
    assert not migration_failed({"success": True, "validation_report": {"issues": [{"severity": "CRITICAL"}]}})


def test_tables_with_their_own_key_stay_nodes():
    labels = {node.primary_label for node in _sakila_model().nodes}

    assert {"Inventory", "Store"} <= labels
    assert _edge(_sakila_model(), "RENTAL_TO_INVENTORY")
