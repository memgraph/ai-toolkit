"""Regression tests for schema validation of LLM-generated graph models."""

import pytest
from structured2graph.core.hygm.models.llm_models import (
    LLMGraphModel,
    LLMGraphNode,
    LLMGraphRelationship,
)
from structured2graph.core.hygm.strategies.llm import LLMStrategy
from structured2graph.core.migration_agent import MigrationState, SQLToMemgraphAgent
from structured2graph.query_generation.cypher_generator import CypherGenerator


def _database_structure():
    return {
        "entity_tables": {
            "actors": {
                "schema": [
                    {"field": "actor_id", "key": "PRI"},
                    {"field": "name", "key": ""},
                ],
                "primary_keys": ["actor_id"],
                "foreign_keys": [],
            },
            "films": {
                "schema": [
                    {"field": "film_id", "key": "PRI"},
                    {"field": "actor_id", "key": "MUL"},
                    {"field": "title", "key": ""},
                ],
                "primary_keys": ["film_id"],
                "foreign_keys": [
                    {
                        "column": "actor_id",
                        "referenced_table": "actors",
                        "referenced_column": "actor_id",
                    }
                ],
            },
        },
        "relationships": [
            {
                "type": "one_to_many",
                "from_table": "films",
                "from_column": "actor_id",
                "to_table": "actors",
                "to_column": "actor_id",
            }
        ],
        "table_counts": {"actors": 1, "films": 1},
    }


def _llm_model_with_hallucinated_columns():
    return LLMGraphModel(
        nodes=[
            LLMGraphNode(
                name="Actor",
                labels=["Actor"],
                properties=["id", "name"],
                primary_key="id",
                indexes=["id", "name", "missing_index"],
                constraints=["id", "name", "missing_constraint"],
                source_table="actors",
            ),
            LLMGraphNode(
                name="Film",
                labels=["Film"],
                properties=["film_id", "title", "id"],
                primary_key="film_id",
                indexes=[],
                constraints=[],
                source_table="films",
            ),
        ],
        relationships=[
            LLMGraphRelationship(
                name="ACTED_IN",
                type="one_to_many",
                from_node="Film",
                to_node="Actor",
                properties=["actor_id", "missing_relationship_property"],
                directionality="directed",
            )
        ],
    )


def test_llm_columns_are_repaired_against_source_schema():
    strategy = LLMStrategy()
    strategy._database_structure = _database_structure()

    graph_model = strategy._convert_llm_to_graph_model(_llm_model_with_hallucinated_columns())

    actor = next(node for node in graph_model.nodes if node.primary_label == "Actor")
    assert [prop.key for prop in actor.properties] == ["actor_id", "name"]
    assert actor.source is not None
    assert actor.source.mapping["id_field"] == "actor_id"
    assert graph_model.node_indexes[0].properties == ["name"]
    assert graph_model.node_constraints[0].properties == ["name"]

    relationship = graph_model.edges[0]
    assert relationship.source is not None
    assert relationship.source.mapping == {
        "start_node": "films.actor_id",
        "end_node": "actors.actor_id",
        "edge_type": "ACTED_IN",
        "from_pk": "film_id",
    }
    assert [prop.key for prop in relationship.properties] == ["actor_id"]
    relationship_property = relationship.properties[0]
    assert relationship_property.source is not None
    assert relationship_property.source.field == "films.actor_id"


def test_schema_foreign_key_fallback_uses_referenced_column():
    database_structure = _database_structure()
    database_structure["relationships"] = []

    strategy = LLMStrategy()
    strategy._database_structure = database_structure

    graph_model = strategy._convert_llm_to_graph_model(_llm_model_with_hallucinated_columns())

    relationship_source = graph_model.edges[0].source
    assert relationship_source is not None
    assert relationship_source.mapping == {
        "start_node": "films.actor_id",
        "end_node": "actors.actor_id",
        "edge_type": "ACTED_IN",
        "from_pk": "film_id",
    }


def test_many_to_many_mapping_uses_schema_backed_join_table_columns():
    database_structure = _database_structure()
    database_structure["entity_tables"]["actor_films"] = {
        "schema": [
            {"field": "actor_id", "key": "MUL"},
            {"field": "film_id", "key": "MUL"},
            {"field": "position", "key": ""},
        ],
        "foreign_keys": [],
    }
    database_structure["relationships"] = [
        {
            "type": "many_to_many",
            "from_table": "actors",
            "from_column": "actor_id",
            "to_table": "films",
            "to_column": "film_id",
            "join_table": "actor_films",
            "join_from_column": "actor_id",
            "join_to_column": "film_id",
        }
    ]

    llm_model = _llm_model_with_hallucinated_columns()
    llm_model.relationships[0] = llm_model.relationships[0].model_copy(
        update={
            "type": "many_to_many",
            "from_node": "Actor",
            "to_node": "Film",
            "properties": ["position", "missing_relationship_property"],
        }
    )

    strategy = LLMStrategy()
    strategy._database_structure = database_structure

    graph_model = strategy._convert_llm_to_graph_model(llm_model)

    relationship = graph_model.edges[0]
    assert relationship.source is not None
    assert relationship.source.type == "many_to_many"
    assert relationship.source.mapping["start_node"] == "actor_films.actor_id"
    assert relationship.source.mapping["end_node"] == "actor_films.film_id"
    assert [prop.key for prop in relationship.properties] == ["position"]
    relationship_property = relationship.properties[0]
    assert relationship_property.source is not None
    assert relationship_property.source.field == "actor_films.position"


def test_shared_columns_without_foreign_key_do_not_create_relationship_mapping():
    database_structure = _database_structure()
    database_structure["relationships"] = []
    database_structure["entity_tables"]["actors"]["schema"].append({"field": "id", "key": ""})
    database_structure["entity_tables"]["films"]["schema"].append({"field": "id", "key": ""})
    database_structure["entity_tables"]["films"]["foreign_keys"] = []

    llm_model = _llm_model_with_hallucinated_columns()

    strategy = LLMStrategy()
    strategy._database_structure = database_structure

    graph_model = strategy._convert_llm_to_graph_model(llm_model)

    assert graph_model.edges == []
    actor = next(node for node in graph_model.nodes if node.primary_label == "Actor")
    assert actor.source is not None
    assert actor.source.mapping["id_field"] == "actor_id"


@pytest.mark.parametrize(
    ("source_table", "schema", "message"),
    [
        ("missing_table", [], "unknown source table"),
        ("actors", [{"field": "name", "key": ""}], "No primary key found"),
    ],
)
def test_nodes_without_a_schema_backed_table_and_key_are_rejected(
    source_table: str,
    schema: list[dict[str, str]],
    message: str,
) -> None:
    database_structure = _database_structure()
    if source_table == "missing_table":
        node = _llm_model_with_hallucinated_columns().nodes[0].model_copy(update={"source_table": source_table})
    else:
        database_structure["entity_tables"]["actors"] = {"schema": schema, "primary_keys": []}
        node = _llm_model_with_hallucinated_columns().nodes[0]

    llm_model = LLMGraphModel(nodes=[node], relationships=[])
    strategy = LLMStrategy()
    strategy._database_structure = database_structure

    with pytest.raises(ValueError, match=message):
        strategy._convert_llm_to_graph_model(llm_model)


def test_real_llm_key_is_used_when_source_table_has_no_declared_primary_key():
    database_structure = _database_structure()
    database_structure["entity_tables"]["actors"] = {
        "schema": [{"field": "name", "key": ""}],
        "primary_keys": [],
        "foreign_keys": [],
    }
    actor = (
        _llm_model_with_hallucinated_columns()
        .nodes[0]
        .model_copy(update={"properties": ["name"], "primary_key": "name"})
    )

    strategy = LLMStrategy()
    strategy._database_structure = database_structure
    graph_model = strategy._convert_llm_to_graph_model(LLMGraphModel(nodes=[actor], relationships=[]))

    assert graph_model.nodes[0].source is not None
    assert graph_model.nodes[0].source.mapping["id_field"] == "name"


def test_repaired_model_generates_queries_without_hallucinated_id_column():
    strategy = LLMStrategy()
    strategy._database_structure = _database_structure()
    graph_model = strategy._convert_llm_to_graph_model(_llm_model_with_hallucinated_columns())

    agent = object.__new__(SQLToMemgraphAgent)
    agent.cypher_generator = CypherGenerator()
    agent._existing_meta_graph = None
    state: MigrationState = {
        "source_db_config": {
            "host": "localhost",
            "port": 5432,
            "database": "pagila",
            "user": "user",
            "password": "password",
            "database_type": "postgresql",
            "schema": "public",
        },
        "database_structure": _database_structure(),
        "graph_model": graph_model,
        "memgraph_config": None,
        "migration_queries": [],
        "current_step": "",
        "errors": [],
        "completed_tables": [],
        "total_tables": 0,
        "created_indexes": [],
        "created_constraints": [],
        "validation_report": {},
        "existing_meta_graph": None,
    }

    result = agent._generate_cypher_queries(state)
    node_queries = [query for query in result["migration_queries"] if "SELECT" in query]

    assert any("SELECT actor_id, name FROM public.actors" in query for query in node_queries)
    assert all("SELECT actor_id, id, name" not in query for query in node_queries)
    assert any("SELECT film_id, title FROM public.films" in query for query in node_queries)
