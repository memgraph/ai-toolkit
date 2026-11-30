"""
Deterministic modeling strategy for Hypothetical Graph Modeling (HyGM).

This strategy creates graph models using rule-based approaches without AI.
"""

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from structured2graph.core.hygm.models.graph_models import GraphModel

try:
    from .base import BaseModelingStrategy
except ImportError:
    from structured2graph.core.hygm.strategies.base import BaseModelingStrategy

logger = logging.getLogger(__name__)


class DeterministicStrategy(BaseModelingStrategy):
    """Deterministic graph modeling strategy using rule-based approaches."""

    def get_strategy_name(self) -> str:
        """Return the name of this strategy."""
        return "deterministic"

    def create_model(
        self,
        database_structure: dict[str, Any],
        domain_context: str | None = None,
    ) -> "GraphModel":
        """
        Create a basic graph model deterministically from database structure.
        This method creates a straightforward mapping without AI assistance.
        """
        logger.info("Creating deterministic graph model...")

        # Import here to avoid circular imports
        from structured2graph.core.hygm.models.graph_models import (
            GraphConstraint,
            GraphIndex,
            GraphModel,
            GraphNode,
            GraphProperty,
            GraphRelationship,
        )
        from structured2graph.core.hygm.models.sources import (
            ConstraintSource,
            IndexSource,
            NodeSource,
            PropertySource,
            RelationshipSource,
        )

        nodes = []
        relationships = []
        node_indexes = []
        node_constraints = []

        # Convert entity tables to nodes
        entity_tables = database_structure.get("entity_tables", {})
        for table_name, table_info in entity_tables.items():
            # Get primary key from explicit field
            primary_keys = table_info.get("primary_keys", [])
            id_field = primary_keys[0] if primary_keys else "id"

            # Create source information
            source = NodeSource(
                type="table",
                name=table_name,
                location=f"database.schema.{table_name}",
                mapping={
                    "labels": [table_name.title()],
                    "id_field": id_field,
                },
            )

            # Extract properties
            properties = []
            node_props = self._extract_node_properties_from_table(table_info)
            for prop_name in node_props:
                prop_source = PropertySource(field=f"{table_name}.{prop_name}")
                graph_prop = GraphProperty(key=prop_name, source=prop_source)
                properties.append(graph_prop)

            # Create node
            node = GraphNode(
                labels=[table_name.title()],
                properties=properties,
                source=source,
            )
            nodes.append(node)

            # Create indexes for this node
            for index_prop in self._extract_indexes_from_table(table_info):
                index_source = IndexSource(
                    origin="migration_requirement",
                    reason="performance_optimization",
                    created_by="migration_agent",
                    index_name=None,
                    migrated_from=None,
                )
                graph_index = GraphIndex(
                    labels=[table_name.title()],
                    properties=[index_prop],
                    type="label+property",
                    source=index_source,
                )
                node_indexes.append(graph_index)

            # Create constraints for this node
            constraints = self._extract_constraints_from_table(table_info)
            for constraint_str in constraints:
                if "UNIQUE" in constraint_str.upper():
                    prop_list = constraint_str.replace("UNIQUE(", "").replace(")", "")
                    prop_names = [name.strip() for name in prop_list.split(",")]
                    constraint_source = ConstraintSource(
                        origin="source_database_constraint",
                        constraint_name=f"{table_name}_{'_'.join(prop_names)}_unique",
                        migrated_from=f"database.schema.{table_name}",
                    )
                    graph_constraint = GraphConstraint(
                        type="unique",
                        labels=[table_name.title()],
                        properties=prop_names,
                        source=constraint_source,
                    )
                    node_constraints.append(graph_constraint)

        # Convert relationships
        relationships_data = database_structure.get("relationships", [])
        rel_names = self._generate_relationship_names(relationships_data)
        for rel_data, rel_name in zip(relationships_data, rel_names, strict=True):
            # Find source and target node labels
            from_table = rel_data.get("from_table", "")
            to_table = rel_data.get("to_table", "")

            start_labels = [from_table.title()]
            end_labels = [to_table.title()]

            # Get primary key for the from_table
            from_table_info = database_structure.get("entity_tables", {}).get(from_table, {})
            primary_keys = from_table_info.get("primary_keys", [])
            from_pk = primary_keys[0] if primary_keys else f"{from_table}_id"

            # Use the join table name for many-to-many, otherwise the from_table
            join_table = rel_data.get("join_table", "")
            source_table = join_table or from_table

            # Build column references
            if join_table:
                # Many-to-many: both FK columns live in the join table
                from_col = rel_data.get("join_from_column", "id")
                to_col = rel_data.get("join_to_column", "id")
                start_ref = f"{join_table}.{from_col}"
                end_ref = f"{join_table}.{to_col}"
            else:
                # One-to-many: from_col is in from_table, to_col is in to_table
                from_col = rel_data.get("from_column", "id")
                to_col = rel_data.get("to_column", "id")
                start_ref = f"{from_table}.{from_col}"
                end_ref = f"{to_table}.{to_col}"

            # Create relationship source
            mapping = {
                "start_node": start_ref,
                "end_node": end_ref,
                "edge_type": rel_name,
                "from_pk": from_pk,
            }
            if join_table:
                # The migration agent builds many-to-many queries from these
                # fields, the same ones the LLM strategy provides.
                mapping.update(
                    {
                        "join_table": join_table,
                        "join_from_column": from_col,
                        "join_to_column": to_col,
                        "from_table": from_table,
                        "to_table": to_table,
                        "from_column": rel_data.get("from_column", from_pk),
                        "to_column": rel_data.get("to_column", "id"),
                    }
                )

            rel_source = RelationshipSource(
                type="many_to_many" if join_table else "table",
                name=source_table,
                location=f"database.schema.{source_table}",
                mapping=mapping,
            )

            # Create relationship
            relationship = GraphRelationship(
                edge_type=rel_name,
                start_node_labels=start_labels,
                end_node_labels=end_labels,
                properties=[],
                source=rel_source,
                directionality="directed",
            )
            relationships.append(relationship)

        return GraphModel(
            nodes=nodes,
            edges=relationships,
            node_indexes=node_indexes,
            node_constraints=node_constraints,
        )

    def _extract_node_properties_from_table(self, table_info: dict[str, Any]) -> list[str]:
        """Extract properties that should be included in the node."""
        properties = []

        # Use standardized schema format (always available from models.py)
        schema_list = table_info.get("schema", [])
        for col_info in schema_list:
            col_name = col_info.get("field")
            if not col_name:
                continue

            # Include all columns except foreign key columns that aren't PKs
            # Primary keys (PRI) included, foreign keys (MUL) excluded
            if col_info.get("key") != "MUL":
                properties.append(col_name)
        return properties

    def _extract_indexes_from_table(self, table_info: dict[str, Any]) -> list[str]:
        """Extract properties that should have indexes."""
        indexes = set()  # Use set to avoid duplicates

        # First, preserve indexes from the source database
        source_indexes = table_info.get("indexes", [])
        for index_info in source_indexes:
            # Each index_info is a dict with 'columns' list
            if isinstance(index_info, dict) and "columns" in index_info:
                for column in index_info["columns"]:
                    indexes.add(column)

        # Then add essential indexes for PKs, unique columns, and foreign keys
        # This ensures we have indexes even if source DB doesn't have them
        schema_list = table_info.get("schema", [])
        for col_info in schema_list:
            col_name = col_info.get("field")
            if not col_name:
                continue

            # Add indexes for PKs, unique columns, and foreign keys
            # Foreign keys need indexes for efficient relationship lookups
            if col_info.get("key") in ["PRI", "UNI", "MUL"]:
                indexes.add(col_name)

        return list(indexes)

    def _extract_constraints_from_table(self, table_info: dict[str, Any]) -> list[str]:
        """Extract constraint definitions from table info."""
        constraints = []

        # Use standardized schema format (always available from models.py)
        schema_list = table_info.get("schema", [])
        primary_keys = [col.get("field") for col in schema_list if col.get("field") and col.get("key") == "PRI"]

        # A composite primary key is unique only as a whole, so it becomes one
        # composite constraint, never one constraint per column.
        if primary_keys:
            constraints.append(f"UNIQUE({', '.join(primary_keys)})")

        for col_info in schema_list:
            col_name = col_info.get("field")
            if col_name and col_info.get("key") == "UNI":
                constraints.append(f"UNIQUE({col_name})")

        return constraints

    def _generate_relationship_names(self, relationships_data: list[dict[str, Any]]) -> list[str]:
        """Name every relationship, keeping the names unique.

        When a table has more than one foreign key to the same table (film has
        language_id and original_language_id), the table names alone give both
        the same edge type. Those get a name from their foreign key column
        instead, for example FILM_TO_LANGUAGE and FILM_TO_ORIGINAL_LANGUAGE.
        """
        pair_counts: dict[tuple[str, str], int] = {}
        for rel_data in relationships_data:
            if not rel_data.get("join_table"):
                pair = (rel_data.get("from_table", ""), rel_data.get("to_table", ""))
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        names: list[str] = []
        used: set[str] = set()
        for rel_data in relationships_data:
            name = self._generate_relationship_name(rel_data)
            pair = (rel_data.get("from_table", ""), rel_data.get("to_table", ""))
            column = rel_data.get("from_column", "")
            if not rel_data.get("join_table") and pair_counts.get(pair, 0) > 1 and column:
                stem = column[:-3] if column.lower().endswith("_id") else column
                name = f"{pair[0].upper()}_TO_{stem.upper()}"
            if name in used and column:
                name = f"{name}_{column.upper()}"
            used.add(name)
            names.append(name)
        return names

    def _generate_relationship_name(self, rel_data: dict[str, Any]) -> str:
        """Generate a semantic relationship name from relationship data."""
        # For many-to-many, use the join table name directly
        join_table = rel_data.get("join_table", "")
        if join_table:
            return join_table.upper()

        constraint_name = rel_data.get("constraint_name", "")
        if constraint_name:
            # Extract meaningful name from constraint
            name = constraint_name.split("_fk")[0] if "_fk" in constraint_name else constraint_name
            return name.upper() if name else "CONNECTS"

        from_table = rel_data.get("from_table", "")
        to_table = rel_data.get("to_table", "")
        return f"{from_table.upper()}_TO_{to_table.upper()}"
