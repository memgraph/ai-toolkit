"""
LLM-powered modeling strategy for Hypothetical Graph Modeling (HyGM).

This strategy uses AI/LLM models to create sophisticated graph models.
Supports multiple providers: OpenAI, Anthropic, Gemini via LangChain.
"""

import logging
from typing import TYPE_CHECKING, Any, cast

from langchain_core.language_models import BaseChatModel

if TYPE_CHECKING:
    from structured2graph.core.hygm.models.graph_models import GraphModel
    from structured2graph.core.hygm.models.llm_models import LLMGraphModel, LLMGraphNode, LLMGraphRelationship
    from structured2graph.database.models import RelationshipInfo

try:
    from .base import BaseModelingStrategy
except ImportError:
    from structured2graph.core.hygm.strategies.base import BaseModelingStrategy

logger = logging.getLogger(__name__)


class LLMStrategy(BaseModelingStrategy):
    """
    LLM-powered graph modeling strategy using AI for intelligent mapping.

    Uses LangChain's BaseChatModel interface to support multiple providers.
    """

    def __init__(
        self,
        llm_client: BaseChatModel | None = None,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.1,
    ):
        """
        Initialize LLM strategy.

        Args:
            llm_client: LangChain chat model (ChatOpenAI/ChatAnthropic/ChatGoogleGenerativeAI)
            model_name: Model to use for graph generation
            temperature: Temperature for generation (lower=more deterministic)
        """
        self.llm_client = llm_client
        self.model_name = model_name
        self.temperature = temperature
        self._database_structure = {}
        self._current_llm_model = None

    def get_strategy_name(self) -> str:
        """Return the name of this strategy."""
        return "llm"

    def create_model(
        self,
        database_structure: dict[str, Any],
        domain_context: str | None = None,
        user_operation_context: str | None = None,
    ) -> "GraphModel":
        """
        Create a sophisticated graph model using LLM analysis.

        Args:
            database_structure: Database schema and structure
            domain_context: Optional domain context for better modeling
            user_operation_context: Context about user operations to preserve

        Returns:
            GraphModel: AI-generated graph model

        Raises:
            ValueError: If no LLM client is provided
            Exception: If LLM model creation fails
        """
        logger.info("Creating LLM-powered graph model...")

        # Store database structure for relationship mapping
        self._database_structure = database_structure

        if not self.llm_client:
            raise ValueError(
                "No LLM client provided for LLM-powered modeling. "
                "Please configure OpenAI API key or use deterministic strategy."
            )

        return self._create_llm_model(database_structure, domain_context, user_operation_context)

    def _create_llm_model(
        self,
        database_structure: dict[str, Any],
        domain_context: str | None = None,
        user_operation_context: str | None = None,
    ) -> "GraphModel":
        """Create model using LLM structured output."""
        logger.info("Using LLM to generate graph model...")

        try:
            # Import the structured output model
            from structured2graph.core.hygm.models.llm_models import LLMGraphModel

            # Prepare the prompt
            prompt = self._build_modeling_prompt(database_structure, domain_context, user_operation_context)

            # Call LLM with unified client interface
            if not self.llm_client:
                raise ValueError("No LLM client available")

            # Create system message for graph modeling
            system_message = (
                "You are an expert database architect specializing "
                "in converting relational schemas to graph models. "
                "Analyze the provided database structure and create "
                "an optimal graph model that preserves relationships "
                "and enables efficient querying."
            )

            # Generate the structured output using LangChain's with_structured_output
            structured_llm = self.llm_client.with_structured_output(LLMGraphModel)
            raw_llm_model = structured_llm.invoke(
                [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": prompt},
                ]
            )
            # with_structured_output()'s return type is dict[str, Any] | BaseModel
            # to cover both the dict-schema and pydantic-schema call shapes; we
            # always pass a pydantic BaseModel class (LLMGraphModel) above, so at
            # runtime this is always an LLMGraphModel instance.
            llm_model = cast("LLMGraphModel", raw_llm_model)

            logger.info(
                "LLM generated %d nodes and %d relationships",
                len(llm_model.nodes),
                len(llm_model.relationships),
            )

            # Extract and convert LLM response to internal graph model
            return self._convert_llm_to_graph_model(llm_model)

        except ImportError as e:
            error_msg = f"Missing LLM models module: {e}"
            logger.error(error_msg)
            raise ImportError(error_msg) from e
        except Exception as e:
            error_msg = f"LLM model creation failed: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

    def _build_modeling_prompt(
        self,
        database_structure: dict[str, Any],
        domain_context: str | None = None,
        user_operation_context: str | None = None,
    ) -> str:
        """Build the prompt for LLM graph modeling."""

        prompt_parts = [
            "Convert this relational database schema to an optimal graph model.",
            "Analyze the database structure and create nodes and relationships that:",
            "",
            "Database Structure:",
            str(database_structure),
            "",
            "Requirements:",
            "- Create semantic node labels (not just table names)",
            "- Identify meaningful relationships based on foreign keys",
            "- Include relevant properties from source tables on nodes",
            "- Set appropriate primary keys for each node",
            "- **CRITICAL: Recommend indexes for ALL relation properties**",
            "- **CRITICAL: Both relationship ends MUST have indexes**",
            "- Include unique constraints for primary keys and unique fields",
            "- Use descriptive relationship names (e.g., 'OWNS', 'BELONGS_TO')",
            "- Consider one-to-many, many-to-many, and one-to-one types",
            "- Optimize for both data integrity and query performance",
            "",
            "Index Guidelines:",
            "- Primary keys should always have indexes",
            "- Foreign key properties should always have indexes",
            "- Unique fields should have indexes",
            "- Properties in WHERE clauses should have indexes",
            "",
            "Constraint Guidelines:",
            "- Primary key properties should have unique constraints",
            "- Unique business fields should have unique constraints",
            "- Consider data integrity requirements from source database",
        ]

        # Add user operation context if provided (critical for preserving user changes)
        if user_operation_context:
            prompt_parts.extend(
                [
                    "",
                    "⚠️ CRITICAL REQUIREMENT:",
                    user_operation_context,
                    "⚠️ YOU MUST PRESERVE ALL USER CHANGES LISTED ABOVE.",
                    "DO NOT REVERT ANY USER OPERATIONS WHEN CREATING THE MODEL.",
                    "",
                ]
            )

        if domain_context:
            prompt_parts.extend(
                [
                    "",
                    f"Domain Context: {domain_context}",
                    "Use this context to create more semantically meaningful models.",
                ]
            )

        return "\n".join(prompt_parts)

    def _normalize_llm_model(self, llm_model: "LLMGraphModel") -> "LLMGraphModel":
        """Keep LLM-generated fields that exist in the analyzed schema."""
        normalized_nodes: list[LLMGraphNode] = []

        for node in llm_model.nodes:
            columns = self._get_table_columns(node.source_table)
            if not columns:
                raise ValueError(f"LLM node '{node.name}' references unknown source table '{node.source_table}'")

            primary_key = self._get_declared_primary_key(node.source_table)
            if primary_key is None:
                primary_key = self._resolve_table_column(node.source_table, node.primary_key)
            if primary_key is None:
                raise ValueError(f"No primary key found for source table '{node.source_table}'")

            properties = self._normalize_llm_columns(
                node.source_table,
                node.properties,
                "property",
            )
            if primary_key not in properties:
                properties.insert(0, primary_key)

            indexes = self._normalize_llm_columns(node.source_table, node.indexes, "index")
            constraints = self._normalize_llm_columns(
                node.source_table,
                node.constraints,
                "constraint",
            )

            normalized_nodes.append(
                node.model_copy(
                    update={
                        "primary_key": primary_key,
                        "properties": properties,
                        "indexes": indexes,
                        "constraints": constraints,
                    }
                )
            )

        return llm_model.model_copy(update={"nodes": normalized_nodes})

    def _normalize_llm_columns(
        self,
        table_name: str,
        requested_columns: list[str],
        field_name: str,
    ) -> list[str]:
        """Resolve LLM column names to schema names and drop hallucinations."""
        columns = self._get_table_columns(table_name)
        normalized: list[str] = []
        for requested in requested_columns:
            actual = columns.get(requested.casefold())
            if actual is None:
                logger.warning(
                    "Ignoring LLM %s '%s' for table '%s': column is not in the schema",
                    field_name,
                    requested,
                    table_name,
                )
                continue
            if actual not in normalized:
                normalized.append(actual)
        return normalized

    def _get_table_info(self, table_name: str) -> Any | None:
        """Return analyzed metadata for a table, matching names case-insensitively."""
        database_structure = self._database_structure or {}
        sections = ("entity_tables", "join_tables", "view_tables", "tables")

        for section in sections:
            if isinstance(database_structure, dict):
                tables = database_structure.get(section, {})
            else:
                tables = getattr(database_structure, section, {})
            if not isinstance(tables, dict):
                continue
            for candidate, table_info in tables.items():
                if str(candidate).casefold() == table_name.casefold():
                    return table_info
        return None

    def _get_table_columns(self, table_name: str) -> dict[str, str]:
        """Return a case-insensitive lookup of analyzed columns for a table."""
        table_info = self._get_table_info(table_name)
        if table_info is None:
            return {}

        if isinstance(table_info, dict):
            raw_columns = table_info.get("schema") or table_info.get("columns") or []
        else:
            raw_columns = getattr(table_info, "columns", [])

        columns: dict[str, str] = {}
        for column in raw_columns:
            if isinstance(column, dict):
                name = column.get("field") or column.get("name")
            else:
                name = getattr(column, "name", None)
            if name:
                columns[str(name).casefold()] = str(name)
        return columns

    def _resolve_table_column(self, table_name: str, column_name: str | None) -> str | None:
        """Resolve a requested column to the exact analyzed spelling."""
        if not column_name:
            return None
        return self._get_table_columns(table_name).get(column_name.casefold())

    def _get_declared_primary_key(self, table_name: str) -> str | None:
        """Return a real primary-key column from analyzed table metadata."""
        table_info = self._get_table_info(table_name)
        if table_info is None:
            return None

        columns = self._get_table_columns(table_name)
        if isinstance(table_info, dict):
            primary_keys = table_info.get("primary_keys", [])
            raw_columns = table_info.get("schema") or table_info.get("columns") or []
        else:
            primary_keys = getattr(table_info, "primary_keys", [])
            raw_columns = getattr(table_info, "columns", [])

        for primary_key in primary_keys:
            resolved = columns.get(str(primary_key).casefold())
            if resolved:
                return resolved

        for column in raw_columns:
            if isinstance(column, dict):
                is_primary_key = str(column.get("key", "")).upper() == "PRI"
                name = column.get("field") or column.get("name")
            else:
                is_primary_key = bool(getattr(column, "is_primary_key", False))
                name = getattr(column, "name", None)
            if is_primary_key and name:
                return columns.get(str(name).casefold(), str(name))
        return None

    def _column_is_known(self, table_name: str, column_name: str) -> bool:
        """Check that a relationship column exists in analyzed metadata."""
        return self._resolve_table_column(table_name, column_name) is not None

    def _convert_llm_to_graph_model(self, llm_model: "LLMGraphModel") -> "GraphModel":
        """Convert LLM response to internal GraphModel format."""
        llm_model = self._normalize_llm_model(llm_model)

        # Store the LLM model for use in relationship mapping
        self._current_llm_model = llm_model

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

        # Convert nodes - preserve original table mapping
        nodes = []
        for llm_node in llm_model.nodes:
            id_field = self._resolve_table_column(llm_node.source_table, llm_node.primary_key)
            if id_field is None:
                raise ValueError(f"No primary key found for source table '{llm_node.source_table}'")
            source = NodeSource(
                type="table",  # Keep as table source for migration
                name=llm_node.source_table,  # Use actual source table name
                location=f"database.schema.{llm_node.source_table}",
                mapping={"labels": llm_node.labels, "id_field": id_field},
            )

            properties = []
            for prop_name in llm_node.properties:
                field_path = f"{llm_node.source_table}.{prop_name}"
                prop_source = PropertySource(field=field_path)
                graph_prop = GraphProperty(key=prop_name, source=prop_source)
                properties.append(graph_prop)

            node = GraphNode(labels=llm_node.labels, properties=properties, source=source)
            nodes.append(node)

        # Convert relationships - preserve database structure mapping
        relationships = []
        for llm_rel in llm_model.relationships:
            db_rel_info = self._find_database_relationship(llm_rel)

            mapping = db_rel_info.get("mapping")
            from_table = db_rel_info.get("from_table", "")
            if not isinstance(mapping, dict) or not mapping.get("start_node") or not mapping.get("end_node"):
                logger.warning(
                    "Skipping relationship %s: no schema-backed foreign-key mapping was found",
                    llm_rel.name,
                )
                continue

            rel_source = RelationshipSource(
                type=db_rel_info.get("source_type", "table"),
                name=db_rel_info.get("constraint_name", llm_rel.name),
                location=f"database.schema.{from_table}",
                mapping=mapping,
            )

            properties = []
            property_table = mapping.get("join_table") or from_table
            for prop_name in self._normalize_llm_columns(
                property_table,
                llm_rel.properties,
                "relationship property",
            ):
                prop_source = PropertySource(field=f"{property_table}.{prop_name}")
                graph_prop = GraphProperty(key=prop_name, source=prop_source)
                properties.append(graph_prop)

            # Map LLM node names to actual node labels
            start_labels = self._map_node_name_to_labels(llm_rel.from_node, llm_model)
            end_labels = self._map_node_name_to_labels(llm_rel.to_node, llm_model)

            relationship = GraphRelationship(
                edge_type=llm_rel.name,
                start_node_labels=start_labels,
                end_node_labels=end_labels,
                properties=properties,
                source=rel_source,
                directionality=llm_rel.directionality,
            )
            relationships.append(relationship)

        # Convert indexes from node-level index specifications
        indexes = []
        for llm_node in llm_model.nodes:
            for index_prop in llm_node.indexes:
                index_source = IndexSource(
                    origin="llm_recommendation",
                    reason=f"Index recommended by LLM for {llm_node.name}.{index_prop}",
                    created_by="ai_analysis",
                    index_name=None,
                    migrated_from=None,
                )

                graph_index = GraphIndex(
                    labels=llm_node.labels,
                    properties=[index_prop],
                    type="btree",  # Default index type
                    source=index_source,
                )
                indexes.append(graph_index)

        # Convert constraints from node-level constraint specifications
        constraints = []
        for llm_node in llm_model.nodes:
            for constraint_prop in llm_node.constraints:
                constraint_source = ConstraintSource(
                    origin="llm_recommendation",
                    constraint_name=f"ai_unique_constraint_{llm_node.name}_{constraint_prop}",
                    migrated_from="ai_analysis",
                )

                graph_constraint = GraphConstraint(
                    type="unique",  # Assume unique constraints
                    labels=llm_node.labels,
                    properties=[constraint_prop],
                    source=constraint_source,
                )
                constraints.append(graph_constraint)

        return GraphModel(
            nodes=nodes,
            edges=relationships,
            node_indexes=indexes,
            node_constraints=constraints,
        )

    def _find_database_relationship(self, llm_rel: "LLMGraphRelationship") -> dict[str, Any]:
        """
        Find the original database relationship information for an LLM
        relationship.

        This method matches LLM-generated relationships back to the original
        database structure to preserve technical migration details.
        """
        if not hasattr(self, "_database_structure"):
            return {}

        relationships = self._database_structure.get("relationships", [])
        entity_tables = self._database_structure.get("entity_tables", {})

        # First, try to get source table names from LLM model context
        from_table_name = self._get_source_table_for_node(llm_rel.from_node)
        to_table_name = self._get_source_table_for_node(llm_rel.to_node)

        # Try to match by source table names if available
        if from_table_name and to_table_name:
            for db_rel in relationships:
                if isinstance(db_rel, dict):
                    from_table = db_rel.get("from_table", "").lower()
                    to_table = db_rel.get("to_table", "").lower()
                    rel_type = db_rel.get("type", db_rel.get("relationship_type", "one_to_many"))
                else:
                    # Handle object format
                    from_table = db_rel.from_table.lower()
                    to_table = db_rel.to_table.lower()
                    rel_type = getattr(db_rel, "relationship_type", getattr(db_rel, "type", "one_to_many"))

                # Check if this database relationship matches the source tables
                if from_table == from_table_name.lower() and to_table == to_table_name.lower():
                    return self._build_relationship_mapping(db_rel, llm_rel, rel_type)

                # Also try reverse direction
                if to_table == from_table_name.lower() and from_table == to_table_name.lower():
                    return self._build_relationship_mapping(db_rel, llm_rel, rel_type, reverse=True)

        # Fallback: Try to match by node names and relationship semantics
        for db_rel in relationships:
            if isinstance(db_rel, dict):
                from_table = db_rel.get("from_table", "").lower()
                to_table = db_rel.get("to_table", "").lower()
                rel_type = db_rel.get("type", db_rel.get("relationship_type", "one_to_many"))
            else:
                # Handle object format
                from_table = db_rel.from_table.lower()
                to_table = db_rel.to_table.lower()
                rel_type = getattr(db_rel, "relationship_type", getattr(db_rel, "type", "one_to_many"))

            # Check if this database relationship matches the LLM relationship
            if self._tables_match_nodes(from_table, llm_rel.from_node) and self._tables_match_nodes(
                to_table, llm_rel.to_node
            ):
                return self._build_relationship_mapping(db_rel, llm_rel, rel_type)

            # Also try reverse direction for bidirectional relationships
            if self._tables_match_nodes(to_table, llm_rel.from_node) and self._tables_match_nodes(
                from_table, llm_rel.to_node
            ):
                return self._build_relationship_mapping(db_rel, llm_rel, rel_type, reverse=True)

        # If no direct match found, try to infer from foreign keys
        return self._infer_relationship_from_foreign_keys(llm_rel, entity_tables)

    def _get_source_table_for_node(self, node_name: str) -> str:
        """Get the source table name for a given LLM node name."""
        # This should be called within _convert_llm_to_graph_model
        # where we have access to the LLM model context
        if hasattr(self, "_current_llm_model") and self._current_llm_model:
            for llm_node in self._current_llm_model.nodes:
                # Check by node name or any of the labels
                if llm_node.name.lower() == node_name.lower() or any(
                    label.lower() == node_name.lower() for label in llm_node.labels
                ):
                    return llm_node.source_table

                # Also check if node_name matches any variation of source_table
                source_table = llm_node.source_table
                if self._tables_match_nodes(source_table, node_name):
                    return source_table
        return ""

    def _build_relationship_mapping(
        self,
        db_rel: "dict[str, Any] | RelationshipInfo",
        llm_rel: "LLMGraphRelationship",
        rel_type: str,
        reverse: bool = False,
    ) -> dict[str, Any]:
        """Build relationship mapping from database relationship."""
        if isinstance(db_rel, dict):
            from_table = db_rel.get("to_table" if reverse else "from_table", "")
            to_table = db_rel.get("from_table" if reverse else "to_table", "")
            from_col = db_rel.get("to_column" if reverse else "from_column")
            to_col = db_rel.get("from_column" if reverse else "to_column")
            join_table = db_rel.get("join_table")
            join_from_col = db_rel.get("join_to_column" if reverse else "join_from_column")
            join_to_col = db_rel.get("join_from_column" if reverse else "join_to_column")
        else:
            from_table = db_rel.to_table if reverse else db_rel.from_table
            to_table = db_rel.from_table if reverse else db_rel.to_table
            from_col = db_rel.to_column if reverse else db_rel.from_column
            to_col = db_rel.from_column if reverse else db_rel.to_column
            join_table = getattr(db_rel, "join_table", None)
            join_from_col = getattr(db_rel, "join_to_column" if reverse else "join_from_column", None)
            join_to_col = getattr(db_rel, "join_from_column" if reverse else "join_to_column", None)

        # Get primary keys for the tables from database structure
        from_table_pk = self._get_declared_primary_key(from_table)
        if not from_table_pk or not from_col or not to_col:
            logger.warning(
                "Ignoring relationship %s: database mapping is missing real columns",
                llm_rel.name,
            )
            return {}

        if not self._column_is_known(from_table, from_col) or not self._column_is_known(to_table, to_col):
            logger.warning(
                "Ignoring relationship %s: database mapping references an unknown column",
                llm_rel.name,
            )
            return {}

        # For many-to-many relationships, reference the join table FK columns
        # so the mapping file points at the actual SQL join table
        if rel_type == "many_to_many" and join_table and join_from_col and join_to_col:
            if not self._column_is_known(join_table, join_from_col) or not self._column_is_known(
                join_table, join_to_col
            ):
                logger.warning(
                    "Ignoring relationship %s: join mapping references an unknown column",
                    llm_rel.name,
                )
                return {}
            mapping = {
                "start_node": f"{join_table}.{join_from_col}",
                "end_node": f"{join_table}.{join_to_col}",
                "edge_type": llm_rel.name,
                "from_pk": from_table_pk,
                "join_table": join_table,
                "join_from_column": join_from_col,
                "join_to_column": join_to_col,
                "from_table": from_table,
                "to_table": to_table,
                "from_column": from_col,
                "to_column": to_col,
            }
        else:
            mapping = {
                "start_node": f"{from_table}.{from_col}",
                "end_node": f"{to_table}.{to_col}",
                "edge_type": llm_rel.name,
                "from_pk": from_table_pk,
            }

        # Determine source type
        source_type = "many_to_many" if rel_type == "many_to_many" else "table"

        # Get constraint name with proper handling
        constraint_name = llm_rel.name
        if isinstance(db_rel, dict):
            constraint_name = db_rel.get("constraint_name", llm_rel.name)
        elif hasattr(db_rel, "constraint_name") and db_rel.constraint_name:
            constraint_name = db_rel.constraint_name

        # For many-to-many relationships, use the join table as the source
        # name so the mapping file references the actual SQL table
        source_name = constraint_name
        if rel_type == "many_to_many" and join_table:
            source_name = join_table

        return {
            "source_type": source_type,
            "constraint_name": source_name,
            "from_table": from_table,
            "to_table": to_table,
            "mapping": mapping,
        }

    def _infer_relationship_from_foreign_keys(
        self,
        llm_rel: "LLMGraphRelationship",
        entity_tables: dict[str, Any],
    ) -> dict[str, Any]:
        """Infer relationship mapping from foreign key information."""
        # Find tables that match the relationship nodes
        from_table_name = None
        to_table_name = None

        for table_name in entity_tables:
            if self._tables_match_nodes(table_name, llm_rel.from_node):
                from_table_name = table_name
            if self._tables_match_nodes(table_name, llm_rel.to_node):
                to_table_name = table_name

        if not from_table_name or not to_table_name:
            logger.warning(
                "Could not find matching tables for relationship %s: from_node=%s->%s, to_node=%s->%s",
                llm_rel.name,
                llm_rel.from_node,
                from_table_name,
                llm_rel.to_node,
                to_table_name,
            )

            # Additional debug info: show available node mappings
            if hasattr(self, "_current_llm_model") and self._current_llm_model:
                logger.debug("Available LLM nodes:")
                for node in self._current_llm_model.nodes:
                    logger.debug(
                        "  Node: %s -> Source table: %s (Labels: %s)",
                        node.name,
                        node.source_table,
                        node.labels,
                    )

            # Try additional inference for known problematic patterns
            inferred_mapping = self._infer_problematic_relationships(llm_rel, entity_tables)
            if inferred_mapping:
                return inferred_mapping

            return {}

        foreign_key_columns = self._get_foreign_key_columns(from_table_name, to_table_name)
        if foreign_key_columns:
            fk_column, referenced_column = foreign_key_columns
            from_table_pk = self._get_declared_primary_key(from_table_name)
            if from_table_pk:
                return {
                    "source_type": "table",
                    "constraint_name": llm_rel.name,
                    "from_table": from_table_name,
                    "to_table": to_table_name,
                    "mapping": {
                        "start_node": f"{from_table_name}.{fk_column}",
                        "end_node": f"{to_table_name}.{referenced_column}",
                        "edge_type": llm_rel.name,
                        "from_pk": from_table_pk,
                    },
                }

        # Check reverse direction
        foreign_key_columns = self._get_foreign_key_columns(to_table_name, from_table_name)
        if foreign_key_columns:
            fk_column, referenced_column = foreign_key_columns
            to_table_pk = self._get_declared_primary_key(to_table_name)
            if to_table_pk:
                return {
                    "source_type": "table",
                    "constraint_name": llm_rel.name,
                    "from_table": to_table_name,
                    "to_table": from_table_name,
                    "mapping": {
                        "start_node": f"{to_table_name}.{fk_column}",
                        "end_node": f"{from_table_name}.{referenced_column}",
                        "edge_type": llm_rel.name,
                        "from_pk": to_table_pk,
                    },
                }

        # Try additional inference for problematic relationships
        return self._infer_problematic_relationships(llm_rel, entity_tables)

    def _infer_problematic_relationships(
        self,
        llm_rel: "LLMGraphRelationship",
        entity_tables: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle relationship patterns using generic inference strategies."""

        # Try to infer relationship based on table name patterns
        from_candidates = []
        to_candidates = []

        # Look for tables that could match the relationship nodes
        for table_name in entity_tables:
            if self._tables_match_nodes(table_name, llm_rel.from_node):
                from_candidates.append(table_name)
            if self._tables_match_nodes(table_name, llm_rel.to_node):
                to_candidates.append(table_name)

        # If we can't find exact matches, try pattern inference
        if not from_candidates and not to_candidates:
            return {}

        # Use the first matching candidates
        from_table = from_candidates[0] if from_candidates else None
        to_table = to_candidates[0] if to_candidates else None

        if not from_table or not to_table:
            logger.warning(
                "Could not find complete table mapping for relationship %s",
                llm_rel.name,
            )
            return {}

        foreign_key_columns = self._get_foreign_key_columns(from_table, to_table)
        if not foreign_key_columns:
            logger.warning(
                "Skipping relationship %s: no analyzed foreign key connects %s to %s",
                llm_rel.name,
                from_table,
                to_table,
            )
            return {}

        fk_column, referenced_column = foreign_key_columns

        # Get primary key for from_table
        from_table_pk = self._get_declared_primary_key(from_table)
        if from_table_pk is None:
            return {}

        mapping = {
            "start_node": f"{from_table}.{fk_column}",
            "end_node": f"{to_table}.{referenced_column}",
            "edge_type": llm_rel.name,
            "from_pk": from_table_pk,
        }

        logger.info(
            "Inferred relationship mapping for %s: %s.%s -> %s.%s",
            llm_rel.name,
            from_table,
            fk_column,
            to_table,
            referenced_column,
        )

        return {
            "source_type": "table",  # Use supported type for migration agent
            "constraint_name": llm_rel.name,
            "from_table": from_table,
            "to_table": to_table,
            "mapping": mapping,
            "relationship_type": "one_to_many",  # Default assumption
        }

    def _get_foreign_key_columns(self, from_table: str, to_table: str) -> tuple[str, str] | None:
        """Return the analyzed foreign-key and referenced columns between two tables."""
        table_info = self._get_table_info(from_table)
        if table_info is None:
            return None

        if isinstance(table_info, dict):
            foreign_keys = table_info.get("foreign_keys", []) or []
        else:
            foreign_keys = getattr(table_info, "foreign_keys", []) or []

        for foreign_key in foreign_keys:
            if isinstance(foreign_key, dict):
                referenced_table = foreign_key.get("referenced_table", "")
                fk_column = foreign_key.get("column", "")
                referenced_column = foreign_key.get("referenced_column", "")
            else:
                referenced_table = getattr(foreign_key, "referenced_table", "")
                fk_column = getattr(foreign_key, "column_name", "")
                referenced_column = getattr(foreign_key, "referenced_column", "")

            if str(referenced_table).casefold() != to_table.casefold():
                continue

            actual_fk = self._resolve_table_column(from_table, str(fk_column))
            actual_referenced = self._resolve_table_column(to_table, str(referenced_column))
            if actual_fk and actual_referenced:
                return actual_fk, actual_referenced

        return None

    def _tables_match_nodes(self, table_name: str, node_name: str) -> bool:
        """Check if a table name matches a node name (flexible matching)."""
        table_lower = table_name.lower()
        node_lower = node_name.lower()

        # Direct match
        if table_lower == node_lower:
            return True

        # Singularized match (e.g., "titles" table -> "Title" node)
        if table_lower.rstrip("s") == node_lower:
            return True

        # Pluralized match (e.g., "title" node -> "Titles" table)
        if table_lower == node_lower + "s":
            return True

        # Handle underscores to camelcase
        # (e.g., "alias_attributes" -> "AliasAttribute")
        table_camel = "".join(word.capitalize() for word in table_lower.split("_"))
        if table_camel.lower() == node_lower:
            return True

        # Handle trailing underscores (e.g., "names_" -> "Name")
        if table_lower.rstrip("_") == node_lower:
            return True
        if table_lower.rstrip("_s") == node_lower:
            return True

        # Handle reverse: node with underscores to table
        node_parts = node_lower.replace("_", " ").split()
        if len(node_parts) > 1:
            # Convert CamelCase to snake_case for comparison
            import re

            snake_case = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", node_name)
            snake_case = re.sub("([a-z0-9])([A-Z])", r"\1_\2", snake_case).lower()
            if table_lower == snake_case:
                return True

        # Handle specific patterns that are common across databases
        specific_mappings = {
            # Common pattern variations
            "genres": ["genre"],
            "ratings": ["rating"],
        }

        # Check if table has specific mapping to node
        table_base = table_lower.split("_")[-1]  # Get last part after underscore
        if table_base in specific_mappings:
            return node_lower in specific_mappings[table_base]

        # Check reverse mapping (node to table)
        for table_pattern, node_patterns in specific_mappings.items():
            if node_lower in node_patterns and (
                table_lower.endswith(table_pattern) or table_lower.endswith(table_pattern + "s")
            ):
                return True

        # Handle prefix patterns like "title_" + concept
        if "_" in table_lower:
            table_parts = table_lower.split("_")
            if len(table_parts) == 2:
                _prefix, suffix = table_parts
                # Pattern: prefix_suffix -> Suffix (e.g., title_genres -> Genre)
                if suffix.rstrip("s") == node_lower:
                    return True

        return False

    def _map_node_name_to_labels(self, node_name: str, llm_model) -> list[str]:
        """Map LLM node name to the actual labels defined in the model."""
        for llm_node in llm_model.nodes:
            if llm_node.name.lower() == node_name.lower() or any(
                label.lower() == node_name.lower() for label in llm_node.labels
            ):
                return llm_node.labels

        # Fallback to the node name itself as label
        return [node_name]

    def _get_table_primary_key(self, table_name: str) -> str:
        """Get the primary key column name for a table from database structure."""
        declared_primary_key = self._get_declared_primary_key(table_name)
        if declared_primary_key:
            return declared_primary_key

        if not hasattr(self, "_database_structure"):
            return f"{table_name}_id"  # Default fallback

        # Check entity tables first
        entity_tables = self._database_structure.get("entity_tables", {})
        table_info = entity_tables.get(table_name)

        if table_info:
            # Get primary keys from table info
            primary_keys = table_info.get("primary_keys", [])
            if primary_keys:
                return primary_keys[0]  # Return first primary key

            # Fallback: look in schema for primary key
            schema = table_info.get("schema", [])
            for col_info in schema:
                if isinstance(col_info, dict):
                    if col_info.get("key") == "PRI":
                        return col_info.get("field", f"{table_name}_id")
                elif hasattr(col_info, "is_primary_key") and col_info.is_primary_key:
                    return col_info.name

        # Final fallback: conventional naming
        return f"{table_name}_id"
