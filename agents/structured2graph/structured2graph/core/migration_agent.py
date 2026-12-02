# flake8: noqa — legacy agent module, not yet lint-clean; see AGENTS.md.
"""
SQL Database to Graph Migration Agent

This agent analyzes SQL databases, generates appropriate Cypher queries,
and migrates data to graph databases using LangGraph workflow.
"""

import hashlib
import json
import logging
import os
from typing import Dict, List, Any, TypedDict, Optional, cast

from langgraph.graph import StateGraph, END  # noqa: E402
from langchain_core.runnables.config import RunnableConfig  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langchain_anthropic import ChatAnthropic  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from structured2graph.query_generation.cypher_generator import CypherGenerator  # noqa: E402
from structured2graph.core.hygm import HyGM, ModelingMode, GraphModelingStrategy  # noqa: E402
from structured2graph.core.hygm.validation import validate_memgraph_data  # noqa: E402
from memgraph_toolbox.api.memgraph import Memgraph  # noqa: E402
from structured2graph.database.factory import DatabaseAnalyzerFactory  # noqa: E402
from structured2graph.core.utils.meta_graph import (  # noqa: E402
    node_key as meta_node_key,
    relationship_key as meta_relationship_key,
    summarize_node as meta_summarize_node,
    summarize_relationship as meta_summarize_relationship,
    summarize_nodes as meta_summarize_nodes,
    summarize_relationships as meta_summarize_relationships,
)

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class MigrationState(TypedDict):
    """State for the migration workflow."""

    source_db_config: Dict[str, Any]
    memgraph_config: Optional[Dict[str, str]]
    database_structure: Dict[str, Any]
    graph_model: Any  # HyGM GraphModel object
    migration_queries: List[str]
    current_step: str
    errors: List[str]
    completed_tables: List[str]
    total_tables: int
    created_indexes: List[str]
    created_constraints: List[str]
    validation_report: Dict[str, Any]  # Post-migration validation results
    existing_meta_graph: Optional[Dict[str, Any]]


def source_host_for_memgraph(host: str) -> str:
    """
    The host Memgraph uses to reach the source database during the copy.

    ``SQL2MG_SOURCE_HOST`` wins when set, for example a container name on a shared
    Docker network, or a host name Memgraph Cloud can reach. Otherwise
    ``localhost`` and ``127.0.0.1`` become ``host.docker.internal``, which only
    works when Memgraph runs in Docker Desktop.
    """
    override = os.getenv("SQL2MG_SOURCE_HOST", "").strip()
    if override:
        return override
    if host in ("localhost", "127.0.0.1"):
        return "host.docker.internal"
    return host


class SQLToMemgraphAgent:
    """Agent for migrating SQL databases to graph databases."""

    def __init__(
        self,
        modeling_mode: ModelingMode = ModelingMode.AUTOMATIC,
        graph_modeling_strategy: GraphModelingStrategy = (GraphModelingStrategy.DETERMINISTIC),
        meta_graph_policy: str = "auto",
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
    ):
        """Initialize the migration agent.

        Args:
            modeling_mode: Graph modeling mode
                - AUTOMATIC: Generate graph model automatically (default)
                - INCREMENTAL: Review tables and refine interactively
            graph_modeling_strategy: Strategy for graph model creation
                - DETERMINISTIC: Rule-based graph creation (default)
                - LLM_POWERED: LLM generates the graph model
            meta_graph_policy: Meta graph handling policy
            llm_provider: LLM provider name (openai/anthropic/gemini)
            llm_model: Specific model name to use
        """
        # Initialize LLM client if using LLM strategy OR incremental mode
        # (incremental mode needs LLM for natural language modifications)
        self.llm = None
        needs_llm = (
            graph_modeling_strategy == GraphModelingStrategy.LLM_POWERED or modeling_mode == ModelingMode.INCREMENTAL
        )

        if needs_llm:
            # Auto-detect provider from environment if not specified
            if llm_provider is None:
                llm_provider = os.getenv("LLM_PROVIDER")
                if llm_provider:
                    llm_provider = llm_provider.lower()
                    logger.info("Using LLM provider from environment: %s", llm_provider)
                else:
                    # Auto-detect based on available API keys
                    if os.getenv("OPENAI_API_KEY"):
                        llm_provider = "openai"
                        logger.info("Auto-detected LLM provider: OpenAI")
                    elif os.getenv("ANTHROPIC_API_KEY"):
                        llm_provider = "anthropic"
                        logger.info("Auto-detected LLM provider: Anthropic")
                    elif os.getenv("GOOGLE_API_KEY"):
                        llm_provider = "gemini"
                        logger.info("Auto-detected LLM provider: Gemini")
                    else:
                        raise ValueError(
                            "No LLM provider configured. Please set one of: "
                            "OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, "
                            "or set LLM_PROVIDER environment variable"
                        )

            # Create LangChain chat model based on provider
            provider_lower = llm_provider.lower()

            if provider_lower == "openai":
                model = llm_model or os.getenv("LLM_MODEL", "gpt-4o")
                self.llm = ChatOpenAI(model=model, temperature=0.1)
                logger.info("Initialized OpenAI client with model: %s", model)

            elif provider_lower == "anthropic":
                model = llm_model or os.getenv("LLM_MODEL", "claude-sonnet-5")
                # Current Claude models reject `temperature`; steer via prompting instead.
                self.llm = ChatAnthropic(model=model)
                logger.info("Initialized Anthropic client with model: %s", model)

            elif provider_lower == "gemini":
                model = llm_model or os.getenv("LLM_MODEL", "gemini-2.0-flash-exp")
                self.llm = ChatGoogleGenerativeAI(
                    model=model,
                    temperature=0.1,
                    google_api_key=os.getenv("GOOGLE_API_KEY"),
                )
                logger.info("Initialized Gemini client with model: %s", model)

            else:
                raise ValueError(
                    f"Unsupported LLM provider: {llm_provider}. Supported providers: openai, anthropic, gemini"
                )

        self.database_analyzer = None
        self.cypher_generator = CypherGenerator()
        self.modeling_mode = modeling_mode
        self.graph_modeling_strategy = graph_modeling_strategy
        policy = (meta_graph_policy or "auto").lower()
        if policy not in {"auto", "skip", "reset"}:
            logger.warning(
                "Unknown meta graph policy '%s'; defaulting to auto",
                meta_graph_policy,
            )
            policy = "auto"
        self.meta_graph_policy = policy

        self.memgraph_client: Optional[Memgraph] = None
        self._existing_meta_graph: Optional[Dict[str, Any]] = None
        self._current_graph_model: Optional[Any] = None
        self._ingestion_plan: Dict[str, Any] = {}
        self._source_signature: Dict[str, str] = {}

        # Build the workflow graph
        self.workflow = self._build_workflow()

    def _get_db_config_for_migrate(self, db_config: Dict[str, Any]) -> str:
        """
        Convert database config for the copy procedure, which runs inside Memgraph.

        Memgraph has to reach the source database itself. ``SQL2MG_SOURCE_HOST``
        and ``SQL2MG_SOURCE_PORT`` set the host and port it uses. Without them,
        ``localhost`` and ``127.0.0.1`` become ``host.docker.internal``, which
        works when Memgraph runs in Docker Desktop.
        """
        migrate_host = source_host_for_memgraph(db_config["host"])

        config_lines = [
            f"user: '{db_config['user']}'",
            f"password: '{db_config['password']}'",
            f"host: '{migrate_host}'",
            f"database: '{db_config['database']}'",
        ]

        port = os.getenv("SQL2MG_SOURCE_PORT", "").strip() or db_config.get("port")
        if port:
            config_lines.append(f"port: {int(port)}")

        config_body = ",\n    ".join(config_lines)
        return f"""{{
    {config_body}
}}"""

    def _copy_procedure_name(self, db_type: str) -> str:
        """
        ``cross_database.<db>`` when Memgraph has it (3.11 and later), else ``migrate.<db>``.

        Since Memgraph 3.11, ``migrate.*`` are deprecated aliases of ``cross_database.*``.
        """
        if self.memgraph_client:
            try:
                rows = self.memgraph_client.query(
                    "CALL mg.procedures() YIELD name WHERE name = $name RETURN count(name) AS found",
                    {"name": f"cross_database.{db_type}"},
                )
                if rows and rows[0].get("found"):
                    return f"cross_database.{db_type}"
            except Exception as e:
                logger.debug("Could not list Memgraph procedures: %s", e)
        return f"migrate.{db_type}"

    def _qualify_table_name(self, table_name: str, db_config: Dict[str, Any]) -> str:
        """Add schema qualification when needed for the source database."""

        if not table_name:
            return table_name

        db_type = db_config.get("database_type", "mysql")
        schema = db_config.get("schema")

        if db_type == "postgresql" and schema and "." not in table_name:
            return f"{schema}.{table_name}"

        return table_name

    def _compute_source_signature(
        self,
        state: MigrationState,
    ) -> Dict[str, str]:
        """Create a deterministic signature for the source database."""
        config = state.get("source_db_config", {})
        structure = state.get("database_structure", {})
        host = config.get("host", "")
        database = config.get("database", "")
        db_type = structure.get("database_type") or config.get("database_type") or "mysql"
        signature = {
            "host": host,
            "database": database,
            "type": db_type,
        }
        self._source_signature = signature
        return signature

    def _node_key(self, node: Any) -> str:
        """Generate a stable key for a graph node definition."""
        return meta_node_key(node)

    def _relationship_key(self, rel: Any) -> str:
        """Generate a stable key for a graph relationship."""
        return meta_relationship_key(rel)

    def _summarize_node(self, node: Any) -> Dict[str, Any]:
        """Create a JSON-serializable summary for a node definition."""
        return meta_summarize_node(node)

    def _summarize_relationship(self, rel: Any) -> Dict[str, Any]:
        """Create a JSON-serializable summary for a relationship."""
        return meta_summarize_relationship(rel)

    def _graph_model_schema(self, model: Any) -> Dict[str, Any]:
        """Convert a graph model to schema format if possible."""
        if hasattr(model, "to_schema_format"):
            return model.to_schema_format()
        return {}

    def _graph_model_hash(self, schema: Dict[str, Any]) -> str:
        """Compute a stable hash for a schema dictionary."""
        schema_json = json.dumps(schema, sort_keys=True)
        return hashlib.sha256(schema_json.encode("utf-8")).hexdigest()

    def _build_node_summaries(self, model: Any) -> Dict[str, Any]:
        """Build summaries for all nodes in a model."""
        return meta_summarize_nodes(getattr(model, "nodes", []))

    def _build_relationship_summaries(self, model: Any) -> Dict[str, Any]:
        """Build summaries for all relationships in a model."""
        return meta_summarize_relationships(getattr(model, "edges", []))

    def _load_existing_meta_graph(self, state: MigrationState) -> None:
        """Read stored migration metadata from Memgraph if available."""
        if not self.memgraph_client:
            return

        signature = self._compute_source_signature(state)
        query = (
            "MATCH (meta:MigrationAgent {source_host: $host, "
            "source_database: $database, source_type: $type}) "
            "RETURN meta LIMIT 1"
        )
        result = self.memgraph_client.query(
            query,
            {
                "host": signature["host"],
                "database": signature["database"],
                "type": signature["type"],
            },
        )

        if result:
            meta = result[0].get("meta", {})
            props = meta.get("properties", {})
            node_data = props.get("node_summaries") or "{}"
            rel_data = props.get("relationship_summaries") or "{}"
            table_counts = props.get("table_counts") or "{}"
            self._existing_meta_graph = {
                "model_hash": props.get("model_hash"),
                "node_summaries": json.loads(node_data),
                "relationship_summaries": json.loads(rel_data),
                "table_counts": json.loads(table_counts),
            }
            state["existing_meta_graph"] = self._existing_meta_graph
            logger.info(
                "Loaded existing migration metadata for %s/%s",
                signature["host"],
                signature["database"],
            )
        else:
            self._existing_meta_graph = None
            state["existing_meta_graph"] = None
            logger.info(
                "No existing migration metadata found for %s/%s",
                signature["host"],
                signature["database"],
            )

    def _calculate_ingestion_plan(
        self,
        graph_model: Any,
        structure: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Determine which nodes and relationships need migration."""
        plan = {
            "nodes": set(),
            "relationships": set(),
            "node_reasons": {},
            "relationship_reasons": {},
        }

        table_counts = structure.get("table_counts", {}) or {}
        existing = self._existing_meta_graph or {}
        existing_nodes = existing.get("node_summaries", {}) or {}
        existing_rels = existing.get("relationship_summaries", {}) or {}
        existing_counts = existing.get("table_counts", {}) or {}

        node_keys_by_source: Dict[str, str] = {}
        label_keys: Dict[str, str] = {}

        for node in getattr(graph_model, "nodes", []):
            key = self._node_key(node)
            summary = self._summarize_node(node)
            source_name = summary.get("source")
            if source_name:
                node_keys_by_source[source_name] = key
            label_key = "|".join(sorted(summary.get("labels", [])))
            label_keys[label_key] = key

            reasons: List[str] = []
            stored = existing_nodes.get(key)
            if not stored:
                reasons.append("new node definition")
            else:
                if summary["properties"] != stored.get("properties", []):
                    reasons.append("properties changed")
                if summary["id_field"] != stored.get("id_field"):
                    reasons.append("identifier changed")

            table_name = summary.get("source")
            if table_name:
                new_count = table_counts.get(table_name)
                old_count = existing_counts.get(table_name)
                if new_count is not None:
                    if old_count is None:
                        reasons.append("table count unavailable previously")
                    elif new_count != old_count:
                        if new_count > old_count:
                            reasons.append("source data increased")
                        else:
                            reasons.append("source data changed")

            if reasons or not existing_nodes:
                plan["nodes"].add(key)
                plan["node_reasons"][key] = reasons or ["initial migration"]

        for rel in getattr(graph_model, "edges", []):
            key = self._relationship_key(rel)
            summary = self._summarize_relationship(rel)
            reasons: List[str] = []
            stored = existing_rels.get(key)
            if not stored:
                reasons.append("new relationship definition")
            else:
                if summary["mapping"] != stored.get("mapping", {}):
                    reasons.append("mapping changed")
                if summary["start"] != stored.get("start", []):
                    reasons.append("start labels changed")
                if summary["end"] != stored.get("end", []):
                    reasons.append("end labels changed")

            start_key = None
            end_key = None
            start_table = summary.get("start_table")
            end_table = summary.get("end_table")
            if start_table and start_table in node_keys_by_source:
                start_key = node_keys_by_source[start_table]
            if end_table and end_table in node_keys_by_source:
                end_key = node_keys_by_source[end_table]
            if not start_key:
                label = "|".join(summary.get("start", []))
                start_key = label_keys.get(label)
            if not end_key:
                label = "|".join(summary.get("end", []))
                end_key = label_keys.get(label)

            dependent_update = False
            if start_key and start_key in plan["nodes"]:
                dependent_update = True
            if end_key and end_key in plan["nodes"]:
                dependent_update = True
            if dependent_update and "dependent node update" not in reasons:
                reasons.append("dependent node update")

            if reasons or not existing_rels:
                plan["relationships"].add(key)
                plan["relationship_reasons"][key] = reasons or ["initial migration"]

        self._ingestion_plan = plan
        return plan

    def _store_meta_graph(self, state: MigrationState) -> None:
        """Persist the current graph model metadata to Memgraph."""
        if not self.memgraph_client:
            return

        graph_model = state.get("graph_model")
        if not graph_model:
            return

        structure = state.get("database_structure", {})
        schema = self._graph_model_schema(graph_model)
        node_summaries = self._build_node_summaries(graph_model)
        rel_summaries = self._build_relationship_summaries(graph_model)
        table_counts = structure.get("table_counts", {}) or {}

        model_hash = self._graph_model_hash(schema)
        signature = self._source_signature or self._compute_source_signature(state)

        query = (
            "MERGE (meta:MigrationAgent {source_host: $host, "
            "source_database: $database, source_type: $type}) "
            "SET meta.last_migrated_at = datetime(), "
            "meta.model_hash = $model_hash, "
            "meta.schema = $schema, "
            "meta.node_summaries = $node_summaries, "
            "meta.relationship_summaries = $relationship_summaries, "
            "meta.table_counts = $table_counts"
        )

        self.memgraph_client.query(
            query,
            {
                "host": signature.get("host", ""),
                "database": signature.get("database", ""),
                "type": signature.get("type", ""),
                "model_hash": model_hash,
                "schema": json.dumps(schema, sort_keys=True),
                "node_summaries": json.dumps(node_summaries, sort_keys=True),
                "relationship_summaries": json.dumps(
                    rel_summaries,
                    sort_keys=True,
                ),
                "table_counts": json.dumps(table_counts, sort_keys=True),
            },
        )

        logger.info(
            "Stored migration metadata for %s/%s",
            signature.get("host", ""),
            signature.get("database", ""),
        )

    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow with clear separation of concerns."""
        # ty limitation: a plain TypedDict doesn't structurally satisfy
        # langgraph's StateLike protocol bound (verified with a minimal
        # TypedDict + StateGraph repro outside this codebase) even though it's
        # exactly the documented, supported way to declare LangGraph state.
        workflow = StateGraph(MigrationState)  # ty: ignore[invalid-argument-type]

        # Add nodes - refactored for better modularity
        workflow.add_node(
            "connect_and_analyze_schema",
            self._connect_and_analyze_schema,
        )
        workflow.add_node(
            "create_graph_model",
            self._create_graph_model,
        )
        workflow.add_node(
            "create_indexes",
            self._create_indexes,
        )
        workflow.add_node(
            "generate_cypher_queries",
            self._generate_cypher_queries,
        )
        workflow.add_node(
            "prepare_target_database",
            self._prepare_target_database,
        )
        workflow.add_node(
            "execute_data_migration",
            self._execute_data_migration,
        )
        workflow.add_node(
            "validate_post_migration",
            self._validate_post_migration,
        )

        # Add conditional edges for better error handling
        workflow.add_edge(
            "connect_and_analyze_schema",
            "prepare_target_database",
        )
        workflow.add_edge(
            "prepare_target_database",
            "create_graph_model",
        )
        workflow.add_edge("create_graph_model", "create_indexes")
        workflow.add_edge("create_indexes", "generate_cypher_queries")
        workflow.add_edge("generate_cypher_queries", "execute_data_migration")
        workflow.add_edge("execute_data_migration", "validate_post_migration")
        workflow.add_edge("validate_post_migration", END)

        # Set entry point
        workflow.set_entry_point("connect_and_analyze_schema")

        # Return the workflow (not compiled) so caller can add checkpointer
        return workflow

    def _connect_and_analyze_schema(
        self,
        state: MigrationState,
    ) -> MigrationState:
        """Connect to source database and prepare info for HyGM."""
        logger.info("Preparing database connection for HyGM analysis...")

        try:
            # Initialize database analyzer to test connection
            source_config = state["source_db_config"].copy()
            db_type = source_config.pop("database_type", "mysql")

            database_analyzer = DatabaseAnalyzerFactory.create_analyzer(
                database_type=db_type,
                **source_config,
            )

            if not database_analyzer.connect():
                raise Exception("Failed to connect to source database")
            # Kept open for post-migration validation; closed after the run.
            self.database_analyzer = database_analyzer

            # Get basic database structure for HyGM
            db_structure = database_analyzer.get_database_structure()
            hygm_data = db_structure.to_hygm_format()

            # Store the database structure for HyGM
            state["database_structure"] = hygm_data
            state["total_tables"] = len(hygm_data.get("entity_tables", {}))
            state["current_step"] = "Database connection established"

            logger.info("Database structure prepared for HyGM analysis")

        except Exception as e:
            logger.error(f"Error connecting to database: {e}")
            state["errors"].append(f"Database connection failed: {e}")

        return state

    def _create_graph_model(self, state: MigrationState) -> MigrationState:
        """Create graph model using HyGM based on analyzed schema."""
        logger.info("Creating graph model using HyGM...")

        try:
            hygm_data = state["database_structure"]

            # Log the modeling mode being used
            if self.modeling_mode == ModelingMode.INCREMENTAL:
                logger.info(
                    "Using incremental graph modeling mode with an end-of-session interactive refinement option"
                )
            else:
                logger.info("Using automatic graph modeling mode")

            # Create graph modeler with strategy and mode
            graph_modeler = HyGM(
                llm=self.llm,
                mode=self.modeling_mode,
                strategy=self.graph_modeling_strategy,
                existing_meta_graph=state.get("existing_meta_graph"),
            )

            # Log the strategy being used
            strategy_name = self.graph_modeling_strategy.value
            logger.info(f"Using {strategy_name} graph modeling strategy")

            # Generate graph model using new unified interface
            graph_model = graph_modeler.create_graph_model(
                hygm_data,
                domain_context="Database migration to graph database",
            )

            # Store the graph model in state
            state["graph_model"] = graph_model

            logger.info(
                f"Graph model created with {len(graph_model.nodes)} "
                f"node types and {len(graph_model.edges)} "
                f"relationship types"
            )

            state["current_step"] = "Graph model created successfully"

        except Exception as e:
            logger.error(f"Graph modeling failed: {e}")
            # HyGM is required - propagate the error
            return self._handle_step_error(state, "creating graph model", e)

        return state

    def _prepare_target_database(
        self,
        state: MigrationState,
    ) -> MigrationState:
        """Prepare the target Memgraph database for migration."""
        logger.info("Preparing target database for migration...")

        try:
            # Initialize Memgraph connection
            config_value = state.get("memgraph_config")
            if not config_value:
                raise Exception("Memgraph configuration is required")
            config = cast(Dict[str, str], config_value)

            url = config.get("url")
            if not url:
                raise Exception("Memgraph configuration must include 'url'")

            username = config.get("username") or ""
            password = config.get("password") or ""
            database = config.get("database") or "memgraph"

            self.memgraph_client = Memgraph(
                url=url,
                username=username,
                password=password,
                database=database,
            )

            # Test Memgraph connection
            test_query = "MATCH (n) RETURN count(n) as node_count LIMIT 1"
            self.memgraph_client.query(test_query)
            logger.info("Memgraph connection established successfully")

            # Load existing meta graph to plan incremental ingestion
            policy = getattr(self, "meta_graph_policy", "auto")
            if policy == "skip":
                logger.info("Meta graph loading skipped by configuration")
                self._existing_meta_graph = None
                state["existing_meta_graph"] = None
            else:
                self._load_existing_meta_graph(state)
                if self._existing_meta_graph:
                    if policy == "reset":
                        logger.info(
                            "Existing migration metadata ignored due to reset policy",
                        )
                        self._existing_meta_graph = None
                        state["existing_meta_graph"] = None
                    else:
                        logger.info(
                            "Existing migration metadata detected; data will be merged",
                        )
                else:
                    logger.info(
                        "No migration metadata found; treating this as an initial run",
                    )

            state["current_step"] = "Target database prepared successfully"

        except Exception as e:
            logger.error(f"Error preparing target database: {e}")
            state["errors"].append(f"Database preparation failed: {e}")
            state["current_step"] = "Database preparation failed"

        return state

    def _execute_data_migration(self, state: MigrationState) -> MigrationState:
        """Execute the actual data migration queries."""
        logger.info("Executing data migration...")

        try:
            memgraph_client = self.memgraph_client
            if not memgraph_client:
                raise Exception("Memgraph client is not initialized")

            queries = state["migration_queries"]

            # Execute all migration queries sequentially
            successful_queries = 0
            for i, query in enumerate(queries):
                # Skip empty queries but keep comment-only blocks for context
                query_lines = [line.strip() for line in query.strip().split("\n")]
                non_comment_lines = [line for line in query_lines if line and not line.startswith("//")]

                if non_comment_lines:  # Has actual Cypher code
                    try:
                        logger.info(
                            "Executing query %d/%d...",
                            i + 1,
                            len(queries),
                        )
                        memgraph_client.query(query)
                        successful_queries += 1

                        # Log progress for node creation queries
                        if "MERGE (n:" in query or "CREATE (n:" in query:
                            # Extract table name from comment line
                            # Comment format: "// Merge {label} nodes from {table} table (HyGM optimized)"
                            table_name = None
                            for line in query_lines:
                                if line.startswith("//") and " from " in line and " table" in line:
                                    try:
                                        # Extract table name from comment
                                        parts = line.split(" from ")[1].split(" table")[0].strip()
                                        table_name = parts
                                        break
                                    except (IndexError, AttributeError):
                                        pass

                            if table_name:
                                logger.info(f"Successfully migrated data from table: {table_name}")
                                # Update completed tables list
                                if table_name not in state["completed_tables"]:
                                    state["completed_tables"].append(table_name)
                        elif ("MERGE (" in query or "CREATE (" in query) and "-[:" in query:
                            logger.info("Successfully created relationships")

                    except Exception as e:
                        logger.error(f"Failed to execute query {i + 1}: {e}")
                        logger.error(f"Query: {query[:100]}...")
                        state["errors"].append(f"Query execution failed: {e}")

            logger.info(f"Migration completed: {successful_queries}/{len(queries)} queries executed successfully")
            state["current_step"] = "Data migration completed"

        except Exception as e:
            logger.error(f"Error executing data migration: {e}")
            state["errors"].append(f"Data migration failed: {e}")

        return state

    def _execute_queries_with_logging(
        self,
        queries: List[str],
        query_type: str,
        memgraph_client: Memgraph,
        success_list: List[str],
        warning_prefix: str = "warning",
    ) -> None:
        """Execute queries with consistent logging and error handling."""
        for query in queries:
            try:
                logger.info("Creating %s: %s", query_type, query)
                memgraph_client.query(query)
                success_list.append(query)
            except Exception as e:
                # Some queries might already exist, log but continue
                logger.warning(
                    f"{query_type.capitalize()} creation {warning_prefix}: %s",
                    e,
                )

    def _handle_step_error(
        self,
        state: MigrationState,
        step_name: str,
        error: Exception,
    ) -> MigrationState:
        """Standardized error handling for workflow steps."""
        error_msg = f"Error {step_name}: {error}"
        failure_msg = f"{step_name.capitalize()} failed: {error}"

        logger.error(error_msg)
        state["errors"].append(failure_msg)
        state["current_step"] = f"{step_name.capitalize()} failed"

        return state

    def _create_indexes(self, state: MigrationState) -> MigrationState:
        """Create indexes and constraints in Memgraph before migration."""
        logger.info("Creating HyGM indexes and constraints...")

        try:
            # Use the existing Memgraph connection from prepare_target_database
            if not self.memgraph_client:
                raise Exception("No Memgraph connection available")

            # Track created indexes and constraints
            created_indexes = []
            created_constraints = []

            # Get the HyGM graph model (required)
            graph_model = state.get("graph_model")
            if not graph_model or not hasattr(graph_model, "node_indexes"):
                raise Exception("HyGM graph model with indexes is required")

            logger.info("Using HyGM-provided indexes and constraints")

            # Generate index queries from HyGM graph model
            index_queries = self.cypher_generator.generate_index_queries_from_hygm(graph_model.node_indexes)

            # Generate constraint queries from HyGM graph model
            constraint_queries = self.cypher_generator.generate_constraint_queries_from_hygm(
                graph_model.node_constraints
            )

            logger.info(
                "HyGM provided %d indexes and %d constraints",
                len(index_queries),
                len(constraint_queries),
            )

            # Execute constraint queries first
            self._execute_queries_with_logging(
                constraint_queries,
                "constraint",
                self.memgraph_client,
                created_constraints,
            )

            # Execute index queries
            self._execute_queries_with_logging(index_queries, "index", self.memgraph_client, created_indexes)

            # Store results in state
            state["created_indexes"] = created_indexes
            state["created_constraints"] = created_constraints
            state["current_step"] = "HyGM indexes and constraints created"

            logger.info(
                "Created %d constraints and %d indexes from HyGM model",
                len(created_constraints),
                len(created_indexes),
            )

        except Exception as e:
            return self._handle_step_error(state, "creating indexes", e)

        return state

    def _generate_cypher_queries(
        self,
        state: MigrationState,
    ) -> MigrationState:
        """Generate merge-based Cypher queries using the ingestion plan."""
        logger.info("Generating Cypher queries based on HyGM graph model...")

        try:
            source_db_config = state["source_db_config"]
            graph_model = state.get("graph_model")
            if not graph_model:
                raise Exception("HyGM graph model is required for migration")

            self._current_graph_model = graph_model

            structure = state.get("database_structure", {})
            plan = self._calculate_ingestion_plan(graph_model, structure)
            nodes_to_migrate = plan["nodes"]
            relationships_to_migrate = plan["relationships"]

            if not nodes_to_migrate and not relationships_to_migrate:
                logger.info("Schema and table counts already match stored metadata; no migration queries generated")
                state["migration_queries"] = []
                state["current_step"] = "No new data to migrate"
                return state

            for node_key in sorted(nodes_to_migrate):
                reasons = plan["node_reasons"].get(node_key, [])
                reason_text = ", ".join(reasons) if reasons else "initial migration"
                logger.info("Node plan %s → %s", node_key, reason_text)

            for rel_key in sorted(relationships_to_migrate):
                reasons = plan["relationship_reasons"].get(rel_key, [])
                reason_text = ", ".join(reasons) if reasons else "initial migration"
                logger.info("Relationship plan %s → %s", rel_key, reason_text)

            queries: List[str] = []
            db_config_str = self._get_db_config_for_migrate(source_db_config)
            db_type = source_db_config.get("database_type", "mysql")
            procedure_name = self._copy_procedure_name(db_type)
            logger.info("Using %s procedure for data ingestion", procedure_name)

            for node_def in graph_model.nodes:
                node_key = self._node_key(node_def)
                if nodes_to_migrate and node_key not in nodes_to_migrate:
                    continue

                source = getattr(node_def, "source", None)
                source_table = getattr(source, "name", None) or "unknown"
                qualified_table = self._qualify_table_name(source_table, source_db_config)
                node_label = node_def.primary_label

                properties = [
                    prop.key if hasattr(prop, "key") else str(prop) for prop in getattr(node_def, "properties", [])
                ]

                node_mapping = getattr(source, "mapping", {}) if source else {}
                id_field = node_mapping.get("id_field")
                if not id_field and properties:
                    id_field = properties[0]

                if id_field and id_field not in properties:
                    properties.append(id_field)

                if not id_field:
                    logger.warning(
                        "Skipping node %s: identifier field missing",
                        node_label,
                    )
                    continue

                if not properties:
                    logger.warning(
                        "No properties found for node %s from table %s",
                        node_label,
                        source_table,
                    )
                    continue

                properties_str = ", ".join(properties)
                node_query = f"""
// Merge {node_label} nodes from {source_table} table (HyGM optimized)
CALL {procedure_name}(
    'SELECT {properties_str} FROM {qualified_table}',
    {db_config_str}
)
YIELD row
MERGE (n:{node_label} {{{id_field}: row.{id_field}}})
SET n += row;"""
                queries.append(node_query)
                logger.info("Prepared merge query for %s", node_label)

            logger.info(
                "Preparing relationship queries for %d definitions",
                len(graph_model.edges),
            )

            for rel_def in graph_model.edges:
                rel_key = self._relationship_key(rel_def)
                if relationships_to_migrate and rel_key not in relationships_to_migrate:
                    continue

                rel_query = self._generate_hygm_relationship_query(
                    rel_def,
                    db_config_str,
                    source_db_config,
                    procedure_name,
                )
                if rel_query:
                    queries.append(rel_query)
                    logger.info(
                        "Prepared merge query for relationship %s",
                        rel_def.edge_type,
                    )

            state["migration_queries"] = queries
            state["current_step"] = "Migration queries prepared"

            logger.info("Generated %d migration queries", len(queries))

        except Exception as e:
            logger.error(f"Error generating HyGM-based Cypher queries: {e}")
            return self._handle_step_error(
                state,
                "generating cypher queries",
                e,
            )

        return state

    def _generate_hygm_relationship_query(
        self,
        rel_def,
        db_config_str: str,
        source_db_config: Dict[str, Any],
        procedure_name: str,
    ) -> str:
        """Create relationship query from HyGM definition."""

        try:
            if not rel_def.source or not rel_def.source.mapping:
                logger.warning(f"No source mapping for relationship {rel_def.edge_type}")
                return ""

            rel_name = rel_def.edge_type
            source_info = rel_def.source.mapping

            # Determine relationship type from HyGM source
            if rel_def.source.type == "many_to_many":
                return self._generate_many_to_many_hygm_query(
                    rel_name,
                    rel_def,
                    source_info,
                    db_config_str,
                    source_db_config,
                    procedure_name,
                )
            elif rel_def.source.type in ["table", "foreign_key"]:
                return self._generate_one_to_many_hygm_query(
                    rel_name,
                    rel_def,
                    source_info,
                    db_config_str,
                    source_db_config,
                    procedure_name,
                )
            else:
                logger.warning(
                    "Unsupported relationship type: %s",
                    rel_def.source.type,
                )
                return ""

        except Exception as e:
            logger.error(
                "Error generating relationship query for %s: %s",
                rel_def.edge_type,
                e,
            )
            return ""

    def _generate_one_to_many_hygm_query(
        self,
        rel_name: str,
        rel_def,
        source_info: Dict[str, Any],
        db_config_str: str,
        source_db_config: Dict[str, Any],
        procedure_name: str,
    ) -> str:
        """Generate one-to-many relationship query from HyGM mapping."""

        start_node = source_info.get("start_node", "")
        end_node = source_info.get("end_node", "")
        from_pk = source_info.get("from_pk")

        if not start_node or not end_node:
            logger.error("Missing relationship information for %s", rel_name)
            raise Exception(f"HyGM must provide complete relationship mapping for {rel_name}")

        try:
            from_table, fk_column = start_node.split(".", 1)
            to_table, to_column = end_node.split(".", 1)
        except ValueError:
            logger.error(
                "Invalid mapping format for %s: %s",
                rel_name,
                source_info,
            )
            raise Exception(f"HyGM must provide valid relationship mapping for {rel_name}")

        if not from_pk:
            raise Exception(f"HyGM must provide primary key information for {rel_name}")

        from_label = rel_def.start_node_labels[0] if rel_def.start_node_labels else from_table
        to_label = rel_def.end_node_labels[0] if rel_def.end_node_labels else to_table

        qualified_from_table = self._qualify_table_name(from_table, source_db_config)

        select_sql = f"SELECT {from_pk}, {fk_column} FROM {qualified_from_table} WHERE {fk_column} IS NOT NULL"

        query = f"""
// Merge {rel_name} relationships (HyGM: {from_label} -> {to_label})
CALL {procedure_name}(
    '{select_sql}',
    {db_config_str}
)
YIELD row
MATCH (from_node:{from_label} {{{from_pk}: row.{from_pk}}})
MATCH (to_node:{to_label} {{{to_column}: row.{fk_column}}})
MERGE (from_node)-[:{rel_name}]->(to_node);"""

        return query

    def _generate_many_to_many_hygm_query(
        self,
        rel_name: str,
        rel_def,
        source_info: Dict[str, Any],
        db_config_str: str,
        source_db_config: Dict[str, Any],
        procedure_name: str,
    ) -> str:
        """Generate many-to-many relationship query from HyGM mapping."""

        join_table = source_info.get("join_table")
        from_table = source_info.get("from_table")
        to_table = source_info.get("to_table")
        from_fk = source_info.get("join_from_column")
        to_fk = source_info.get("join_to_column")
        from_pk = source_info.get("from_column")
        to_pk = source_info.get("to_column")

        if not all([join_table, from_table, to_table, from_fk, to_fk, from_pk, to_pk]):
            logger.error(
                "Missing many-to-many relationship information for %s",
                rel_name,
            )
            raise Exception(f"HyGM must provide complete many-to-many mapping for {rel_name}")

        from_label = rel_def.start_node_labels[0] if rel_def.start_node_labels else from_table
        to_label = rel_def.end_node_labels[0] if rel_def.end_node_labels else to_table

        join_table_name = cast(str, join_table)
        qualified_join_table = self._qualify_table_name(join_table_name, source_db_config)

        select_sql = f"SELECT {from_fk}, {to_fk} FROM {qualified_join_table}"

        query = f"""
// Merge {rel_name} relationships via {join_table}
// (HyGM: {from_label} <-> {to_label})
CALL {procedure_name}(
    '{select_sql}',
    {db_config_str}
)
YIELD row
MATCH (from:{from_label} {{{from_pk}: row.{from_fk}}})
MATCH (to:{to_label} {{{to_pk}: row.{to_fk}}})
MERGE (from)-[:{rel_name}]->(to);"""
        return query

    def _validate_post_migration(
        self,
        state: MigrationState,
    ) -> MigrationState:
        """Validate post-migration results using HyGM schema comparison."""
        logger.info("Running post-migration validation...")

        try:
            # Check if we have a graph model to validate against
            if not state.get("graph_model"):
                logger.warning("No graph model available for validation")
                state["validation_report"] = {
                    "success": False,
                    "reason": "No graph model available",
                }
                state["current_step"] = "Post-migration validation skipped"
                return state

            # Reuse existing Memgraph connection from previous steps
            if not self.memgraph_client:
                logger.error("No Memgraph connection available for validation")
                state["validation_report"] = {
                    "success": False,
                    "reason": "No Memgraph connection available",
                }
                state["current_step"] = "Post-migration validation failed"
                return state

            # Get the graph model from state
            graph_model = state.get("graph_model")

            # Calculate expected data counts from MySQL for validation
            structure = state["database_structure"]
            expected_nodes = 0
            table_counts = structure.get("table_counts", {})

            # Default to all migrated tables when nothing specific is selected
            selected_tables = structure.get("selected_tables", [])
            if not selected_tables:
                # Use entity tables (exclude views and system tables)
                entity_tables = structure.get("entity_tables", {})
                selected_tables = list(entity_tables.keys())

            for table_name in selected_tables:
                if table_name in table_counts:
                    expected_nodes += table_counts[table_name]

            # Create expected data counts for the validator. `_update_metrics`
            # only ever reads the "nodes"/"relationships" keys (both int), so
            # this is declared/built as dict[str, int] -- `selected_tables`
            # was never read by the validator and has been dropped rather than
            # widening the type to accommodate a value nothing consumes.
            expected_data_counts: dict[str, int] = {
                "nodes": expected_nodes,
            }

            # Run validation using existing connection and data counts
            logger.info("Executing post-migration validation...")
            validation_result = validate_memgraph_data(
                expected_model=graph_model,
                memgraph_connection=self.memgraph_client,
                expected_data_counts=expected_data_counts,
                detailed_report=True,
                count_source_values=(self.database_analyzer.count_non_null if self.database_analyzer else None),
            )

            # Store validation results in state
            state["validation_report"] = {
                "success": validation_result.success,
                "summary": validation_result.summary,
                "validation_score": validation_result.details.get("validation_score", 0),
                "issues": [
                    {
                        "severity": issue.severity.value,
                        "category": issue.category,
                        "message": issue.message,
                        "expected": issue.expected,
                        "actual": issue.actual,
                        "recommendation": issue.recommendation,
                    }
                    for issue in validation_result.issues
                ],
                "metrics": validation_result.metrics,
            }

            # Log validation summary
            if validation_result.success:
                logger.info("✅ Post-migration validation PASSED")
                score = int(validation_result.details.get("validation_score", 0))
                logger.info(f"Validation score: {score}/100")
            else:
                logger.warning("⚠️ Post-migration validation found issues")
                score = int(validation_result.details.get("validation_score", 0))
                logger.warning(f"Validation score: {score}/100")

                # Log critical issues
                critical_issues = [issue for issue in validation_result.issues if issue.severity.value == "CRITICAL"]
                if critical_issues:
                    count = len(critical_issues)
                    logger.error(f"Found {count} critical validation issues:")
                    # Show first 3 critical issues
                    for issue in critical_issues[:3]:
                        logger.error(f"  - {issue.message}")

            state["current_step"] = "Post-migration validation completed"

            if not state["errors"]:
                self._store_meta_graph(state)

        except Exception as e:
            logger.error(f"Error during post-migration validation: {e}")
            state["errors"].append(f"Post-migration validation failed: {e}")
            state["validation_report"] = {
                "validation_performed": False,
                "reason": f"Validation error: {e}",
            }
            state["current_step"] = "Post-migration validation failed"

        return state

    def migrate(
        self,
        source_db_config: Dict[str, str],
        memgraph_config: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Execute the complete migration workflow."""
        logger.info("Starting SQL database to graph migration...")

        # Initialize state
        initial_state = MigrationState(
            source_db_config=source_db_config,
            memgraph_config=memgraph_config,
            database_structure={},
            graph_model=None,
            migration_queries=[],
            current_step="Starting migration",
            errors=[],
            completed_tables=[],
            total_tables=0,
            created_indexes=[],
            created_constraints=[],
            validation_report={},
            existing_meta_graph=None,
        )

        try:
            # Automatic mode compiles workflow without a checkpointer
            if self.modeling_mode == ModelingMode.AUTOMATIC:
                compiled_workflow = self.workflow.compile()
                final_state = compiled_workflow.invoke(initial_state)
            else:
                # Incremental mode enables a persistent checkpointer
                from langgraph.checkpoint.memory import MemorySaver

                memory = MemorySaver()
                compiled_workflow = self.workflow.compile(checkpointer=memory)

                # Provide required configuration for checkpointer
                config: RunnableConfig = {"configurable": {"thread_id": "migration_thread_1"}}
                final_state = compiled_workflow.invoke(
                    initial_state,
                    config=config,
                )

            # Cleanup connections
            if self.database_analyzer:
                self.database_analyzer.disconnect()
            if self.memgraph_client:
                self.memgraph_client.close()

            return {
                "success": len(final_state["errors"]) == 0,
                "completed_tables": final_state["completed_tables"],
                "total_tables": final_state["total_tables"],
                "errors": final_state["errors"],
                "final_step": final_state["current_step"],
                "validation_report": final_state.get("validation_report", {}),
            }

        except Exception as e:
            logger.error(f"Migration workflow failed: {e}")
            return {
                "success": False,
                "errors": [f"Workflow execution failed: {e}"],
                "completed_tables": [],
                "total_tables": 0,
                "final_step": "Failed",
                "validation_report": {},
            }
