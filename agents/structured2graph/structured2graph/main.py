#!/usr/bin/env python3
# flake8: noqa — legacy entry point, not yet lint-clean; see AGENTS.md.
"""
SQL Database to Graph Migration Agent - Main Entry Point

This is the main entry point for the SQL database to graph migration agent.
Run with: structured2graph
"""

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
from typing import Dict, Any, Optional
from pathlib import Path


from structured2graph.utils import (  # noqa: E402
    MigrationEnvironmentError,
    DatabaseConnectionError,
    DataCopyUnavailableError,
    check_data_copy_available,
    setup_and_validate_environment,
    validate_llm_providers,
    probe_all_connections,
    probe_source_connection,
    print_environment_help,
    print_troubleshooting_help,
)
from structured2graph.utils.environment import load_environment  # noqa: E402
from structured2graph.core import SQLToMemgraphAgent  # noqa: E402
from structured2graph.core.hygm import GraphModelingStrategy, ModelingMode  # noqa: E402
from structured2graph.core.hygm_export import write_hygm_files  # noqa: E402
from structured2graph.core.memgql_mapping import (  # noqa: E402
    graph_model_to_mapping,
    mapping_connector,
    mapping_to_graph_model,
    print_mapping_summary,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

MODE_CHOICES = {
    "automatic": ModelingMode.AUTOMATIC,
    "incremental": ModelingMode.INCREMENTAL,
}

STRATEGY_CHOICES = {
    "deterministic": GraphModelingStrategy.DETERMINISTIC,
    "llm": GraphModelingStrategy.LLM_POWERED,
    "llm_powered": GraphModelingStrategy.LLM_POWERED,
}

META_GRAPH_POLICIES = {"auto", "skip", "reset"}

LOG_LEVEL_CHOICES = ["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"]

PROVIDER_CHOICES = ["openai", "anthropic", "gemini"]


def _lower_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value.lower() if value else None


def _upper_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value.upper() if value else None


def parse_cli_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the migration agent."""

    env_mode = _lower_env("SQL2MG_MODE")
    env_strategy = _lower_env("SQL2MG_STRATEGY")
    env_meta_policy = _lower_env("SQL2MG_META_POLICY")
    env_log_level = _upper_env("SQL2MG_LOG_LEVEL")
    env_provider = _lower_env("LLM_PROVIDER")
    env_model = os.getenv("LLM_MODEL")

    parser = argparse.ArgumentParser(
        description="SQL database to graph migration agent",
    )

    parser.add_argument(
        "--mode",
        choices=sorted(MODE_CHOICES.keys()),
        default=env_mode,
        type=str.lower,
        help="Graph modeling mode (automatic|incremental). Overrides SQL2MG_MODE.",
    )

    parser.add_argument(
        "--strategy",
        choices=["deterministic", "llm"],
        default=env_strategy,
        type=str.lower,
        help="Graph modeling strategy (deterministic|llm). Overrides SQL2MG_STRATEGY.",
    )

    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=env_provider,
        type=str.lower,
        help=("LLM provider (openai|anthropic|gemini). Overrides LLM_PROVIDER. Auto-detects if not specified."),
    )

    parser.add_argument(
        "--model",
        default=env_model,
        help=("LLM model name. Overrides LLM_MODEL. Uses provider default if not specified."),
    )

    parser.add_argument(
        "--meta-graph",
        choices=sorted(META_GRAPH_POLICIES),
        default=env_meta_policy,
        type=str.lower,
        help=(
            "Meta graph policy: auto (default), skip stored metadata, or reset to "
            "ignore previous migrations. Overrides SQL2MG_META_POLICY."
        ),
    )

    parser.add_argument(
        "--log-level",
        choices=LOG_LEVEL_CHOICES,
        default=env_log_level,
        type=str.upper,
        help="Logging level for the agent. Overrides SQL2MG_LOG_LEVEL.",
    )

    parser.add_argument(
        "--mapping",
        default=None,
        metavar="PATH",
        help=(
            "Generate a mapping JSON file instead of running the migration. "
            "The file is a MemGQL graph body (vertices/edges over the SQL "
            "tables), loadable with CREATE GRAPH <name> FROM FILE '<path>'."
        ),
    )

    parser.add_argument(
        "--connector",
        default=None,
        metavar="NAME",
        help=(
            "MemGQL connector name stamped on every element of the mapping. "
            "Without it the mapping resolves when exactly one connector is registered."
        ),
    )

    parser.add_argument(
        "--editor",
        default=None,
        metavar="CMD",
        help=(
            "Editor command for opening mapping files "
            "(e.g. nano, vim, 'code --wait'). "
            "Overrides EDITOR / VISUAL env vars."
        ),
    )

    return parser.parse_args(argv)


def _configure_log_level(level_name: Optional[str]) -> None:
    """Configure global logging level if provided."""

    if not level_name:
        return

    numeric_level = getattr(logging, level_name.upper(), None)
    if not isinstance(numeric_level, int):
        logger.warning("Unknown log level '%s'; falling back to INFO", level_name)
        numeric_level = logging.INFO

    logging.getLogger().setLevel(numeric_level)
    for handler in logging.getLogger().handlers:
        handler.setLevel(numeric_level)
    logger.setLevel(numeric_level)


def _resolve_mode(cli_mode: Optional[str]) -> Optional[ModelingMode]:
    if not cli_mode:
        return None
    resolved = MODE_CHOICES.get(cli_mode)
    if not resolved:
        logger.warning("Unrecognised mode '%s'; falling back to prompt", cli_mode)
    return resolved


def _resolve_strategy(cli_strategy: Optional[str]) -> Optional[GraphModelingStrategy]:
    if not cli_strategy:
        return None
    resolved = STRATEGY_CHOICES.get(cli_strategy)
    if not resolved:
        logger.warning(
            "Unrecognised strategy '%s'; falling back to prompt",
            cli_strategy,
        )
    return resolved


def print_banner() -> None:
    """Print application banner."""
    print("=" * 60)
    print("🚀 SQL Database to Graph Migration Agent")
    print("=" * 60)
    print("Intelligent database migration with LLM-powered analysis")
    print()


def get_graph_modeling_mode() -> ModelingMode:
    """
    Get user choice for graph modeling mode.

    Returns:
        ModelingMode: Selected modeling mode
    """
    print("Graph modeling mode:")
    print()
    print("  1. Automatic     - Generate graph model without prompts")
    print()
    print("  2. Incremental   - Review each table with end-of-session refinement")
    print()

    while True:
        try:
            choice = input("Select mode (1-2) or press Enter for automatic: ").strip()
            if not choice:
                return ModelingMode.AUTOMATIC  # Default to automatic

            if choice == "1":
                return ModelingMode.AUTOMATIC
            elif choice == "2":
                return ModelingMode.INCREMENTAL
            else:
                print("Invalid choice. Please select 1-2.")
        except ValueError:
            print("Invalid input. Please enter 1-2.")


def get_graph_modeling_strategy() -> GraphModelingStrategy:
    """
    Get user choice for graph modeling strategy.

    Returns:
        GraphModelingStrategy: Selected strategy
    """
    print("Graph modeling strategy:")
    print()
    print("  1. Deterministic - Rule-based graph model creation ")
    print()
    print("  2. AI - LLM-based graph model creation (full HyGM capabilities)")
    print()
    print()

    while True:
        try:
            choice = input("Select strategy (1-2) or press Enter for deterministic: ").strip()
            if not choice:
                return GraphModelingStrategy.DETERMINISTIC  # Default

            if choice == "1":
                return GraphModelingStrategy.DETERMINISTIC
            elif choice == "2":
                return GraphModelingStrategy.LLM_POWERED
            else:
                print("Invalid choice. Please select 1-2.")
        except ValueError:
            print("Invalid input. Please enter 1-2.")


def run_migration(
    source_db_config: Dict[str, Any],
    memgraph_config: Dict[str, Any],
    modeling_mode: ModelingMode,
    graph_modeling_strategy: GraphModelingStrategy,
    meta_graph_policy: str,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> tuple[Dict[str, Any], SQLToMemgraphAgent]:
    """
    Run the migration with the specified configuration.

    Args:
        source_db_config: Source database connection configuration
        memgraph_config: Memgraph connection configuration
        modeling_mode: Graph modeling mode (automatic or incremental)
        graph_modeling_strategy: Strategy for graph model creation
        meta_graph_policy: Meta graph handling policy (auto|skip|reset)
        llm_provider: LLM provider (openai|anthropic|gemini)
        llm_model: Specific LLM model name

    Returns:
        Tuple of (migration result dictionary, agent instance)
    """
    print("🔧 Creating migration agent...")

    if modeling_mode == ModelingMode.INCREMENTAL:
        mode_name = "incremental"
    else:
        mode_name = "automatic"
    strategy_name = graph_modeling_strategy.value
    print(f"🎯 Graph modeling: {mode_name} with {strategy_name} strategy")

    if llm_provider:
        print(f"🤖 LLM Provider: {llm_provider}")
    if llm_model:
        print(f"🎯 Model: {llm_model}")
    print()

    # Create agent with graph modeling settings
    agent = SQLToMemgraphAgent(
        modeling_mode=modeling_mode,
        graph_modeling_strategy=graph_modeling_strategy,
        meta_graph_policy=meta_graph_policy,
        llm_provider=llm_provider,
        llm_model=llm_model,
    )

    print("🚀 Starting migration workflow...")
    print("This will:")
    print("  1. 🔍 Analyze source database schema")
    print("  2. 🎯 Generate graph model with HyGM")
    print("  3. 📝 Create indexes and constraints")
    print("  4. ⚙️  Generate migration queries")
    print("  5. 🔄 Execute migration to Memgraph")
    print("  6. ✅ Verify the migration results")
    print()

    # Handle incremental vs automatic mode
    if modeling_mode == ModelingMode.INCREMENTAL:
        print("🔄 Incremental mode: Review LLM-generated graph changes table by table")
        print("   then approve or tweak differences before refining the model")
        print()

    # Run the migration with the user's chosen settings
    result = agent.migrate(source_db_config, memgraph_config)
    return result, agent


def migration_failed(result: Dict[str, Any]) -> bool:
    """
    A migration fails when a step or a query failed.

    Validation issues alone don't fail it: the validator compares schemas, so
    it also reports a property or relationship whose source column is NULL in
    every row, which is a correct migration.
    """
    return not result.get("success", False)


def print_migration_results(result: Dict[str, Any]) -> None:
    """
    Print formatted migration results.

    Args:
        result: Migration result dictionary
    """
    print("\n" + "=" * 60)
    print("📊 MIGRATION RESULTS")
    print("=" * 60)

    if result.get("success", False):
        print("✅ Migration completed successfully!")
    else:
        print("❌ Migration encountered errors")

    # Print error details
    if result.get("errors"):
        print(f"\n🚨 Errors ({len(result['errors'])}):")
        for i, error in enumerate(result["errors"], 1):
            print(f"  {i}. {error}")

    # Print completion stats
    completed = len(result.get("completed_tables", []))
    total = result.get("total_tables", 0)
    print(f"\n📋 Tables processed: {completed}/{total}")

    # Print post-migration validation results
    validation_report = result.get("validation_report")
    if validation_report:
        print("\n✅ Post-migration Validation:")
        if validation_report.get("success"):
            print("  🎯 Status: PASSED")
        else:
            print("  ⚠️  Status: Issues found")

        # Display validation score and metrics if available
        validation_score = validation_report.get("validation_score", 0)
        print(f"  📊 Validation Score: {int(validation_score)}/100")

        metrics = validation_report.get("metrics")
        if metrics:
            print(f"  📁 Tables: {metrics.tables_covered}/{metrics.tables_total}")
            print(f"  🏷️  Properties: {metrics.properties_covered}/{metrics.properties_total}")
            print(f"  🔗 Relationships: {metrics.relationships_covered}/{metrics.relationships_total}")
            print(f"  📇 Indexes: {metrics.indexes_covered}/{metrics.indexes_total}")
            print(f"  🔒 Constraints: {metrics.constraints_covered}/{metrics.constraints_total}")

        # Show validation issues summary
        issues = validation_report.get("issues", [])
        if issues:
            critical_count = sum(1 for issue in issues if issue.get("severity") == "CRITICAL")
            warning_count = sum(1 for issue in issues if issue.get("severity") == "WARNING")
            info_count = sum(1 for issue in issues if issue.get("severity") == "INFO")

            print(f"  🚨 Issues: {critical_count} critical, {warning_count} warnings, {info_count} info")

            # Show top critical issues
            critical_issues = [issue for issue in issues if issue.get("severity") == "CRITICAL"]
            if critical_issues:
                print("  📋 Top Critical Issues:")
                for issue in critical_issues[:3]:
                    print(f"    - {issue.get('message', 'Unknown issue')}")
        else:
            print("  ✅ No validation issues found")

    # Print schema analysis details
    if result.get("database_structure"):
        structure = result["database_structure"]
        print("\n🔍 Schema Analysis:")
        print(f"  📁 Entity tables: {len(structure.get('entity_tables', {}))}")
        print(f"  🔗 Join tables: {len(structure.get('join_tables', {}))}")
        print(f"  👁️  Views (excluded): {len(structure.get('views', {}))}")
        print(f"  🔄 Relationships: {len(structure.get('relationships', []))}")

        # Show index/constraint creation results
        if result.get("created_indexes") is not None:
            index_count = len(result.get("created_indexes", []))
            constraint_count = len(result.get("created_constraints", []))
            print(f"  📇 Created indexes: {index_count}")
            print(f"  🔒 Created constraints: {constraint_count}")

        # Show excluded views
        if structure.get("views"):
            print("\n👁️  Excluded view tables:")
            for table_name, table_info in structure["views"].items():
                row_count = table_info.get("row_count", 0)
                print(f"    - {table_name}: {row_count} rows")

        # Show detected join tables
        if structure.get("join_tables"):
            print("\n🔗 Detected join tables:")
            for table_name, table_info in structure["join_tables"].items():
                fk_count = len(table_info.get("foreign_keys", []))
                row_count = table_info.get("row_count", 0)
                print(f"    - {table_name}: {fk_count} FKs, {row_count} rows")

        # Show relationship breakdown
        relationships_by_type = {}
        for rel in structure.get("relationships", []):
            rel_type = rel["type"]
            if rel_type not in relationships_by_type:
                relationships_by_type[rel_type] = []
            relationships_by_type[rel_type].append(rel)

        if relationships_by_type:
            print("\n🔄 Relationship breakdown:")
            for rel_type, rels in relationships_by_type.items():
                print(f"    - {rel_type}: {len(rels)} relationships")

    print(f"\n🏁 Final status: {result.get('final_step', 'Unknown')}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Editor integration
# ---------------------------------------------------------------------------

# Module-level override, set from --editor CLI flag.
_editor_override: Optional[str] = None


def _resolve_editor() -> str:
    """Return the editor command: --editor flag > $EDITOR > $VISUAL > vi."""
    return _editor_override or os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"


def _open_in_editor(file_path: str) -> bool:
    """Open *file_path* in the user's editor. Returns True on success."""
    editor = _resolve_editor()
    try:
        subprocess.run(shlex.split(editor) + [file_path], check=True)
        return True
    except FileNotFoundError:
        print(f"Editor not found: {editor}")
        print("Set EDITOR or VISUAL, or pass --editor (e.g. --editor nano)")
        return False
    except subprocess.CalledProcessError:
        return False


def _prompt_open_editor(file_path: str) -> None:
    """Ask the user whether to open the mapping file in an editor."""
    editor = _resolve_editor()
    try:
        answer = input(f"Open mapping in editor ({editor})? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if answer in ("y", "yes"):
        _open_in_editor(file_path)


def _edit_mapping_in_editor(mapping: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Write mapping to a temp file, open in $EDITOR, return parsed result or None."""
    editor = _resolve_editor()
    content = json.dumps(mapping, indent=2)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        delete=False,
        prefix="s2g_mapping_",
    ) as f:
        f.write(content)
        if not content.endswith("\n"):
            f.write("\n")
        tmp_path = f.name
    try:
        try:
            subprocess.run(shlex.split(editor) + [tmp_path], check=True)
        except FileNotFoundError:
            print(f"Editor not found: {editor}")
            print("Set EDITOR or VISUAL, or pass --editor (e.g. --editor nano)")
            return None
        except subprocess.CalledProcessError:
            return None
        with open(tmp_path, "r") as f:
            edited = f.read().strip()
        if not edited:
            print("Empty file; keeping previous mapping.")
            return None
        try:
            return json.loads(edited)
        except json.JSONDecodeError as exc:
            print(f"Invalid JSON: {exc}")
            print("Keeping previous mapping.")
            return None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _detect_llm() -> Any:
    """Try to create an LLM client from available API keys. Returns None on failure."""
    try:
        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o"), temperature=0.1)
        if os.getenv("ANTHROPIC_API_KEY"):
            from langchain_anthropic import ChatAnthropic

            # Current Claude models reject `temperature`; steer via prompting instead.
            return ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-sonnet-5"))
        if os.getenv("GOOGLE_API_KEY"):
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=os.getenv("LLM_MODEL", "gemini-2.0-flash-exp"),
                temperature=0.1,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
            )
    except Exception:
        pass
    return None


def edit_mapping_interactive(
    mapping: Dict[str, Any],
    llm: Any,
    mapping_path: str,
    connector: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Interactive loop: let the user edit a mapping via natural language.

    Uses HyGM's operation parsing and application under the hood. Returns
    None (rather than a real mapping dict) to signal that the caller should
    discard the mapping and regenerate it from the source database.
    """
    from structured2graph.core.hygm import HyGM, GraphModelingStrategy, ModelingMode

    # Auto-detect LLM if not provided (e.g. deterministic strategy)
    if not llm:
        llm = _detect_llm()

    graph_model = mapping_to_graph_model(mapping)

    # Create a HyGM instance just for the NL parsing / operation machinery
    modeler = None
    if llm:
        modeler = HyGM(
            llm=llm,
            mode=ModelingMode.AUTOMATIC,
            strategy=GraphModelingStrategy.LLM_POWERED,
        )

    # Snapshot the original state so the LLM can revert on request
    original_context = modeler._get_model_context_for_llm(graph_model) if modeler else None

    def _print_editor_banner():
        editor = _resolve_editor()
        print("=" * 60)
        print("INTERACTIVE MAPPING EDITOR")
        print("=" * 60)
        print("\nCommands:")
        print("  /edit    - open mapping in " + editor)
        print("  /save    - save and exit")
        print("  /cancel  - discard changes and exit")
        print("  /reset   - discard mapping and regenerate from scratch")
        print("\nOr describe changes in natural language (sent to LLM), e.g.:")
        print("  Add a Person label node mapped from the people table")
        print("  Rename label Person to User")
        print("  Remove the KNOWS relationship\n")

    _print_editor_banner()

    while True:
        try:
            user_input = input("edit> ").strip()

            if not user_input:
                continue

            # Slash commands — never touch the LLM
            if user_input.startswith("/"):
                cmd = user_input[1:].lower()
                if cmd == "save":
                    break
                elif cmd == "cancel":
                    return mapping
                elif cmd == "edit":
                    edited = _edit_mapping_in_editor(mapping)
                    if edited is not None:
                        mapping = edited
                        graph_model = mapping_to_graph_model(mapping)
                        print("Mapping updated from editor.")
                        print_mapping_summary(mapping)
                    _print_editor_banner()
                elif cmd == "reset":
                    return None
                else:
                    print(f"Unknown command: {user_input}")
                continue

            # Natural language — requires LLM
            if not modeler:
                print("LLM is required for natural language editing. Type /edit to open in an editor.")
                continue

            print("Processing...")
            operations = modeler._parse_natural_language_to_operations(
                user_input, graph_model, original_context=original_context
            )

            if operations and operations.operations:
                graph_model = modeler._apply_operations_to_model(graph_model, operations)
                mapping = graph_model_to_mapping(graph_model, connector or mapping_connector(mapping))
                print(f"Applied: {operations.reasoning}")
                print_mapping_summary(mapping)
                _print_editor_banner()
            else:
                print("Could not parse that instruction. Please try again.")

        except (EOFError, KeyboardInterrupt):
            return mapping

    # Write updated mapping
    output = Path(mapping_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    print(f"📄 Mapping saved to {output}")
    _write_hygm_beside(graph_model, output)
    return mapping


def _write_hygm_beside(graph_model: Any, output: Path) -> None:
    """Write the graph model as hygm model, mapping and gaps files beside the mapping at `output`.

    The hygm files are an extra output: a failure to write them is reported
    and never stops the mapping flow.
    """
    try:
        files = write_hygm_files(graph_model, output)
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Could not write the hygm model and mapping beside %s: %s", output, e)
        return
    print(f"📄 hygm model and mapping written to {files.model} and {files.mapping} (gaps: {files.gaps})")


def _generate_fresh_mapping(
    agent: SQLToMemgraphAgent,
    source_db_config: Dict[str, Any],
    connector: Optional[str] = None,
) -> tuple[Dict[str, Any], Any]:
    """Analyse the source database and return a new mapping dict and the graph model it renders."""
    from structured2graph.database.factory import DatabaseAnalyzerFactory
    from structured2graph.core.hygm import HyGM

    print("🔍 Analyzing source database schema...")
    config = source_db_config.copy()
    db_type = config.pop("database_type", "mysql")
    analyzer = DatabaseAnalyzerFactory.create_analyzer(database_type=db_type, **config)
    if not analyzer.connect():
        raise DatabaseConnectionError("Failed to connect to source database")

    db_structure = analyzer.get_database_structure()
    hygm_data = db_structure.to_hygm_format()
    analyzer.disconnect()
    print(f"  Found {len(hygm_data.get('entity_tables', {}))} entity tables")

    print("🎯 Creating graph model...")
    graph_modeler = HyGM(
        llm=agent.llm,
        mode=agent.modeling_mode,
        strategy=agent.graph_modeling_strategy,
    )
    graph_model = graph_modeler.create_graph_model(
        hygm_data,
        domain_context="Database migration to graph database",
    )
    print(f"  {len(graph_model.nodes)} node types, {len(graph_model.edges)} relationship types")

    return graph_model_to_mapping(graph_model, connector), graph_model


def generate_mapping(
    agent: SQLToMemgraphAgent,
    source_db_config: Dict[str, Any],
    mapping_path: str,
    connector: Optional[str] = None,
) -> None:
    """
    Generate or edit a mapping file.

    If the file already exists it is loaded and the user enters an interactive
    editing session. Otherwise the source database is analysed and a new
    mapping is created from scratch. The user can type /reset at any point
    to discard the mapping and regenerate from the source database.
    """
    output = Path(mapping_path)

    if output.exists():
        with open(output, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        print(f"📄 Loaded existing mapping from {output}")
        if "nodes" in mapping and "vertices" not in mapping:
            mapping = graph_model_to_mapping(mapping_to_graph_model(mapping), connector)
            print("   Converted from the legacy sql2graph format; /save writes the MemGQL format.")
    else:
        mapping, graph_model = _generate_fresh_mapping(agent, source_db_config, connector)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2)
        print(f"\n📄 Mapping file written to {output}")
        _write_hygm_beside(graph_model, output)

    print_mapping_summary(mapping)

    while True:
        result = edit_mapping_interactive(mapping, agent.llm, mapping_path, connector)
        if result is not None:
            break
        print("\n🔄 Resetting mapping — regenerating from source database...\n")
        mapping, graph_model = _generate_fresh_mapping(agent, source_db_config, connector)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2)
        print(f"\n📄 Mapping file written to {output}")
        _write_hygm_beside(graph_model, output)
        print_mapping_summary(mapping)


def main(argv: Optional[list[str]] = None) -> None:
    """Main entry point for the migration agent."""
    global _editor_override
    # Load .env first: the CLI defaults read SQL2MG_* from the environment.
    load_environment()
    args = parse_cli_args(argv)
    _editor_override = args.editor

    # Validate provider early (--provider is constrained by argparse, but
    # LLM_PROVIDER env var is not).
    if args.provider and args.provider not in PROVIDER_CHOICES:
        print(f"❌ Unknown LLM provider: '{args.provider}'. Supported providers: {', '.join(PROVIDER_CHOICES)}")
        sys.exit(1)

    _configure_log_level(args.log_level)

    print_banner()

    try:
        # Setup and validate environment
        print("🔧 Setting up environment...")
        source_db_config, memgraph_config = setup_and_validate_environment()

        # Validate LLM providers early (applies to all paths)
        has_valid, valid_providers, llm_errors = validate_llm_providers()
        if has_valid:
            print(f"✅ LLM providers: {', '.join(valid_providers)}")
        else:
            print("⚠️  No valid LLM providers found")
            for err in llm_errors:
                print(f"  {err}")

        print("✅ Environment validation completed")
        print()

        if args.mapping:
            mapping_file = Path(args.mapping)

            if mapping_file.exists():
                # Edit existing mapping — only LLM needed, no DB connection
                print("📄 Existing mapping found — entering edit mode")
                agent = SQLToMemgraphAgent(
                    modeling_mode=ModelingMode.AUTOMATIC,
                    graph_modeling_strategy=GraphModelingStrategy.LLM_POWERED,
                    meta_graph_policy="skip",
                    llm_provider=args.provider,
                    llm_model=args.model,
                )
                generate_mapping(agent, source_db_config, args.mapping, args.connector)
            else:
                # Generate new mapping — needs source DB
                db_type = source_db_config.get("database_type", "mysql")
                db_name = source_db_config.get("database", "")
                db_host = source_db_config.get("host", "")
                print(f"🔌 Connecting to {db_type} database {db_name}@{db_host}...")
                source_ok, source_err = probe_source_connection(source_db_config)
                if not source_ok:
                    raise DatabaseConnectionError(f"Source database connection failed: {source_err}")
                print(f"✅ Connected to {db_type} — ready for modeling")
                print()

                # Get user preferences
                graph_mode = _resolve_mode(args.mode) or get_graph_modeling_mode()
                graph_strategy = _resolve_strategy(args.strategy) or get_graph_modeling_strategy()

                meta_graph_policy = (args.meta_graph or "auto").lower()
                if meta_graph_policy not in META_GRAPH_POLICIES:
                    logger.warning(
                        "Unrecognised meta graph policy '%s'; defaulting to auto",
                        meta_graph_policy,
                    )
                    meta_graph_policy = "auto"

                print("📄 Mapping mode: generating mapping file (no migration)...")
                print()
                agent = SQLToMemgraphAgent(
                    modeling_mode=graph_mode,
                    graph_modeling_strategy=graph_strategy,
                    meta_graph_policy=meta_graph_policy,
                    llm_provider=args.provider,
                    llm_model=args.model,
                )
                generate_mapping(agent, source_db_config, args.mapping, args.connector)
        else:
            # Full migration (original flow)
            # Probe database connections
            print("🔌 Testing database connections...")
            probe_all_connections(source_db_config, memgraph_config)
            check_data_copy_available(memgraph_config, source_db_config.get("database_type", "mysql"))
            print("✅ All connections verified")
            print()

            # Get user preferences
            graph_mode = _resolve_mode(args.mode) or get_graph_modeling_mode()
            graph_strategy = _resolve_strategy(args.strategy) or get_graph_modeling_strategy()

            meta_graph_policy = (args.meta_graph or "auto").lower()
            if meta_graph_policy not in META_GRAPH_POLICIES:
                logger.warning(
                    "Unrecognised meta graph policy '%s'; defaulting to auto",
                    meta_graph_policy,
                )
                meta_graph_policy = "auto"

            # Run migration
            result, agent = run_migration(
                source_db_config,
                memgraph_config,
                graph_mode,
                graph_strategy,
                meta_graph_policy,
                llm_provider=args.provider,
                llm_model=args.model,
            )

            # Display results
            print_migration_results(result)
            if migration_failed(result):
                sys.exit(1)

    except MigrationEnvironmentError as e:
        print("\n❌ Environment Setup Error:")
        print(str(e))
        print_environment_help()
        sys.exit(1)

    except DataCopyUnavailableError as e:
        print("\n❌ Memgraph can't copy the data:")
        print(str(e))
        sys.exit(1)

    except DatabaseConnectionError as e:
        print("\n❌ Database Connection Error:")
        print(str(e))
        print_troubleshooting_help()
        sys.exit(1)

    except KeyboardInterrupt:
        print("\n\n⚠️  Migration cancelled by user")
        sys.exit(0)

    except Exception as e:  # pylint: disable=broad-except
        print(f"\n❌ Unexpected Error: {e}")
        logger.error("Unexpected error in main: %s", e, exc_info=True)
        print_troubleshooting_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
