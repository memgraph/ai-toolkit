"""
Environment and Database Configuration Utilities

This module handles environment variable validation, database connection
probing, and configuration setup for the SQL to graph migration agent.
"""

import logging
import os
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class MigrationEnvironmentError(Exception):
    """Custom exception for environment-related errors."""


class DataCopyUnavailableError(Exception):
    """Memgraph can't copy data from the source database (no cross_database module)."""


class DatabaseConnectionError(Exception):
    """Custom exception for database connection errors."""


SUPPORTED_DATABASES = {"mysql", "postgresql"}


def _strip_quotes_from_env() -> None:
    """Strip surrounding quotes from env vars.

    ``docker run --env-file`` does not strip quotes the way python-dotenv
    does, so values like ``"sk-ant-..."`` arrive with literal quote chars.
    """
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
    ):
        val = os.environ.get(key)
        if val and len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            os.environ[key] = val[1:-1]


def _find_dotenv() -> str | None:
    """Search well-known locations for a .env file.

    Returns the first path that exists, or None.  The search order is:
    1. Current working directory
    2. /app (Docker WORKDIR convention)
    3. The project directory above the package (dev checkout)
    """
    package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(os.getcwd(), ".env"),
        "/app/.env",
        os.path.join(os.path.dirname(package_dir), ".env"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def load_environment() -> None:
    """Load environment variables from .env file."""
    dotenv_path = _find_dotenv()
    if dotenv_path:
        logger.info("Loading .env from %s", dotenv_path)
        load_dotenv(dotenv_path)
    else:
        # Fall back to default find_dotenv() behaviour
        load_dotenv()
    _strip_quotes_from_env()


def get_source_db_type() -> str:
    """Return the configured source database type with validation."""
    db_type = os.getenv("SOURCE_DB_TYPE", "mysql").strip().lower()
    if db_type not in SUPPORTED_DATABASES:
        logger.warning(
            "Unsupported SOURCE_DB_TYPE '%s'; defaulting to MySQL",
            db_type,
        )
        return "mysql"
    return db_type


def get_required_environment_variables() -> dict[str, str]:
    """Get the required environment variables and their descriptions."""
    db_type = get_source_db_type()

    base_vars: dict[str, str] = {
        "SOURCE_DB_TYPE": "Source database type (mysql|postgresql)",
        "MEMGRAPH_URL": ("Memgraph connection URL (default: bolt://localhost:7687)"),
    }

    # Note: LLM API keys are optional, at least one needed for LLM strategy
    # - OPENAI_API_KEY: OpenAI (GPT models)
    # - ANTHROPIC_API_KEY: Anthropic (Claude models)
    # - GOOGLE_API_KEY: Google (Gemini models)

    if db_type == "postgresql":
        base_vars.update(
            {
                "POSTGRES_HOST": "PostgreSQL host (default: localhost)",
                "POSTGRES_PORT": "PostgreSQL port (default: 5432)",
                "POSTGRES_USER": "PostgreSQL user (default: postgres)",
                "POSTGRES_PASSWORD": "PostgreSQL database password",
                "POSTGRES_DATABASE": ("PostgreSQL database name (default: postgres)"),
                "POSTGRES_SCHEMA": "PostgreSQL schema (default: public)",
            }
        )
    else:
        base_vars.update(
            {
                "MYSQL_HOST": "MySQL host (default: host.docker.internal)",
                "MYSQL_PORT": "MySQL port (default: 3306)",
                "MYSQL_USER": "MySQL user (default: root)",
                "MYSQL_PASSWORD": "MySQL database password",
                "MYSQL_DATABASE": "MySQL database name (default: sakila)",
            }
        )

    return base_vars


def get_optional_environment_variables() -> dict[str, str]:
    """Get optional environment variables and their descriptions."""
    optional_vars = {
        "MEMGRAPH_USERNAME": "Memgraph username (default: empty; MEMGRAPH_USER also works)",
        "SQL2MG_SOURCE_HOST": "Host Memgraph uses to reach the source database (default: localhost becomes host.docker.internal)",
        "SQL2MG_SOURCE_PORT": "Port Memgraph uses to reach the source database (default: the source port)",
        "MEMGRAPH_PASSWORD": "Memgraph password (default: empty)",
        "MEMGRAPH_DATABASE": "Memgraph database name (default: memgraph)",
    }

    if get_source_db_type() == "postgresql":
        optional_vars.setdefault("POSTGRES_SCHEMA", "PostgreSQL schema (default: public)")

    return optional_vars


def validate_environment_variables() -> tuple[bool, list[str]]:
    """
    Validate required environment variables.

    Returns:
        Tuple of (is_valid, missing_variables)
    """
    missing_vars: list[str] = []
    get_required_environment_variables()

    db_type = get_source_db_type()

    # LLM API keys are no longer required - checked separately if using LLM strategy

    if db_type == "postgresql":
        if not os.getenv("POSTGRES_PASSWORD"):
            logger.warning("POSTGRES_PASSWORD missing; attempting passwordless connection")
    else:
        if not os.getenv("MYSQL_PASSWORD"):
            logger.warning("MYSQL_PASSWORD missing; attempting passwordless connection")

    return len(missing_vars) == 0, missing_vars


def get_source_db_config() -> dict[str, Any]:
    """Get source database configuration from environment variables."""
    db_type = get_source_db_type()

    if db_type == "postgresql":
        return {
            "database_type": "postgresql",
            "host": os.getenv("POSTGRES_HOST", "localhost"),
            "user": os.getenv("POSTGRES_USER", "postgres"),
            "password": os.getenv("POSTGRES_PASSWORD", ""),
            "database": os.getenv("POSTGRES_DATABASE", "postgres"),
            "port": int(os.getenv("POSTGRES_PORT", "5432")),
            "schema": os.getenv("POSTGRES_SCHEMA", "public"),
        }

    return {
        "database_type": "mysql",
        "host": os.getenv("MYSQL_HOST", "host.docker.internal"),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "database": os.getenv("MYSQL_DATABASE", "sakila"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
    }


def get_memgraph_config() -> dict[str, str]:
    """
    Get Memgraph configuration from environment variables.

    Returns:
        Dictionary with Memgraph connection parameters.
    """
    return {
        "url": os.getenv("MEMGRAPH_URL", "bolt://localhost:7687"),
        # MEMGRAPH_USER is what memgraph-toolbox and the other AI Toolkit packages read.
        "username": os.getenv("MEMGRAPH_USERNAME") or os.getenv("MEMGRAPH_USER", ""),
        "password": os.getenv("MEMGRAPH_PASSWORD", ""),
        "database": os.getenv("MEMGRAPH_DATABASE", "memgraph"),
    }


def probe_source_connection(source_db_config: dict[str, Any]) -> tuple[bool, str | None]:
    """Test source database connection using the configured analyzer."""
    try:
        from structured2graph.database.factory import DatabaseAnalyzerFactory

        config = source_db_config.copy()
        db_type = config.pop("database_type", "mysql")
        analyzer = DatabaseAnalyzerFactory.create_analyzer(db_type, **config)
        if analyzer.connect():
            analyzer.get_database_structure()
            analyzer.disconnect()
            return True, None
        return False, "Failed to establish connection"

    except ImportError as e:
        return False, f"Missing database dependencies: {e}"
    except Exception as e:  # pylint: disable=broad-except
        return False, f"Connection error: {e}"


def probe_memgraph_connection(memgraph_config: dict[str, str]) -> tuple[bool, str | None]:
    """
    Test Memgraph database connection.

    Args:
        memgraph_config: Memgraph connection configuration

    Returns:
        Tuple of (is_connected, error_message)
    """
    try:
        from memgraph_toolbox.api.memgraph import Memgraph

        client = Memgraph(
            url=str(memgraph_config.get("url", "bolt://localhost:7687")),
            username=str(memgraph_config.get("username", "")),
            password=str(memgraph_config.get("password", "")),
            database=str(memgraph_config.get("database", "memgraph")),
        )

        client.query("MATCH (n) RETURN count(n) as node_count LIMIT 1")
        client.close()
        return True, None

    except ImportError as e:
        return False, f"Missing Memgraph dependencies: {e}"
    except Exception as e:  # pylint: disable=broad-except
        return False, f"Connection error: {e}"


def check_data_copy_available(memgraph_config: dict[str, str], db_type: str) -> None:
    """
    Check that Memgraph can copy rows from the source database.

    The copy runs inside Memgraph through the ``cross_database`` module
    (``migrate`` before Memgraph 3.11), which needs a Memgraph Enterprise
    license since Memgraph 3.13. Without it every copy query fails.

    Raises:
        DataCopyUnavailableError: If the procedure for ``db_type`` isn't loaded
    """
    from memgraph_toolbox.api.memgraph import Memgraph

    client = Memgraph(
        url=str(memgraph_config.get("url", "bolt://localhost:7687")),
        username=str(memgraph_config.get("username", "")),
        password=str(memgraph_config.get("password", "")),
        database=str(memgraph_config.get("database", "memgraph")),
    )
    try:
        rows = client.query(
            "CALL mg.procedures() YIELD name WHERE name IN $names RETURN count(name) AS found",
            {"names": [f"cross_database.{db_type}", f"migrate.{db_type}"]},
        )
    finally:
        client.close()

    if not rows or not rows[0].get("found"):
        raise DataCopyUnavailableError(
            f"Memgraph has no cross_database.{db_type} procedure, so it can't copy data "
            "from the source database.\n"
            "Copying data needs Memgraph MAGE with a Memgraph Enterprise license "
            "(MEMGRAPH_ORGANIZATION_NAME and MEMGRAPH_ENTERPRISE_LICENSE).\n"
            "To query the SQL tables as a graph without copying, run with --mapping "
            "and load the file into MemGQL; that needs no license."
        )


def validate_llm_providers() -> tuple[bool, list[str], list[str]]:
    """
    Validate LLM provider API keys by making test requests.

    Returns:
        Tuple of (has_valid_provider, valid_providers, error_messages)
    """
    valid_providers = []
    errors = []

    # Check OpenAI
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
            llm.invoke("Test")
            valid_providers.append("OpenAI")
        except ImportError:
            errors.append("OpenAI: Missing dependencies (langchain-openai)")
        except Exception as e:  # pylint: disable=broad-except
            errors.append(f"OpenAI: {e}")

    # Check Anthropic
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        try:
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-sonnet-5"))
            llm.invoke("Test")
            valid_providers.append("Anthropic")
        except ImportError:
            errors.append("Anthropic: Missing dependencies (langchain-anthropic)")
        except Exception as e:  # pylint: disable=broad-except
            errors.append(f"Anthropic: {e}")

    # Check Google (Gemini)
    google_key = os.getenv("GOOGLE_API_KEY")
    if google_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash-exp",
                temperature=0.1,
                google_api_key=google_key,
            )
            llm.invoke("Test")
            valid_providers.append("Gemini")
        except ImportError:
            errors.append("Gemini: Missing dependencies (langchain-google-genai)")
        except Exception as e:  # pylint: disable=broad-except
            errors.append(f"Gemini: {e}")

    has_valid = len(valid_providers) > 0
    return has_valid, valid_providers, errors


def setup_and_validate_environment() -> tuple[dict[str, Any], dict[str, str]]:
    """
    Complete environment setup and validation.

    Returns:
        Tuple of (source_db_config, memgraph_config)

    Raises:
        MigrationEnvironmentError: If environment validation fails
        DatabaseConnectionError: If database connections fail
    """
    load_environment()

    is_valid, missing_vars = validate_environment_variables()
    if not is_valid:
        error_msg = "Missing required environment variables:\n"
        for var in missing_vars:
            error_msg += f"  - {var}\n"
        error_msg += "\nPlease check your .env file and ensure all required variables are set"
        raise MigrationEnvironmentError(error_msg)

    source_db_config = get_source_db_config()
    memgraph_config = get_memgraph_config()

    logger.info("Environment variables loaded successfully")
    return source_db_config, memgraph_config


def probe_all_connections(source_db_config: dict[str, Any], memgraph_config: dict[str, str]) -> None:
    """
    Probe all database connections and validate API keys.

    Args:
        source_db_config: Source database connection configuration
        memgraph_config: Memgraph connection configuration

    Raises:
        DatabaseConnectionError: If any connection fails
    """
    errors: list[str] = []

    logger.info("Validating LLM provider API keys...")
    has_valid, valid_providers, llm_errors = validate_llm_providers()
    if has_valid:
        logger.info("✅ Valid LLM providers: %s", ", ".join(valid_providers))
    else:
        logger.warning("⚠️  No valid LLM providers found")

    for error in llm_errors:
        logger.warning("  %s", error)

    db_type = source_db_config.get("database_type", "mysql")
    logger.info("Testing %s connection...", db_type.capitalize())
    source_connected, source_error = probe_source_connection(source_db_config)
    if not source_connected:
        errors.append(f"{db_type}: {source_error}")
    else:
        logger.info(
            "✅ %s connection successful to %s@%s",
            db_type.capitalize(),
            source_db_config.get("database"),
            source_db_config.get("host"),
        )

    logger.info("Testing Memgraph connection...")
    memgraph_connected, memgraph_error = probe_memgraph_connection(memgraph_config)
    if not memgraph_connected:
        errors.append(f"Memgraph: {memgraph_error}")
    else:
        logger.info(
            "✅ Memgraph connection successful to %s",
            memgraph_config["url"],
        )

    if errors:
        error_msg = "Database connection failures:\n"
        for error in errors:
            error_msg += f"  - {error}\n"
        raise DatabaseConnectionError(error_msg)


def print_environment_help() -> None:
    """Print helpful environment setup information."""
    print("❌ Setup Error: Missing required environment variables")
    print("\nPlease ensure you have:")
    print("1. Created a .env file (copy from .env.example)")
    print("2. Set your OPENAI_API_KEY")
    print("3. Set SOURCE_DB_TYPE to mysql or postgresql")
    print("4. Provide the credentials for the selected source database")
    print("\nExample .env file:")
    print("OPENAI_API_KEY=your_openai_key_here")
    print("SOURCE_DB_TYPE=postgresql")
    print("POSTGRES_PASSWORD=your_postgres_password")
    print("POSTGRES_HOST=localhost")
    print("POSTGRES_USER=postgres")
    print("POSTGRES_DATABASE=your_database")
    print("MEMGRAPH_URL=bolt://localhost:7687")

    print("\nRequired environment variables:")
    for var, desc in get_required_environment_variables().items():
        print(f"  - {var}: {desc}")

    print("\nOptional environment variables:")
    for var, desc in get_optional_environment_variables().items():
        print(f"  - {var}: {desc}")


def print_troubleshooting_help() -> None:
    """Print troubleshooting information."""
    print("\nTroubleshooting steps:")
    print("1. Check your .env file exists and contains required variables")
    print("2. Verify your OpenAI API key is valid")
    print("3. Test the source database connection with dedicated probe scripts")
    print("4. Ensure Memgraph is running on the specified URL")
    print("5. Check network connectivity between services")
