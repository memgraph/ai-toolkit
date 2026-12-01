# structured2graph

A command-line tool that turns a SQL database (MySQL or PostgreSQL) into a graph model in Memgraph, and optionally copies the data. The default rules strategy needs no LLM; with the LLM strategy, an OpenAI, Anthropic or Gemini model designs the graph model instead.

## Overview

structured2graph:

- **Analyzes SQL database schemas** - Automatically discovers tables, relationships, and constraints
- **Designs a graph model** - With rules, or with an LLM, as nodes and relationships
- **Creates indexes and constraints** - Ensures performance and data integrity
- **Handles complex relationships** - Converts foreign keys to graph relationships
- **Incremental refinement** - Review each table, adjust the model
  immediately, then enter the interactive refinement loop once all tables
  are processed
- **Comprehensive validation** - Verifies migration results and data integrity

## Requirements

- **Python 3.10 or later.**
- **Memgraph MAGE**, started with `--schema-info-enabled=true`, since structured2graph reads `SHOW SCHEMA INFO`.
- **A Memgraph Enterprise license to copy data.** The copy runs inside Memgraph through the `cross_database` module (`migrate` before Memgraph 3.11), which needs an Enterprise license since Memgraph 3.13. [Mapping mode](#mapping-mode) copies nothing and needs no license.
- **Memgraph must reach the SQL database itself**, because the copy runs inside Memgraph. Set `SQL2MG_SOURCE_HOST` (and `SQL2MG_SOURCE_PORT`, if it differs) to the address Memgraph uses for it, such as a container name and its internal port on a shared Docker network. Without it, structured2graph rewrites a source host of `localhost` or `127.0.0.1` to `host.docker.internal`, which only works when Memgraph runs in Docker Desktop.
- **An LLM API key** only for the LLM strategy, incremental mode and plain-language mapping edits.

## Installation

```bash
pip install structured2graph
```

To work on the code, install it from this directory instead:

```bash
uv pip install -e .
```

## Quick Start

```bash
structured2graph
```

(From a source checkout, run `uv run structured2graph`.) It guides you through:

1. Environment setup and database connections
2. Graph modeling strategy selection
3. Automatic or incremental migration mode
4. Complete migration workflow with progress tracking

> **Incremental review:** The LLM now drafts the entire graph model in a single
> shot and then walks you through table-level changes detected since the last
> migration. You only need to approve (or tweak) the differences that matter.

You can also preconfigure the workflow using CLI flags or environment variables:

```bash
uv run structured2graph --mode incremental --strategy llm --meta-graph reset --log-level DEBUG
```

| Option                                 | Environment          | Description                                                   |
| -------------------------------------- | -------------------- | ------------------------------------------------------------- |
| `--mode {automatic,incremental}`       | `SQL2MG_MODE`        | Selects automatic or incremental modeling flow.               |
| `--strategy {deterministic,llm}`       | `SQL2MG_STRATEGY`    | Chooses deterministic or LLM-powered HyGM strategy.           |
| `--provider {openai,anthropic,gemini}` | `LLM_PROVIDER`       | Selects LLM provider (auto-detects if not specified).         |
| `--model MODEL_NAME`                   | `LLM_MODEL`          | Specifies LLM model name (uses provider default if not set).  |
| `--meta-graph {auto,skip,reset}`       | `SQL2MG_META_POLICY` | Controls how stored meta graph data is used (default `auto`). |
| `--log-level LEVEL`                    | `SQL2MG_LOG_LEVEL`   | Sets logging verbosity (`DEBUG`, `INFO`, etc.).               |
| `--mapping PATH`                       | —                    | Generate/edit a mapping JSON file instead of running migration.|
| `--connector NAME`                     | —                    | MemGQL connector name stamped on every mapping element.       |
| `--editor CMD`                         | `EDITOR`, `VISUAL`   | Editor for opening mapping files (e.g. `vim`, `code --wait`); `vi` if none is set. |

## Mapping Mode

Use `--mapping` to generate or edit a mapping file that describes how SQL tables and columns map to graph nodes and edges — without running an actual migration.

The file is a [MemGQL](https://memgraph.com/docs/memgraph-zero/memgql) graph body: one vertex per entity table and one edge per foreign key or join table, each backed by a `mappedTableSource`:

```json
{
  "vertices": [
    { "label": "Orders",
      "mappedTableSource": { "connector": "shop", "table": "orders", "metaFields": { "id": "id" } },
      "attributes": [ { "name": "id" }, { "name": "quantity" } ] }
  ],
  "edges": [
    { "label": "ORDERS_TO_CUSTOMERS", "from": "Orders", "to": "Customers",
      "mappedTableSource": { "connector": "shop", "table": "orders",
                             "metaFields": { "id": "id", "from": "id", "to": "customer_id" } } }
  ]
}
```

A foreign key edge reads the table that holds the key; a many-to-many edge reads the join table, with both foreign key columns as its composite `id`. Load the file into MemGQL once a connector to the same database is registered:

```gql
ADD CONNECTOR shop TYPE mysql URI 'mysql://user:password@host:3306/shop';
CREATE GRAPH shop FROM FILE '/output/mapping.json';
```

`--connector shop` stamps the connector name on every element; without it the mapping resolves when exactly one connector is registered. Mapping files written in the earlier `nodes` / `id_column` / `rel_type` format still open in the editor and are saved in the new format.

```bash
# Generate a new mapping from the source database
uv run structured2graph --mapping output/mapping.json

# Re-open an existing mapping for editing
uv run structured2graph --mapping output/mapping.json
```

When the mapping file does not exist, structured2graph connects to the source database, analyzes the schema, builds a graph model, writes the mapping JSON, and enters the interactive editor. When the file already exists, it is loaded directly into the editor.

Every time it writes the mapping JSON, structured2graph also writes the same graph model as [hygm](../../hygm/README.md) files beside it: for `output/mapping.json`, the model `output/mapping.model.yaml`, a mapping of it onto the source tables `output/mapping.mapping.yaml`, and `output/mapping.hygm-gaps.yaml`, which lists whatever in structured2graph's model the hygm files don't carry. Statistics (counts, filling factors, examples) stay in structured2graph.

### Interactive Mapping Editor

Inside the editor you can use slash commands or natural language:

```
Commands:
  /edit    - open the mapping JSON in $EDITOR or $VISUAL (vi by default)
  /save    - save changes and exit
  /cancel  - discard changes and exit

Or describe changes in natural language (sent to LLM), e.g.:
  Add a Person label node mapped from the people table
  Rename label Person to User
  Remove the KNOWS relationship
```

The LLM sees both the current and original model state, so requests like "go back to the original names" work correctly. An LLM provider is auto-detected from available API keys for natural language editing; `/edit` always works regardless.

### Docker Usage

Build and run with `Dockerfile.local` for local development:

```bash
docker build -f Dockerfile.local -t memgraph/structured2graph .
docker run -d --rm --net memgql-net --name structured2graph-dev \
  --env-file .env -v $(pwd)/output:/output \
  --entrypoint sleep memgraph/structured2graph infinity
docker exec -it structured2graph-dev uv run structured2graph --mapping /output/mapping.json
```

> **Note:** If your `.env` file quotes values (e.g. `ANTHROPIC_API_KEY="sk-..."`),
> structured2graph strips the surrounding quotes automatically so `docker run --env-file`
> works correctly.

## Configuration

Set up your environment variables in `.env`:

```bash
# Select source database (mysql or postgresql)
SOURCE_DB_TYPE=postgresql

# PostgreSQL Database (used when SOURCE_DB_TYPE=postgresql)
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DATABASE=pagila
POSTGRES_USER=username
POSTGRES_PASSWORD=password
POSTGRES_SCHEMA=public

# MySQL Database (used when SOURCE_DB_TYPE=mysql)
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=sakila
MYSQL_USER=username
MYSQL_PASSWORD=password

# Memgraph Database
MEMGRAPH_URL=bolt://localhost:7687
MEMGRAPH_USERNAME=                     # MEMGRAPH_USER also works
MEMGRAPH_PASSWORD=
MEMGRAPH_DATABASE=memgraph

# Host Memgraph uses to reach the source database during the copy
# (default: localhost becomes host.docker.internal)
# SQL2MG_SOURCE_HOST=postgres
# SQL2MG_SOURCE_PORT=5432

# LLM API Keys (for LLM-powered features - choose one or more)
OPENAI_API_KEY=your_openai_key         # For GPT models
# ANTHROPIC_API_KEY=your_anthropic_key # For Claude models
# GOOGLE_API_KEY=your_google_key       # For Gemini models

# LLM Provider Configuration (optional - auto-detects if not set)
# LLM_PROVIDER=openai                  # Options: openai, anthropic, gemini
# LLM_MODEL=gpt-4o-mini                # Specific model name

# Optional migration defaults (override CLI prompts)
SQL2MG_MODE=automatic
SQL2MG_STRATEGY=deterministic
SQL2MG_META_POLICY=auto
SQL2MG_LOG_LEVEL=INFO
```

When switching `SOURCE_DB_TYPE` remember to update the matching credential block and rerun `uv sync` so dependencies like `psycopg2-binary` are installed for PostgreSQL support.

Make sure that Memgraph is started with `--schema-info-enabled=true`, since structured2graph uses the schema information from Memgraph `SHOW SCHEMA INFO`.

## Multi-LLM Provider Support

structured2graph supports multiple LLM providers for the LLM strategy:

### Supported Providers

- **OpenAI** (GPT models) - Default: `gpt-4o`
- **Anthropic** (Claude models) - Default: `claude-sonnet-5`
- **Google** (Gemini models) - Default: `gemini-2.0-flash-exp`

### Usage Examples

```bash
# Auto-detect provider based on API keys
uv run structured2graph --strategy llm

# Use specific provider
uv run structured2graph --strategy llm --provider anthropic

# Use specific model
uv run structured2graph --strategy llm --provider openai --model gpt-4o

# All options together
uv run structured2graph --mode incremental --strategy llm --provider gemini --model gemini-1.5-flash
```

All providers support **structured outputs** for consistent graph model generation. The system automatically validates schemas using Pydantic models.

## Architecture

```
structured2graph/core/hygm/
├── hygm.py # Main orchestrator class
├── models/ # Data models and structures
│ ├── graph_models.py # Core graph representation
│ ├── llm_models.py # LLM-specific models
│ ├── operations.py # Interactive operations
│ └── sources.py # Source tracking
├── strategies/ # Modeling strategies
│ ├── base.py # Abstract interface
│ ├── deterministic.py # Rule-based modeling
│ └── llm.py # AI-powered modeling
└── validation/ # Model and post-migration validation
```
