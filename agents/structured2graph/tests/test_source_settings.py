"""Unit tests for how structured2graph tells Memgraph to reach the source database."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from structured2graph.core.migration_agent import SQLToMemgraphAgent, source_host_for_memgraph
from structured2graph.utils.environment import get_memgraph_config

_SOURCE = {"user": "u", "password": "p", "host": "localhost", "database": "pagila", "port": 5435}


def test_localhost_becomes_the_docker_desktop_host(monkeypatch):
    monkeypatch.delenv("SQL2MG_SOURCE_HOST", raising=False)

    assert source_host_for_memgraph("localhost") == "host.docker.internal"
    assert source_host_for_memgraph("127.0.0.1") == "host.docker.internal"
    assert source_host_for_memgraph("db.example.com") == "db.example.com"


def test_source_host_and_port_can_be_set_for_memgraph(monkeypatch):
    monkeypatch.setenv("SQL2MG_SOURCE_HOST", "postgres")
    monkeypatch.setenv("SQL2MG_SOURCE_PORT", "5432")
    agent = SQLToMemgraphAgent.__new__(SQLToMemgraphAgent)

    config = agent._get_db_config_for_migrate(_SOURCE)

    assert "host: 'postgres'" in config
    assert "port: 5432" in config


class _Client:
    def __init__(self, found):
        self.found = found

    def query(self, query, params):
        return [{"found": 1 if params["name"] in self.found else 0}]


def test_copy_uses_cross_database_when_memgraph_has_it():
    agent = SQLToMemgraphAgent.__new__(SQLToMemgraphAgent)

    agent.memgraph_client = _Client({"cross_database.postgresql"})  # ty: ignore[invalid-assignment]
    assert agent._copy_procedure_name("postgresql") == "cross_database.postgresql"

    agent.memgraph_client = _Client(set())  # ty: ignore[invalid-assignment]
    assert agent._copy_procedure_name("postgresql") == "migrate.postgresql"


def test_memgraph_user_is_read_like_the_other_toolkit_packages(monkeypatch):
    monkeypatch.delenv("MEMGRAPH_USERNAME", raising=False)
    monkeypatch.setenv("MEMGRAPH_USER", "kate")

    assert get_memgraph_config()["username"] == "kate"

    monkeypatch.setenv("MEMGRAPH_USERNAME", "admin")
    assert get_memgraph_config()["username"] == "admin"
