"""Shared fixtures for unstructured2graph end-to-end tests.

These tests run against a real Memgraph instance. unstructured2graph is a
standalone pip-installable package, so `pytest` must still work without
Docker: tests that need a live server skip cleanly rather than fail when one
isn't reachable.
"""

from __future__ import annotations

import os

import pytest

from memgraph_toolbox.api.memgraph import Memgraph

#: Set to 1 to let the tests wipe a database that already holds data.
ALLOW_WIPE_ENV = "UNSTRUCTURED2GRAPH_TESTS_ALLOW_WIPE"


@pytest.fixture
def memgraph():
    """A real Memgraph client, wiped clean before and after each test.

    Connects via the canonical MEMGRAPH_URL/MEMGRAPH_USER/MEMGRAPH_PASSWORD/
    MEMGRAPH_DATABASE env vars (default: bolt://localhost:7687, no auth).
    Memgraph.__init__ already verifies connectivity, so constructing it is
    the reachability probe -- skip the test if that fails.

    The tests delete every node, so they refuse a database that already holds
    data (it may be someone's real graph) unless ALLOW_WIPE_ENV is set to 1.
    """
    try:
        client = Memgraph(user_agent="unstructured2graph-tests")
    except Exception as e:
        pytest.skip(f"No live Memgraph reachable: {e}")

    nodes = client.query("MATCH (n) RETURN count(n) AS nodes")[0]["nodes"]
    if nodes and os.environ.get(ALLOW_WIPE_ENV) != "1":
        client.close()
        pytest.skip(
            f"The Memgraph at MEMGRAPH_URL holds {nodes} nodes, and these tests delete every node. "
            f"Point MEMGRAPH_URL at an empty test database, or set {ALLOW_WIPE_ENV}=1 to wipe it."
        )

    client.query("MATCH (n) DETACH DELETE n")
    yield client
    client.query("MATCH (n) DETACH DELETE n")
    client.close()
