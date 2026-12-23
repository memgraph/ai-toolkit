"""End-to-end tests for actions_graph with Memgraph.

These tests require a running Memgraph instance.
"""

import json

import pytest

from actions_graph import (
    ActionsGraph,
    ActionStatus,
    ActionType,
    Agent,
    MessageRole,
    Session,
    ToolCall,
    ToolResult,
)
from actions_graph.connector import ActionsGraphConnector
from memgraph_context_graph import AgentLink
from memgraph_context_graph.adapters.antigravity_cli import AntigravityCLIHooksAdapter
from memgraph_context_graph.adapters.claude_code import ClaudeCodeHooksAdapter
from memgraph_context_graph.adapters.codex import CodexHooksAdapter
from memgraph_context_graph.adapters.copilot_cli import CopilotCLIHooksAdapter
from memgraph_context_graph.adapters.cursor import CursorHooksAdapter
from memgraph_context_graph.adapters.grok import GrokHooksAdapter
from memgraph_context_graph.adapters.opencode import OpenCodeHooksAdapter
from memgraph_context_graph.events import occurring_at


@pytest.fixture
def graph():
    """Create a fresh ActionsGraph instance for testing."""
    import contextlib

    g = ActionsGraph()
    with contextlib.suppress(Exception):
        g.setup()  # Constraints may already exist
    g.clear()
    yield g
    g.clear()


class TestActionsGraphSetup:
    """Tests for ActionsGraph setup and teardown."""

    def test_setup_and_drop(self, graph: ActionsGraph):
        """Test setting up and dropping the schema."""
        # Schema should already be set up by fixture
        # Just verify we can create a session
        session = Session(session_id="test-setup-session")
        graph.create_session(session)
        retrieved = graph.get_session("test-setup-session")
        assert retrieved is not None


class TestSessionOperations:
    """Tests for session CRUD operations."""

    def test_create_and_get_session(self, graph: ActionsGraph):
        """Test creating and retrieving a session."""
        session = Session(
            session_id="test-session-001",
            model="claude-sonnet-4-20250514",
            working_directory="/test/project",
        )
        graph.create_session(session)

        retrieved = graph.get_session("test-session-001")
        assert retrieved is not None
        assert retrieved.session_id == "test-session-001"
        assert retrieved.model == "claude-sonnet-4-20250514"

    def test_end_session(self, graph: ActionsGraph):
        """Test ending a session."""
        session = Session(session_id="test-end-session")
        graph.create_session(session)

        ended = graph.end_session(
            "test-end-session",
            status=ActionStatus.COMPLETED,
            total_cost_usd=0.05,
            total_input_tokens=1000,
            total_output_tokens=500,
        )

        assert ended is not None
        assert ended.status == ActionStatus.COMPLETED
        assert ended.ended_at is not None
        assert ended.total_cost_usd == 0.05

    def test_list_sessions(self, graph: ActionsGraph):
        """Test listing sessions."""
        for i in range(3):
            session = Session(
                session_id=f"list-test-{i}",
            )
            graph.create_session(session)

        sessions = graph.list_sessions()
        assert len(sessions) == 3


class TestActionOperations:
    """Tests for action CRUD operations."""

    def test_record_tool_call(self, graph: ActionsGraph):
        """Test recording a tool call."""
        session = Session(session_id="tool-call-session")
        graph.create_session(session)

        tool_call = graph.record_tool_call(
            session_id="tool-call-session",
            tool_name="Read",
            tool_input={"file_path": "/test/file.py"},
            tool_use_id="tool-001",
        )

        assert tool_call.tool_name == "Read"
        assert tool_call.action_type == ActionType.TOOL_CALL

        # Retrieve and verify
        retrieved = graph.get_action(tool_call.action_id)
        assert retrieved is not None
        assert isinstance(retrieved, ToolCall)
        assert retrieved.tool_name == "Read"

    def test_record_tool_result(self, graph: ActionsGraph):
        """Test recording a tool result."""
        session = Session(session_id="tool-result-session")
        graph.create_session(session)

        result = graph.record_tool_result(
            session_id="tool-result-session",
            tool_use_id="tool-001",
            tool_name="Read",
            content="file contents",
        )

        assert result.content == "file contents"
        assert result.is_error is False

    def test_a_failed_tool_end_is_stored_as_an_error(self, graph: ActionsGraph):
        """The stored node, not just the model: is_error was dropped on the way to Memgraph (#544)."""
        from memgraph_context_graph.events import ToolEndEvent

        ActionsGraphConnector(graph).on_event(
            ToolEndEvent(
                session_id="failed-result-session",
                tool_name="Bash",
                tool_use_id="tool-failed",
                is_error=True,
                error_message="exit 1",
            )
        )

        stored = graph._db.query(
            "MATCH (a:Action:ToolResult {tool_use_id: 'tool-failed'}) RETURN a.is_error AS is_error, a.status AS status"
        )
        assert stored == [{"is_error": True, "status": "failed"}]

    def test_record_message(self, graph: ActionsGraph):
        """Test recording a message."""
        session = Session(session_id="message-session")
        graph.create_session(session)

        message = graph.record_message(
            session_id="message-session",
            role=MessageRole.USER,
            content="Hello!",
        )

        assert message.role == MessageRole.USER
        assert message.action_type == ActionType.USER_MESSAGE

    def test_only_turns_carry_plain_text(self, graph: ActionsGraph):
        """User and assistant messages get a plain ``text`` property the text and
        vector indexes can cover; tool traffic and system prompts get none."""
        graph.create_session(Session(session_id="text-session"))
        user = graph.record_message(session_id="text-session", role=MessageRole.USER, content="Use uv, not pip")
        assistant = graph.record_message(
            session_id="text-session",
            role=MessageRole.ASSISTANT,
            content=[
                {"type": "text", "text": "Switching to uv."},
                {"type": "tool_use", "name": "Bash", "input": {"command": "uv sync"}},
                {"type": "text", "text": "Done."},
            ],
        )
        system = graph.record_message(session_id="text-session", role=MessageRole.SYSTEM, content="You are helpful")
        call = graph.record_tool_call(session_id="text-session", tool_name="Bash", tool_input={"command": "uv sync"})
        result = graph.record_tool_result(
            session_id="text-session", tool_use_id="t1", tool_name="Bash", content="Resolved 12 packages"
        )

        texts = {
            row["id"]: row["text"]
            for row in graph.db.query("MATCH (a:Action) RETURN a.action_id AS id, a.text AS text")
        }
        assert texts[user.action_id] == "Use uv, not pip"
        assert texts[assistant.action_id] == "Switching to uv.\nDone."
        assert texts[system.action_id] is None
        assert texts[call.action_id] is None
        assert texts[result.action_id] is None

    def test_an_empty_message_has_no_text(self, graph: ActionsGraph):
        graph.create_session(Session(session_id="empty-session"))
        message = graph.record_message(
            session_id="empty-session",
            role=MessageRole.ASSISTANT,
            content=[{"type": "tool_use", "name": "Read", "input": {}}],
        )

        rows = graph.db.query("MATCH (a:Action {action_id: $id}) RETURN a.text AS text", {"id": message.action_id})
        assert rows[0]["text"] is None

    def test_action_sequence(self, graph: ActionsGraph):
        """Test that actions form a sequence with FOLLOWED_BY."""
        session = Session(session_id="sequence-session")
        graph.create_session(session)

        # Record multiple actions
        graph.record_message(
            session_id="sequence-session",
            role=MessageRole.USER,
            content="First message",
        )
        graph.record_tool_call(
            session_id="sequence-session",
            tool_name="Read",
            tool_input={"file_path": "/test.py"},
        )
        graph.record_message(
            session_id="sequence-session",
            role=MessageRole.ASSISTANT,
            content="Response",
        )

        # Get sequence
        sequence = graph.get_action_sequence("sequence-session")
        assert len(sequence) == 3

        # Verify FOLLOWED_BY relationships
        assert sequence[0]["next_action_id"] == sequence[1]["action_id"]
        assert sequence[1]["next_action_id"] == sequence[2]["action_id"]

    def test_get_session_actions(self, graph: ActionsGraph):
        """Test getting all actions for a session."""
        session = Session(session_id="get-actions-session")
        graph.create_session(session)

        # Record several actions
        for i in range(5):
            graph.record_tool_call(
                session_id="get-actions-session",
                tool_name=f"Tool{i}",
                tool_input={},
            )

        actions = graph.get_session_actions("get-actions-session")
        assert len(actions) == 5

    def test_filter_actions_by_type(self, graph: ActionsGraph):
        """Test filtering actions by type."""
        session = Session(session_id="filter-actions-session")
        graph.create_session(session)

        # Record mixed actions
        graph.record_message(
            session_id="filter-actions-session",
            role=MessageRole.USER,
            content="Message",
        )
        graph.record_tool_call(
            session_id="filter-actions-session",
            tool_name="Read",
            tool_input={},
        )
        graph.record_tool_call(
            session_id="filter-actions-session",
            tool_name="Write",
            tool_input={},
        )

        # Filter by tool call
        tool_calls = graph.get_session_actions(
            "filter-actions-session",
            action_type=ActionType.TOOL_CALL,
        )
        assert len(tool_calls) == 2


_CWD = "/test/project"
_LS = {"command": "ls"}


def _runtime_case(adapter_class, source_sdk, payloads, *, expected_result="README.md", **marks):
    return pytest.param(adapter_class, source_sdk, payloads, expected_result, id=source_sdk, **marks)


# One session start, tool start, and tool end per runtime, each in that
# runtime's own documented payload shape -- so field-name and casing drift in
# an adapter fails against a real graph, not just a recording connector.
_RUNTIME_CASES = [
    _runtime_case(
        CodexHooksAdapter,
        "codex",
        [
            {"hook_event_name": "SessionStart", "session_id": "S", "cwd": _CWD, "model": "gpt-5", "source": "startup"},
            {
                "hook_event_name": "PreToolUse",
                "session_id": "S",
                "tool_name": "Bash",
                "tool_input": _LS,
                "tool_use_id": "t1",
            },
            {
                "hook_event_name": "PostToolUse",
                "session_id": "S",
                "tool_name": "Bash",
                "tool_input": _LS,
                "tool_response": "README.md",
                "tool_use_id": "t1",
            },
        ],
    ),
    _runtime_case(
        ClaudeCodeHooksAdapter,
        "claude-code",
        [
            {"hook_event_name": "SessionStart", "session_id": "S", "cwd": _CWD, "source": "startup"},
            {
                "hook_event_name": "PreToolUse",
                "session_id": "S",
                "tool_name": "Bash",
                "tool_input": _LS,
                "tool_use_id": "t1",
            },
            {
                "hook_event_name": "PostToolUse",
                "session_id": "S",
                "tool_name": "Bash",
                "tool_input": _LS,
                "tool_response": {"stdout": "README.md", "stderr": "", "interrupted": False},
                "tool_use_id": "t1",
            },
        ],
    ),
    _runtime_case(
        CopilotCLIHooksAdapter,
        "copilot-cli",
        # Native camelCase payloads carry no event name; the runner injects
        # it from --event-name, reproduced here as hook_event_name. No tool id.
        [
            {"hook_event_name": "sessionStart", "sessionId": "S", "timestamp": 1, "cwd": _CWD, "source": "new"},
            {
                "hook_event_name": "preToolUse",
                "sessionId": "S",
                "cwd": _CWD,
                "toolName": "bash",
                "toolArgs": '{"command": "ls"}',
            },
            {
                "hook_event_name": "postToolUse",
                "sessionId": "S",
                "cwd": _CWD,
                "toolName": "bash",
                "toolArgs": '{"command": "ls"}',
                "toolResult": {"resultType": "success", "textResultForLlm": "README.md"},
            },
        ],
    ),
    _runtime_case(
        CursorHooksAdapter,
        "cursor",
        [
            {"hook_event_name": "sessionStart", "conversation_id": "S", "session_id": "S", "workspace_roots": [_CWD]},
            {
                "hook_event_name": "preToolUse",
                "conversation_id": "S",
                "tool_name": "Shell",
                "tool_input": _LS,
                "tool_use_id": "t1",
            },
            {
                "hook_event_name": "postToolUse",
                "conversation_id": "S",
                "tool_name": "Shell",
                "tool_input": _LS,
                "tool_output": "README.md",
                "tool_use_id": "t1",
            },
        ],
    ),
    _runtime_case(
        OpenCodeHooksAdapter,
        "opencode",
        # As normalized by _opencode_plugin.js from OpenCode V2's hook and bus events.
        [
            {"hook_event_name": "session.created", "session_id": "S", "cwd": _CWD, "model": "claude-sonnet-5"},
            {
                "hook_event_name": "tool.execute.before",
                "session_id": "S",
                "tool_name": "bash",
                "tool_input": _LS,
                "tool_use_id": "t1",
            },
            {
                "hook_event_name": "tool.execute.after",
                "session_id": "S",
                "tool_name": "bash",
                "tool_input": _LS,
                "tool_use_id": "t1",
                # V2's result shape, as captured from a live OpenCode 2.0.18 session.
                "tool_result": {
                    "output": {"exit": 0, "truncated": False, "output": "README.md", "status": "completed"},
                    "content": [{"type": "text", "text": "README.md"}],
                    "metadata": {"status": "completed", "truncated": False, "exit": 0},
                },
                "is_error": False,
            },
        ],
    ),
    _runtime_case(
        AntigravityCLIHooksAdapter,
        "antigravity-cli",
        # As captured from live agy sessions: no event name (injected via
        # --event-name), no tool-call id (stepIdx pairs the two), and no tool
        # result, so the recorded result is empty.
        [
            {
                "hook_event_name": "SessionStart",
                "conversationId": "S",
                "modelName": "gemini-3.8-flash-high",
                "workspacePaths": [_CWD],
            },
            {
                "hook_event_name": "PreToolUse",
                "conversationId": "S",
                "workspacePaths": [_CWD],
                "stepIdx": 2,
                "toolCall": {"name": "run_command", "args": _LS},
            },
            {
                "hook_event_name": "PostToolUse",
                "conversationId": "S",
                "workspacePaths": [_CWD],
                "stepIdx": 2,
                "toolCall": {"name": "run_command", "args": _LS},
                "error": "",
            },
        ],
        expected_result=None,
    ),
    _runtime_case(
        GrokHooksAdapter,
        "grok",
        # As captured from a live grok 1.0.40 session: every field arrives in
        # both camelCase and snake_case, and tool results are typed objects.
        [
            {"hook_event_name": "SessionStart", "session_id": "S", "sessionId": "S", "cwd": _CWD, "source": "new"},
            {
                "hook_event_name": "PreToolUse",
                "session_id": "S",
                "tool_name": "run_terminal_command",
                "tool_input": _LS,
                "tool_use_id": "call-1",
            },
            {
                "hook_event_name": "PostToolUse",
                "session_id": "S",
                "tool_name": "run_terminal_command",
                "tool_input": _LS,
                "tool_response": {"type": "Bash", "output_for_prompt": "README.md", "exit_code": 0},
                "tool_use_id": "call-1",
            },
        ],
    ),
]


def _with_session_id(payload: dict, session_id: str) -> dict:
    return {key: session_id if value == "S" else value for key, value in payload.items()}


@pytest.mark.parametrize(("adapter_class", "source_sdk", "payloads", "expected_result"), _RUNTIME_CASES)
def test_runtime_hook_tool_events_persist_as_actions(
    graph: ActionsGraph,
    adapter_class,
    source_sdk: str,
    payloads: list[dict],
    expected_result,
):
    """Every command-hook runtime persists its native tool activity in Memgraph."""
    session_id = f"{source_sdk}-hook-e2e"
    link = AgentLink()
    link.add_connector(ActionsGraphConnector(graph))
    adapter = adapter_class(link)

    for payload in payloads:
        adapter.handle_payload(_with_session_id(payload, session_id))

    session = graph.get_session(session_id)
    assert session is not None
    assert session.working_directory == _CWD

    actions = graph.get_session_actions(session_id)
    assert [action.action_type for action in actions] == [ActionType.TOOL_CALL, ActionType.TOOL_RESULT]
    tool_call, tool_result = actions
    assert isinstance(tool_call, ToolCall)
    assert isinstance(tool_result, ToolResult)
    assert tool_call.tool_name == tool_result.tool_name
    assert tool_call.tool_input == _LS
    assert tool_result.content == expected_result
    assert tool_result.is_error is False
    assert all(action.metadata["source_sdk"] == source_sdk for action in actions)
    # The result must be linked to its call even when the runtime sends no
    # tool-call id (Copilot).
    linked = graph._db.query(
        "MATCH (c:ToolCall {action_id: $call})-[:PARENT_OF]->(r:ToolResult {action_id: $result}) RETURN count(*) AS n",
        params={"call": tool_call.action_id, "result": tool_result.action_id},
    )
    assert linked[0]["n"] == 1


class TestAnalytics:
    """Tests for analytics queries."""

    def test_tool_usage_stats(self, graph: ActionsGraph):
        """Test getting tool usage statistics."""
        session = Session(session_id="stats-session")
        graph.create_session(session)

        # Record tool calls
        for _ in range(3):
            graph.record_tool_call(
                session_id="stats-session",
                tool_name="Read",
                tool_input={},
            )
        for _ in range(2):
            graph.record_tool_call(
                session_id="stats-session",
                tool_name="Write",
                tool_input={},
            )

        stats = graph.get_tool_usage_stats("stats-session")
        assert len(stats) == 2

        # Read should have more calls
        read_stats = next(s for s in stats if s["tool_name"] == "Read")
        assert read_stats["call_count"] == 3

    def test_session_summary(self, graph: ActionsGraph):
        """Test getting a session summary."""
        session = Session(session_id="summary-session")
        graph.create_session(session)

        # Add various actions
        graph.record_message(
            session_id="summary-session",
            role=MessageRole.USER,
            content="Hello",
        )
        graph.record_tool_call(
            session_id="summary-session",
            tool_name="Read",
            tool_input={},
        )
        graph.record_message(
            session_id="summary-session",
            role=MessageRole.ASSISTANT,
            content="Hi!",
        )

        summary = graph.get_session_summary("summary-session")
        assert summary["action_count"] == 3
        assert summary["user_message_count"] == 1
        assert summary["assistant_message_count"] == 1
        assert summary["tool_call_count"] == 1


class TestAgentOperations:
    """Tests for the Agent node lifecycle, SPAWNED inference, and containment."""

    def test_start_and_end_agent(self, graph: ActionsGraph):
        session = Session(session_id="agent-lifecycle-session")
        graph.create_session(session)

        graph.start_agent(Agent(agent_id="agent-1", agent_type="Explore", session_id="agent-lifecycle-session"))
        fetched = graph.get_agent("agent-1")
        assert fetched is not None
        assert fetched.status == ActionStatus.IN_PROGRESS
        assert fetched.session_id == "agent-lifecycle-session"

        graph.end_agent("agent-1", last_assistant_message="Found it")
        ended = graph.get_agent("agent-1")
        assert ended is not None
        assert ended.status == ActionStatus.COMPLETED
        assert ended.last_assistant_message == "Found it"

    def test_agent_unconditionally_linked_to_session(self, graph: ActionsGraph):
        session = Session(session_id="unconditional-agent-session")
        graph.create_session(session)

        # No open Task call exists -- SPAWNED can't be inferred, but HAS_AGENT
        # must still exist so an ambiguous Agent stays reachable.
        graph.start_agent(
            Agent(agent_id="agent-orphan", agent_type="Explore", session_id="unconditional-agent-session")
        )

        agents = graph.get_session_agents("unconditional-agent-session")
        assert [a.agent_id for a in agents] == ["agent-orphan"]

    def test_spawned_inference_links_unambiguous_open_task_call(self, graph: ActionsGraph):
        session = Session(session_id="spawn-session")
        graph.create_session(session)

        spawning_call = graph.record_tool_call(
            session_id="spawn-session",
            tool_name="Task",
            tool_input={"subagent_type": "Explore"},
            tool_use_id="task-1",
        )

        graph.start_agent(Agent(agent_id="agent-2", agent_type="Explore", session_id="spawn-session"))

        rows = graph._db.query(
            "MATCH (parent:Action {action_id: $action_id})-[:SPAWNED]->(a:Agent {agent_id: $agent_id}) "
            "RETURN count(*) AS c",
            params={"action_id": spawning_call.action_id, "agent_id": "agent-2"},
        )
        assert rows[0]["c"] == 1

    def test_spawned_inference_matches_the_real_tool_name_agent_not_task(self, graph: ActionsGraph):
        """Verified against a real live Claude Code session (2026-08-17):
        the tool that actually launches a subagent reports tool_name "Agent" in
        hook payloads -- "Task" is how Claude Code's CLI/UI refers to it, not
        what shows up in PreToolUse/PostToolUse. Locks in the fix to
        agent_spawning_tool_names so it can't silently regress back to "Task"-only."""
        session = Session(session_id="spawn-real-tool-name-session")
        graph.create_session(session)

        spawning_call = graph.record_tool_call(
            session_id="spawn-real-tool-name-session",
            tool_name="Agent",
            tool_input={"subagent_type": "Explore"},
            tool_use_id="agent-tool-1",
        )

        graph.start_agent(Agent(agent_id="agent-3", agent_type="Explore", session_id="spawn-real-tool-name-session"))

        rows = graph._db.query(
            "MATCH (parent:Action {action_id: $action_id})-[:SPAWNED]->(a:Agent {agent_id: $agent_id}) "
            "RETURN count(*) AS c",
            params={"action_id": spawning_call.action_id, "agent_id": "agent-3"},
        )
        assert rows[0]["c"] == 1

    def test_spawned_inference_disambiguates_by_agent_type(self, graph: ActionsGraph):
        session = Session(session_id="spawn-disambiguate-session")
        graph.create_session(session)

        explore_call = graph.record_tool_call(
            session_id="spawn-disambiguate-session",
            tool_name="Task",
            tool_input={"subagent_type": "Explore"},
            tool_use_id="task-explore",
        )
        graph.record_tool_call(
            session_id="spawn-disambiguate-session",
            tool_name="Task",
            tool_input={"subagent_type": "general-purpose"},
            tool_use_id="task-general",
        )

        graph.start_agent(
            Agent(agent_id="agent-explore", agent_type="Explore", session_id="spawn-disambiguate-session")
        )

        rows = graph._db.query(
            "MATCH (parent:Action)-[:SPAWNED]->(a:Agent {agent_id: $agent_id}) RETURN parent.action_id AS action_id",
            params={"agent_id": "agent-explore"},
        )
        assert rows[0]["action_id"] == explore_call.action_id

    def test_spawned_inference_returns_none_on_genuine_ambiguity(self, graph: ActionsGraph):
        session = Session(session_id="spawn-ambiguous-session")
        graph.create_session(session)

        graph.record_tool_call(
            session_id="spawn-ambiguous-session",
            tool_name="Task",
            tool_input={"subagent_type": "Explore"},
            tool_use_id="task-a",
        )
        graph.record_tool_call(
            session_id="spawn-ambiguous-session",
            tool_name="Task",
            tool_input={"subagent_type": "Explore"},
            tool_use_id="task-b",
        )

        graph.start_agent(Agent(agent_id="agent-ambiguous", agent_type="Explore", session_id="spawn-ambiguous-session"))

        rows = graph._db.query(
            "MATCH ()-[:SPAWNED]->(a:Agent {agent_id: $agent_id}) RETURN count(*) AS c",
            params={"agent_id": "agent-ambiguous"},
        )
        assert rows[0]["c"] == 0

    def test_get_session_actions_includes_actions_nested_under_an_agent(self, graph: ActionsGraph):
        session = Session(session_id="nested-actions-session")
        graph.create_session(session)

        graph.record_message(
            session_id="nested-actions-session",
            role=MessageRole.USER,
            content="top-level message",
        )
        graph.start_agent(Agent(agent_id="agent-nested", agent_type="Explore", session_id="nested-actions-session"))
        graph.record_action(
            ToolCall(
                session_id="nested-actions-session",
                tool_name="Read",
                tool_input={"file_path": "a.py"},
            ),
            container_agent_id="agent-nested",
        )

        actions = graph.get_session_actions("nested-actions-session")
        assert len(actions) == 2
        tool_names = {getattr(a, "tool_name", None) for a in actions}
        assert "Read" in tool_names

    def test_followed_by_scoped_per_agent_container(self, graph: ActionsGraph):
        session = Session(session_id="followed-by-session")
        graph.create_session(session)

        graph.start_agent(Agent(agent_id="agent-chain", agent_type="Explore", session_id="followed-by-session"))
        first = graph.record_action(
            ToolCall(session_id="followed-by-session", tool_name="Read", tool_input={}),
            container_agent_id="agent-chain",
        )
        second = graph.record_action(
            ToolCall(session_id="followed-by-session", tool_name="Write", tool_input={}),
            container_agent_id="agent-chain",
        )
        # A top-level action recorded after the agent's actions must not
        # join the agent's own FOLLOWED_BY chain.
        graph.record_message(
            session_id="followed-by-session",
            role=MessageRole.USER,
            content="top-level, separate chain",
        )

        rows = graph._db.query(
            "MATCH (a:Action {action_id: $first})-[:FOLLOWED_BY]->(b:Action) RETURN b.action_id AS next_id",
            params={"first": first.action_id},
        )
        assert rows[0]["next_id"] == second.action_id

    def test_record_action_falls_back_to_session_when_agent_node_does_not_exist(self, graph: ActionsGraph):
        """Some adapters (e.g. OpenAI Agents SDK) set an agent name for every
        running agent, not just genuine nested subagents, and no Agent node may
        exist for it at all. A hard MATCH on the Agent would silently orphan
        the Action (no HAS_ACTION link to anything); it must fall back to the
        Session instead."""
        session = Session(session_id="no-agent-node-session")
        graph.create_session(session)

        action = graph.record_action(
            ToolCall(session_id="no-agent-node-session", tool_name="Read", tool_input={}),
            container_agent_id="top-level-agent-with-no-node",
        )

        rows = graph._db.query(
            "MATCH (:Session {session_id: $sid})-[:HAS_ACTION]->(a:Action {action_id: $action_id}) RETURN count(a) AS c",
            params={"sid": "no-agent-node-session", "action_id": action.action_id},
        )
        assert rows[0]["c"] == 1


class TestMCPTools:
    """Tests for MCP tool handling."""

    def test_mcp_tool_tracking(self, graph: ActionsGraph):
        """Test that MCP tools are correctly identified and tracked."""
        session = Session(session_id="mcp-session")
        graph.create_session(session)

        tool_call = graph.record_tool_call(
            session_id="mcp-session",
            tool_name="mcp__playwright__browser_click",
            tool_input={"selector": "button"},
        )

        assert tool_call.is_mcp is True
        assert tool_call.mcp_server == "playwright"

        # Verify in tool stats
        stats = graph.get_tool_usage_stats("mcp-session")
        assert len(stats) == 1
        assert stats[0]["is_mcp"] is True
        assert stats[0]["mcp_server"] == "playwright"

        stored = graph._db.query(
            "MATCH (a:Action:ToolCall {action_id: $id}) RETURN a.is_mcp AS is_mcp, a.mcp_server AS mcp_server",
            params={"id": tool_call.action_id},
        )
        assert stored == [{"is_mcp": True, "mcp_server": "playwright"}]


class TestNoToolHub:
    """Tool calls carry their tool as properties, never as a shared hub node."""

    def test_tool_calls_across_sessions_share_no_node(self, graph: ActionsGraph):
        for session_id in ("hub-a", "hub-b"):
            graph.create_session(Session(session_id=session_id))
            graph.record_tool_call(session_id=session_id, tool_name="Bash", tool_input={"command": "ls"})

        assert graph._db.query("MATCH (t:Tool) RETURN count(t) AS c")[0]["c"] == 0
        assert graph._db.query("MATCH ()-[r:USED_TOOL]->() RETURN count(r) AS c")[0]["c"] == 0
        stats = graph.get_tool_usage_stats()
        assert [(s["tool_name"], s["call_count"]) for s in stats] == [("Bash", 2)]


def _connector(graph: ActionsGraph) -> AgentLink:
    link = AgentLink()
    link.add_connector(ActionsGraphConnector(graph))
    return link


def test_session_start_after_the_first_event_still_records_start_fields(graph: ActionsGraph):
    """Copilot delivers the first prompt before sessionStart (#368)."""
    from memgraph_context_graph.events import MessageEvent, SessionStartEvent

    link = _connector(graph)
    link.emit(MessageEvent(session_id="late-start", role="user", content="hi", source_sdk="copilot-cli"))
    link.emit(
        SessionStartEvent(session_id="late-start", working_directory=_CWD, model="gpt-5", source_sdk="copilot-cli")
    )

    session = graph.get_session("late-start")
    assert session is not None
    assert session.working_directory == _CWD
    assert session.model == "gpt-5"


def test_concurrent_first_events_create_one_session_and_keep_every_event():
    """OpenCode runs hooks in parallel; each hook is its own process and connection (#370)."""
    import threading

    from memgraph_context_graph.events import MessageEvent, SessionStartEvent, ToolStartEvent

    setup_graph = ActionsGraph()
    setup_graph.clear()
    sessions = [f"race-{index}" for index in range(10)]

    def emit(event) -> None:
        # A fresh graph per event, like one hook subprocess per event.
        _connector(ActionsGraph()).emit(event)

    threads = []
    for session_id in sessions:
        for event in (
            SessionStartEvent(session_id=session_id, working_directory=_CWD, source_sdk="opencode"),
            MessageEvent(session_id=session_id, role="user", content="go", source_sdk="opencode"),
            ToolStartEvent(session_id=session_id, tool_name="bash", tool_use_id="t1", source_sdk="opencode"),
        ):
            threads.append(threading.Thread(target=emit, args=(event,)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for session_id in sessions:
        rows = setup_graph._db.query(
            "MATCH (s:Session {session_id: $sid}) RETURN count(s) AS n", params={"sid": session_id}
        )
        assert rows[0]["n"] == 1
        assert len(setup_graph.get_session_actions(session_id)) == 2
    setup_graph.clear()


def test_results_without_ids_pair_with_the_oldest_open_call_of_the_same_tool(graph: ActionsGraph):
    """Copilot sends no tool-call id; parallel calls of one tool pair in start order."""
    from memgraph_context_graph.events import ToolEndEvent, ToolStartEvent

    link = _connector(graph)
    for tool_name, tool_input in (
        ("bash", {"command": "ls"}),
        ("view", {"path": "README.md"}),
        ("bash", {"command": "pwd"}),
    ):
        link.emit(
            ToolStartEvent(session_id="no-ids", source_sdk="copilot-cli", tool_name=tool_name, tool_input=tool_input)
        )
    for tool_name, result in (("bash", "README.md"), ("view", "# Demo"), ("bash", "/work")):
        link.emit(ToolEndEvent(session_id="no-ids", source_sdk="copilot-cli", tool_name=tool_name, result=result))

    pairs = graph._db.query(
        """
        MATCH (s:Session {session_id: 'no-ids'})-[:HAS_ACTION]->(c:ToolCall)-[:PARENT_OF]->(r:ToolResult)
        RETURN c.properties AS call, r.properties AS result
        """
    )
    linked = sorted(
        ((json.loads(row["call"])["tool_input"], json.loads(row["result"])["content"]) for row in pairs), key=str
    )
    assert linked == sorted(
        [({"command": "ls"}, "README.md"), ({"path": "README.md"}, "# Demo"), ({"command": "pwd"}, "/work")],
        key=str,
    )


def test_tool_calls_and_results_carry_the_harness_tool_use_id(graph: ActionsGraph):
    """Promoted to a node property so other components can join on it (resources-graph's Touches do)."""
    from memgraph_context_graph.events import SessionStartEvent, ToolEndEvent, ToolStartEvent

    link = _connector(graph)
    link.emit(SessionStartEvent(session_id="tool-use-id-session"))
    link.emit(ToolStartEvent(session_id="tool-use-id-session", tool_name="Bash", tool_input={}, tool_use_id="toolu_9"))
    link.emit(ToolEndEvent(session_id="tool-use-id-session", tool_name="Bash", tool_use_id="toolu_9", result="ok"))

    rows = graph._db.query(
        "MATCH (:Session {session_id: 'tool-use-id-session'})-[:HAS_ACTION]->(a:Action {tool_use_id: 'toolu_9'}) "
        "RETURN labels(a) AS labels ORDER BY a.timestamp"
    )
    assert [row["labels"][-1] for row in rows] == ["ToolCall", "ToolResult"]


def test_a_tool_event_delivered_twice_is_stored_once(graph: ActionsGraph):
    """Recording is keyed on the event, so a redelivered event adds nothing."""
    from memgraph_context_graph.events import SessionStartEvent, ToolEndEvent, ToolStartEvent

    link = _connector(graph)
    link.emit(SessionStartEvent(session_id="twice"))
    for event in (
        ToolStartEvent(session_id="twice", tool_name="Bash", tool_input={}, tool_use_id="exec-1"),
        ToolEndEvent(session_id="twice", tool_name="Bash", tool_use_id="exec-1", result="ok"),
    ):
        link.emit(event)
        link.emit(event)

    assert [action.action_type for action in graph.get_session_actions("twice")] == [
        ActionType.TOOL_CALL,
        ActionType.TOOL_RESULT,
    ]
    rows = graph._db.query("MATCH (:ToolCall)-[f:FOLLOWED_BY]->(:ToolResult) RETURN count(f) AS n")
    assert rows[0]["n"] == 1


def _chain(graph: ActionsGraph, session_id: str) -> list[str]:
    """The session's FOLLOWED_BY chain from its head, asserting it is one unbroken line over every action."""
    rows = graph.db.query(
        """
        MATCH (:Session {session_id: $sid})-[:HAS_ACTION]->(a:Action)
        OPTIONAL MATCH (a)-[:FOLLOWED_BY]->(next:Action)
        OPTIONAL MATCH (prev:Action)-[:FOLLOWED_BY]->(a)
        RETURN a.action_id AS id, collect(DISTINCT next.action_id) AS nexts, count(DISTINCT prev) AS prevs
        """,
        params={"sid": session_id},
    )
    nexts = {row["id"]: row["nexts"] for row in rows}
    assert all(len(after) <= 1 for after in nexts.values()), f"the chain forks: {nexts}"
    heads = [row["id"] for row in rows if row["prevs"] == 0]
    assert len(heads) == 1, f"expected one head, got {heads}"
    chain = [heads[0]]
    while nexts[chain[-1]]:
        chain.append(nexts[chain[-1]][0])
    assert len(chain) == len(rows), f"the chain misses actions: {chain} of {sorted(nexts)}"
    return chain


def _tool_call(session_id: str, name: str, timestamp: str) -> ToolCall:
    return ToolCall(action_id=name, session_id=session_id, tool_name="Bash", tool_input={}, timestamp=timestamp)


@pytest.mark.parametrize(
    "arrival",
    [["t1", "t3", "t2"], ["t2", "t3", "t1"], ["t3", "t2", "t1"]],
    ids=["middle-arrives-last", "first-arrives-last", "reverse"],
)
def test_followed_by_orders_actions_by_timestamp_not_arrival(graph: ActionsGraph, arrival: list[str]):
    """A hook that runs in the background (async PostToolUse) writes after the next call's hook."""
    graph.create_session(Session(session_id="late-session"))
    stamps = {"t1": "2026-12-09T10:00:01+00:00", "t2": "2026-12-09T10:00:02+00:00", "t3": "2026-12-09T10:00:03+00:00"}

    for name in arrival:
        # A fresh graph per event, like one hook subprocess per event.
        ActionsGraph().record_action(_tool_call("late-session", name, stamps[name]))

    assert _chain(graph, "late-session") == ["t1", "t2", "t3"]


def test_followed_by_keeps_arrival_order_for_equal_timestamps(graph: ActionsGraph):
    graph.create_session(Session(session_id="tie-session"))
    for name in ("b", "a", "c"):
        graph.record_action(_tool_call("tie-session", name, "2026-12-09T10:00:00+00:00"))

    assert _chain(graph, "tie-session") == ["b", "a", "c"]


def test_concurrent_actions_form_one_chain_in_timestamp_order(graph: ActionsGraph):
    """Parallel tool calls run their hooks at once, each its own process and connection."""
    import threading

    graph.create_session(Session(session_id="parallel-session"))
    names = [f"call-{index:02d}" for index in range(12)]

    def record(index: int) -> None:
        # A fresh graph per event, like one hook subprocess per event.
        ActionsGraph().record_action(
            _tool_call("parallel-session", names[index], f"2026-12-09T10:00:{index:02d}+00:00")
        )

    threads = [threading.Thread(target=record, args=(index,)) for index in reversed(range(len(names)))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert _chain(graph, "parallel-session") == names


def test_followed_by_compares_timestamps_as_instants(graph: ActionsGraph):
    graph.create_session(Session(session_id="offset-session"))
    graph.record_action(_tool_call("offset-session", "utc-nine", "2026-12-09T09:00:00+00:00"))
    graph.record_action(_tool_call("offset-session", "plus-two-ten", "2026-12-09T10:00:00+02:00"))

    assert _chain(graph, "offset-session") == ["plus-two-ten", "utc-nine"]
    rows = graph.db.query("MATCH (a:Action {action_id: 'plus-two-ten'}) RETURN a.timestamp AS stamp")
    assert rows[0]["stamp"] == "2026-12-09T08:00:00+00:00"


def test_an_action_is_stored_only_with_its_container(graph: ActionsGraph):
    """Creating an action and attaching it are one write, so none is ever left outside a container."""
    graph.record_action(_tool_call("no-such-session", "homeless", "2026-12-09T10:00:00+00:00"))

    assert graph.db.query("MATCH (a:Action {action_id: 'homeless'}) RETURN count(a) AS n")[0]["n"] == 0


@pytest.mark.parametrize("completion", ["PostToolUse", "PostToolUseFailure"])
def test_a_completion_whose_hook_writes_late_keeps_its_place(graph: ActionsGraph, completion: str):
    """A background completion hook starts with the tool's end, but can write after the next call's hook."""
    from datetime import datetime, timedelta, timezone

    session = {"session_id": "late-hook-session", "cwd": _CWD}
    started = datetime.now(timezone.utc)
    end = {"tool_response": "ok"} if completion == "PostToolUse" else {"error": "exit 1"}

    def hook(offset_ms: int, payload: dict) -> None:
        link = AgentLink()
        link.add_connector(ActionsGraphConnector(ActionsGraph()))
        with occurring_at(started + timedelta(milliseconds=offset_ms)):
            ClaudeCodeHooksAdapter(link).handle_payload({**session, "tool_name": "Bash", "tool_input": _LS, **payload})

    hook(0, {"hook_event_name": "PreToolUse", "tool_use_id": "t1"})
    hook(2, {"hook_event_name": "PreToolUse", "tool_use_id": "t2"})
    hook(1, {"hook_event_name": completion, "tool_use_id": "t1", **end})

    labels = {
        row["id"]: f"{row['type']}:{row['tool_use_id']}"
        for row in graph.db.query(
            "MATCH (a:Action) RETURN a.action_id AS id, a.action_type AS type, a.tool_use_id AS tool_use_id"
        )
    }
    assert [labels[action_id] for action_id in _chain(graph, "late-hook-session")] == [
        "tool_call:t1",
        "tool_result:t1",
        "tool_call:t2",
    ]


def _link_chain(graph: ActionsGraph, order: list[str]) -> None:
    graph.db.query(
        """
        UNWIND range(0, size($order) - 2) AS i
        MATCH (a:Action {action_id: $order[i]}), (b:Action {action_id: $order[i + 1]})
        CREATE (a)-[:FOLLOWED_BY]->(b)
        """,
        params={"order": order},
    )


def _store_unlinked(graph: ActionsGraph, session_id: str, stamps: dict[str, str]) -> None:
    """Actions as a release before the chain epoch could leave them: in their session, linked only as told."""
    graph.db.query(
        """
        MATCH (s:Session {session_id: $sid})
        UNWIND keys($stamps) AS id
        CREATE (s)-[:HAS_ACTION]->(:Action:ToolCall {action_id: id, action_type: 'tool_call', timestamp: $stamps[id]})
        """,
        params={"sid": session_id, "stamps": stamps},
    )


def test_repair_rebuilds_forked_and_unordered_chains(graph: ActionsGraph):
    graph.create_session(Session(session_id="forked"))
    _store_unlinked(
        graph,
        "forked",
        {
            "a": "2026-12-09T10:00:01+00:00",
            "b": "2026-12-09T10:00:02+00:00",
            "c": "2026-12-09T12:00:03+02:00",
            "d": "2026-12-09T10:00:04+00:00",
        },
    )
    _link_chain(graph, ["a", "d", "b"])
    _link_chain(graph, ["a", "c"])

    assert graph.repair_chains() == 1
    assert _chain(graph, "forked") == ["a", "b", "c", "d"]
    stamp = graph.db.query("MATCH (a:Action {action_id: 'c'}) RETURN a.timestamp AS stamp")[0]["stamp"]
    assert stamp == "2026-12-09T10:00:03+00:00"
    assert graph.repair_chains() == 0


def test_repair_keeps_an_action_recorded_while_it_runs(graph: ActionsGraph, monkeypatch):
    """A hook can write between repair finding a chain broken and rebuilding it."""
    from actions_graph import core

    graph.create_session(Session(session_id="live"))
    _store_unlinked(graph, "live", {"a": "2026-12-09T10:00:01+00:00", "b": "2026-12-09T10:00:03+00:00"})
    check = core._runs_in_order
    writer = ActionsGraph()

    def write_then_check(actions):
        writer.record_action(_tool_call("live", "between", "2026-12-09T10:00:02+00:00"))
        return check(actions)

    monkeypatch.setattr(core, "_runs_in_order", write_then_check)

    assert graph.repair_chains() == 1
    assert _chain(graph, "live") == ["a", "between", "b"]


def test_an_antigravity_stop_keeps_the_prompt_once_and_first_and_the_reply(graph: ActionsGraph, tmp_path):
    """Prompt and reply come from one payload and neither has an id: only their timestamps tell them apart."""
    from datetime import datetime, timedelta, timezone

    steps = [
        ("USER_INPUT", "<USER_REQUEST>\nFix the build\n</USER_REQUEST>"),
        ("PLANNER_RESPONSE", "Fixed: a missing import."),
    ]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            json.dumps({"step_index": i, "type": kind, "created_at": "2026-12-09T10:00:00Z", "content": content})
            for i, (kind, content) in enumerate(steps)
        )
    )
    link = AgentLink()
    link.add_connector(ActionsGraphConnector(graph))
    adapter = AntigravityCLIHooksAdapter(link)
    started = datetime(2026, 12, 9, 10, 0, 5, tzinfo=timezone.utc)
    common = {"conversationId": "agy", "transcriptPath": str(transcript)}
    with occurring_at(started):
        adapter.handle_payload(
            {**common, "hook_event_name": "PreToolUse", "toolCall": {"name": "run_command", "args": {}}, "stepIdx": 1}
        )
    for seconds in (1, 2):
        with occurring_at(started + timedelta(seconds=seconds)):
            adapter.handle_payload({**common, "hook_event_name": "Stop", "fullyIdle": True})

    texts = {
        row["id"]: row["text"] for row in graph.db.query("MATCH (a:Action) RETURN a.action_id AS id, a.text AS text")
    }
    messages = [texts[action_id] for action_id in _chain(graph, "agy")]
    assert messages[0] == "Fix the build"
    assert messages.count("Fix the build") == 1
    assert "Fixed: a missing import." in messages


def test_repair_leaves_an_ordered_chain_and_its_ties_alone(graph: ActionsGraph):
    graph.create_session(Session(session_id="ordered"))
    tie = "2026-12-09T10:00:00+00:00"
    _store_unlinked(graph, "ordered", {"z": tie, "y": tie, "x": "2026-12-09T10:00:05+00:00"})
    _link_chain(graph, ["z", "y", "x"])

    assert graph.repair_chains() == 0
    assert _chain(graph, "ordered") == ["z", "y", "x"]


def test_setup_turns_away_writers_from_before_the_chain_epoch(graph: ActionsGraph):
    from actions_graph.core import CHAIN_EPOCH, COMPONENT
    from memgraph_context_graph import graph_version

    graph.setup()

    rules = graph_version.read_rules(graph.db)
    assert rules.min_writer[COMPONENT] == CHAIN_EPOCH
    assert COMPONENT not in rules.min_reader
    assert rules.may_write(COMPONENT)


def test_setup_refuses_to_raise_an_epoch_the_installed_hub_does_not_know(graph: ActionsGraph, monkeypatch):
    from memgraph_context_graph import graph_version

    monkeypatch.setattr(graph_version, "EPOCHS", {})

    with pytest.raises(RuntimeError, match="doesn't know"):
        graph.setup()
