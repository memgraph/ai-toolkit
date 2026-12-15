"""Tests for ActionsGraphConnector."""

from typing import TYPE_CHECKING, cast

from actions_graph.connector import ActionsGraphConnector
from actions_graph.models import ActionStatus, Agent, ErrorEvent, Message, Session, ToolCall, ToolResult
from memgraph_context_graph.events import (
    AgentEndEvent,
    AgentStartEvent,
    ErrorOccurredEvent,
    MessageEvent,
    SessionEndEvent,
    SessionStartEvent,
    ToolEndEvent,
    ToolStartEvent,
)

if TYPE_CHECKING:
    from actions_graph import ActionsGraph


class FakeActionsGraph:
    def __init__(self):
        self.sessions: dict[str, Session] = {}
        self.actions = []
        self.recorded_containers: list[str | None] = []
        self.ended_sessions = []
        self.agents: dict[str, Agent] = {}

    def get_session(self, session_id: str):
        return self.sessions.get(session_id)

    def record_session_start(self, session: Session):
        self.sessions[session.session_id] = session
        return session

    def ensure_session(self, session: Session):
        return self.sessions.setdefault(session.session_id, session)

    def end_session(self, session_id: str, **kwargs):
        self.ended_sessions.append((session_id, kwargs))
        session = self.sessions[session_id]
        session.status = kwargs["status"]
        session.ended_at = "ended"
        return session

    def record_action(self, action, *, container_agent_id: str | None = None):
        self.actions.append(action)
        self.recorded_containers.append(container_agent_id)
        return action

    def find_unanswered_tool_call(self, session_id: str, tool_name: str) -> str | None:
        return None

    def start_agent(self, agent: Agent):
        self.agents[agent.agent_id] = agent
        return agent

    def end_agent(self, agent_id: str, *, last_assistant_message=None, status=ActionStatus.COMPLETED, metadata=None):
        agent = self.agents.get(agent_id)
        if agent is not None:
            agent.status = status
            agent.last_assistant_message = last_assistant_message
            if metadata:
                agent.metadata.update(metadata)
        return agent


def test_records_session_start():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        SessionStartEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            model="gpt-5",
            working_directory="/repo",
            source_sdk="codex",
        )
    )

    session = graph.sessions["session-1"]
    assert session.model == "gpt-5"
    assert session.working_directory == "/repo"
    assert session.metadata["source_sdk"] == "codex"


def test_records_tool_start_as_tool_call_action():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        ToolStartEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            tool_name="Read",
            tool_input={"file_path": "CONTEXT.md"},
            tool_use_id="tool-1",
            agent_name="codex",
        )
    )

    assert graph.sessions["session-1"].session_id == "session-1"
    action = graph.actions[0]
    assert isinstance(action, ToolCall)
    assert action.tool_name == "Read"
    assert action.tool_input == {"file_path": "CONTEXT.md"}
    assert action.tool_use_id == "tool-1"
    assert action.status == ActionStatus.IN_PROGRESS
    assert action.metadata["agent_name"] == "codex"
    assert graph.recorded_containers == ["codex"]


def test_records_tool_end_as_tool_result_with_stable_parent_id():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        ToolStartEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            tool_name="Read",
            tool_use_id="tool-1",
        )
    )
    connector.on_event(
        ToolEndEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:01+00:00",
            tool_name="Read",
            tool_use_id="tool-1",
            result="ok",
        )
    )

    tool_call = graph.actions[0]
    tool_result = graph.actions[1]
    assert isinstance(tool_result, ToolResult)
    assert tool_result.tool_name == "Read"
    assert tool_result.content == "ok"
    assert tool_result.parent_action_id == tool_call.action_id


def test_records_tool_error_as_failed_tool_result():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        ToolEndEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:01+00:00",
            tool_name="Write",
            tool_use_id="tool-2",
            is_error=True,
            error_message="denied",
        )
    )

    action = graph.actions[0]
    assert isinstance(action, ToolResult)
    assert action.status == ActionStatus.FAILED
    assert action.is_error is True
    assert action.error_message == "denied"


def test_records_message_and_error_events():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        MessageEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            role="assistant",
            content="done",
            model="gpt-5",
        )
    )
    connector.on_event(
        ErrorOccurredEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:01+00:00",
            error_type="runtime",
            error_message="boom",
            error_details={"code": "E"},
            recoverable=False,
        )
    )

    assert isinstance(graph.actions[0], Message)
    assert graph.actions[0].model == "gpt-5"
    assert isinstance(graph.actions[1], ErrorEvent)
    assert graph.actions[1].error_details == {"code": "E"}
    assert graph.actions[1].recoverable is False


def test_records_agent_start_as_agent_node_not_action():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        AgentStartEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            agent_name="reviewer-1",
            agent_type="reviewer",
            parent_agent_name="main",
            metadata={"description": "Review patch"},
        )
    )

    assert graph.actions == []
    agent = graph.agents["reviewer-1"]
    assert agent.agent_type == "reviewer"
    assert agent.session_id == "session-1"
    assert agent.description == "Review patch"
    assert agent.metadata["parent_agent_name"] == "main"


def test_records_agent_end_updates_same_agent_node():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        AgentStartEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            agent_name="reviewer-1",
            agent_type="reviewer",
        )
    )
    connector.on_event(
        AgentEndEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:01+00:00",
            agent_name="reviewer-1",
            agent_type="reviewer",
            output="Looks good",
        )
    )

    assert graph.actions == []
    agent = graph.agents["reviewer-1"]
    assert agent.last_assistant_message == "Looks good"


def test_records_session_end():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        SessionEndEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            status="completed",
            total_input_tokens=10,
            total_output_tokens=5,
        )
    )

    assert graph.ended_sessions == [
        (
            "session-1",
            {
                "status": ActionStatus.COMPLETED,
                "total_cost_usd": None,
                "total_input_tokens": 10,
                "total_output_tokens": 5,
            },
        )
    ]


def test_action_metadata_drops_tool_payloads_and_transcripts_but_keeps_context():
    graph = FakeActionsGraph()
    connector = ActionsGraphConnector(cast("ActionsGraph", graph))

    connector.on_event(
        ToolStartEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:00+00:00",
            tool_name="Read",
            tool_input={"file_path": "/secret/file.py"},
            tool_use_id="tool-1",
            source_sdk="claude-code",
            metadata={
                "cwd": "/repo",
                "permission_mode": "default",
                "tool_input": {"file_path": "/secret/file.py"},
                "transcript_path": "/tmp/transcript.jsonl",
            },
        )
    )
    connector.on_event(
        ToolEndEvent(
            session_id="session-1",
            timestamp="2026-01-01T00:00:01+00:00",
            tool_name="Read",
            tool_use_id="tool-1",
            result="big body",
            source_sdk="claude-code",
            metadata={
                "cwd": "/repo",
                "duration_ms": 42,
                "is_interrupt": False,
                "tool_input": {"file_path": "/secret/file.py"},
                "tool_response": {"file": {"content": "big body"}},
                "tool_output": "big body",
                "transcript_path": "/tmp/transcript.jsonl",
            },
        )
    )

    tool_call, tool_result = graph.actions
    assert isinstance(tool_call, ToolCall)
    assert isinstance(tool_result, ToolResult)
    assert tool_call.metadata == {
        "cwd": "/repo",
        "permission_mode": "default",
        "source_sdk": "claude-code",
    }
    assert tool_result.metadata == {
        "cwd": "/repo",
        "duration_ms": 42,
        "is_interrupt": False,
        "source_sdk": "claude-code",
    }


def test_adapters_do_not_duplicate_tool_payloads_into_action_metadata():
    from memgraph_context_graph import AgentLink
    from memgraph_context_graph.adapters.claude_code import ClaudeCodeHooksAdapter
    from memgraph_context_graph.adapters.codex import CodexHooksAdapter
    from memgraph_context_graph.adapters.copilot_cli import CopilotCLIHooksAdapter
    from memgraph_context_graph.adapters.cursor import CursorHooksAdapter

    graph = FakeActionsGraph()
    link = AgentLink()
    link.add_connector(ActionsGraphConnector(cast("ActionsGraph", graph)))

    ClaudeCodeHooksAdapter(link).handle_payload(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s-cc",
            "cwd": "/repo",
            "permission_mode": "default",
            "transcript_path": "/tmp/cc.jsonl",
            "tool_name": "Read",
            "tool_use_id": "t-cc",
            "tool_input": {"file_path": "a.py"},
            "tool_response": {"stdout": "contents"},
            "duration_ms": 15,
        }
    )
    CodexHooksAdapter(link).handle_payload(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s-cx",
            "cwd": "/repo",
            "transcript_path": "/tmp/cx.jsonl",
            "tool_name": "Bash",
            "tool_use_id": "t-cx",
            "tool_input": {"command": "ls"},
        }
    )
    CopilotCLIHooksAdapter(link).handle_payload(
        {
            "hook_event_name": "postToolUse",
            "sessionId": "s-cp",
            "cwd": "/repo",
            "transcript_path": "/tmp/cp.jsonl",
            "toolName": "Bash",
            "toolArgs": '{"command": "pwd"}',
            "toolResult": {"resultType": "success", "textResultForLlm": "/repo"},
        }
    )
    CursorHooksAdapter(link).handle_payload(
        {
            "hook_event_name": "preToolUse",
            "conversation_id": "s-cu",
            "transcript_path": "/tmp/cu.jsonl",
            "tool_name": "Read",
            "tool_use_id": "t-cu",
            "tool_input": {"path": "b.py"},
        }
    )

    assert len(graph.actions) == 4
    forbidden = {"tool_input", "toolInput", "tool_response", "tool_output", "toolResult", "transcript_path"}
    for action in graph.actions:
        assert forbidden.isdisjoint(action.metadata.keys())
        assert "source_sdk" in action.metadata
