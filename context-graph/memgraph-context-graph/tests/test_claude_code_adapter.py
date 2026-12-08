"""Tests for the Claude Code hooks adapter."""

import io

from memgraph_context_graph import AgentLink
from memgraph_context_graph.adapters.claude_code import PLUGIN, ClaudeCodeHooksAdapter
from memgraph_context_graph.events import (
    AgentEndEvent,
    AgentStartEvent,
    Event,
    EventType,
    MessageEvent,
    SessionStartEvent,
    ToolEndEvent,
    ToolStartEvent,
)
from memgraph_context_graph.hooks.runner import load_payload
from memgraph_context_graph.protocols import GraphConnector


class _RecordingConnector(GraphConnector):
    def __init__(self):
        self.events: list[Event] = []

    def on_event(self, event: Event) -> None:
        self.events.append(event)


def test_session_start_payload_emits_session_start_event():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(
        {
            "hook_event_name": "SessionStart",
            "session_id": "s1",
            "cwd": "/repo",
            "source": "startup",
        }
    )

    event = rec.events[0]
    assert isinstance(event, SessionStartEvent)
    assert event.event_type == EventType.SESSION_START
    assert event.source_sdk == "claude-code"
    assert event.session_id == "s1"
    assert event.working_directory == "/repo"


def test_user_prompt_payload_emits_message_event():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "s1",
            "prompt": "Use the cypher skill",
            "cwd": "/repo",
        }
    )

    event = rec.events[0]
    assert isinstance(event, MessageEvent)
    assert event.event_type == EventType.MESSAGE
    assert event.role == "user"
    assert event.content == "Use the cypher skill"


def test_tool_payloads_emit_tool_events():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s1",
            "tool_name": "Read",
            "tool_input": {"file_path": "/skills/cypher/SKILL.md"},
            "tool_use_id": "tu-1",
        }
    )
    adapter.handle_payload(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s1",
            "tool_name": "Read",
            "tool_input": {"file_path": "/skills/cypher/SKILL.md"},
            "tool_response": "skill body",
            "tool_use_id": "tu-1",
        }
    )

    assert [event.event_type for event in rec.events] == [EventType.TOOL_START, EventType.TOOL_END]
    tool_start, tool_end = rec.events
    assert isinstance(tool_start, ToolStartEvent)
    assert isinstance(tool_end, ToolEndEvent)
    assert tool_start.tool_name == "Read"
    assert tool_start.tool_input == {"file_path": "/skills/cypher/SKILL.md"}
    assert tool_end.result == "skill body"


def test_failed_tool_payload_emits_error_tool_end():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(
        {
            "hook_event_name": "PostToolUseFailure",
            "session_id": "s1",
            "tool_name": "Bash",
            "tool_input": {"command": "npm test"},
            "tool_use_id": "tu-1",
            "error": "Command exited with non-zero status code 1",
        }
    )

    event = rec.events[0]
    assert isinstance(event, ToolEndEvent)
    assert event.event_type == EventType.TOOL_END
    assert event.is_error
    assert event.error_message == "Command exited with non-zero status code 1"


def test_tool_payloads_inside_subagent_carry_agent_name():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s1",
            "tool_name": "Read",
            "tool_input": {"file_path": "/skills/cypher/SKILL.md"},
            "tool_use_id": "tu-1",
            "agent_id": "agent-1",
        }
    )
    adapter.handle_payload(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s1",
            "tool_name": "Read",
            "tool_response": "skill body",
            "tool_use_id": "tu-1",
            "agent_id": "agent-1",
        }
    )

    tool_start, tool_end = rec.events
    assert isinstance(tool_start, ToolStartEvent)
    assert isinstance(tool_end, ToolEndEvent)
    assert tool_start.agent_name == "agent-1"
    assert tool_end.agent_name == "agent-1"


def test_subagent_payloads_emit_agent_events():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(
        {
            "hook_event_name": "SubagentStart",
            "session_id": "s1",
            "agent_id": "agent-1",
            "agent_type": "Explore",
        }
    )
    adapter.handle_payload(
        {
            "hook_event_name": "SubagentStop",
            "session_id": "s1",
            "agent_id": "agent-1",
            "agent_type": "Explore",
            "last_assistant_message": "Done",
        }
    )

    assert [event.event_type for event in rec.events] == [EventType.AGENT_START, EventType.AGENT_END]
    agent_start, agent_end = rec.events
    assert isinstance(agent_start, AgentStartEvent)
    assert isinstance(agent_end, AgentEndEvent)
    assert agent_start.agent_name == "agent-1"
    assert agent_end.output == "Done"


def test_session_end_hook_ends_the_session():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    ClaudeCodeHooksAdapter(link).handle_payload({"hook_event_name": "SessionEnd", "session_id": "s1", "reason": "exit"})

    (session_end,) = rec.events
    assert session_end.event_type == EventType.SESSION_END


def test_tool_results_record_their_text():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)
    adapter = ClaudeCodeHooksAdapter(link)
    base = {"hook_event_name": "PostToolUse", "session_id": "s1"}

    adapter.handle_payload(
        {
            **base,
            "tool_name": "Bash",
            "tool_use_id": "t1",
            "tool_response": {"stdout": "a.py", "stderr": "", "interrupted": False},
        }
    )
    adapter.handle_payload(
        {
            **base,
            "tool_name": "Read",
            "tool_use_id": "t2",
            "tool_response": {"type": "text", "file": {"filePath": "a.py", "content": "print(1)"}},
        }
    )
    adapter.handle_payload({**base, "tool_name": "Glob", "tool_use_id": "t3", "tool_response": {"filenames": ["a.py"]}})

    bash, read, glob = rec.events
    assert isinstance(bash, ToolEndEvent)
    assert isinstance(read, ToolEndEvent)
    assert isinstance(glob, ToolEndEvent)
    assert bash.result == "a.py"
    assert read.result == "print(1)"
    assert glob.result == {"filenames": ["a.py"]}


def test_stop_ends_the_turn_with_the_reply_and_keeps_the_session_open():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    # Stop fires after every turn, so it must never end the session.
    payload = {"hook_event_name": "Stop", "session_id": "s1", "last_assistant_message": "Done."}
    adapter = ClaudeCodeHooksAdapter(link)
    adapter.handle_payload(payload)

    reply, turn_end = rec.events
    assert isinstance(reply, MessageEvent)
    assert reply.role == "assistant"
    assert reply.content == "Done."
    assert turn_end.event_type == EventType.TURN_END
    assert all(event.event_type != EventType.SESSION_END for event in rec.events)
    assert PLUGIN.response_for_payload(payload) == {"continue": True}


def test_stop_records_the_turns_reply_before_the_turn_end():
    """The reply is the answer recall needs; the turn end that follows spawns its embedding."""
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    ClaudeCodeHooksAdapter(link).handle_payload(
        {"hook_event_name": "Stop", "session_id": "s1", "last_assistant_message": "We deploy on Thursdays."}
    )

    assert [event.event_type for event in rec.events] == [EventType.MESSAGE, EventType.TURN_END]
    reply = rec.events[0]
    assert isinstance(reply, MessageEvent)
    assert (reply.session_id, reply.role, reply.content) == ("s1", "assistant", "We deploy on Thursdays.")
    assert "last_assistant_message" not in reply.metadata


def test_stop_without_a_reply_records_only_the_turn_end():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)

    ClaudeCodeHooksAdapter(link).handle_payload(
        {"hook_event_name": "Stop", "session_id": "s1", "last_assistant_message": "  "}
    )

    assert [event.event_type for event in rec.events] == [EventType.TURN_END]


def test_payload_without_a_session_id_emits_nothing():
    link = AgentLink()
    rec = _RecordingConnector()
    link.add_connector(rec)
    adapter = ClaudeCodeHooksAdapter(link)
    tool_call = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "echo ok"}}

    assert adapter.handle_payload({**tool_call, "session_id": ""}) == []
    assert adapter.handle_payload(tool_call) == []
    assert rec.events == []


def test_build_hooks_config_uses_command_for_supported_hooks():
    config = PLUGIN.build_hooks_config("python hook.py")

    assert "SessionStart" in config
    assert "PreToolUse" in config
    assert "PostToolUseFailure" in config
    assert "matcher" not in config["SessionStart"][0]
    assert config["PreToolUse"][0]["matcher"] == "*"
    assert "matcher" not in config["Stop"][0]
    assert config["PreToolUse"][0]["hooks"][0]["command"] == "python hook.py"


def test_load_payload_requires_json_object():
    payload = load_payload(io.StringIO('{"hook_event_name": "Stop"}'))

    assert payload == {"hook_event_name": "Stop"}
