"""Declarative support for command-hook runtime adapters.

Runtime modules describe field aliases, event rules, hook responses, and hook
configuration in a :class:`RuntimeSpec`. This module owns the shared payload
dispatch, command-config rendering, and runtime registration so a new runtime
only declares what differs about it.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from memgraph_context_graph.adapters._identity import resolve_user_id
from memgraph_context_graph.adapters._text_file import write_text_keeping_newlines
from memgraph_context_graph.events import (
    AgentEndEvent,
    AgentStartEvent,
    MessageEvent,
    SessionEndEvent,
    SessionStartEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
)
from memgraph_context_graph.protocols import RuntimeAdapter
from memgraph_context_graph.tools import SESSION_CONTEXT_CHARS

if TYPE_CHECKING:
    from pathlib import Path

    from memgraph_context_graph.events import Event
    from memgraph_context_graph.link import AgentLink

EventRule = Callable[["EventContext"], "Event | list[Event] | None"]
Installer = Callable[..., None]


@dataclass(frozen=True)
class FieldMap:
    """Aliases for common fields in command-hook payloads."""

    session_id: tuple[str, ...] = ("session_id", "sessionId")
    cwd: tuple[str, ...] = ("cwd",)
    model: tuple[str, ...] = ("model",)
    tool_name: tuple[str, ...] = ("tool_name", "toolName")
    tool_input: tuple[str, ...] = ("tool_input", "toolArgs", "tool_args")
    tool_result: tuple[str, ...] = (
        "tool_response",
        "tool_result",
        "toolResult",
        "tool_output",
        "toolOutput",
    )
    tool_use_id: tuple[str, ...] = ("tool_use_id", "toolUseId", "toolCallId")
    prompt: tuple[str, ...] = ("prompt",)
    agent_id: tuple[str, ...] = ("agent_id", "agentId", "subagent_id", "subagentId")
    agent_type: tuple[str, ...] = (
        "agent_type",
        "agentType",
        "agent_name",
        "agentName",
        "subagent_type",
        "subagentType",
    )
    reply: tuple[str, ...] = ("last_assistant_message",)


_ON_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class HookConfig:
    """Describe how a runtime represents and stores command hooks.

    ``path`` is ``None`` for a runtime whose hooks are installed by something
    other than a project-local JSON file (e.g. Claude Code's plugin).
    ``flat_hooks`` names events written with the flat layout even when
    ``layout`` is nested, for runtimes that only accept matcher groups on some
    events.
    ``windows_shell`` is the shell the runtime hands hook commands to on
    Windows. ``cmd.exe`` doesn't read POSIX single quotes, so a ``"cmd"``
    runtime's commands are quoted for it instead.
    """

    layout: Literal["nested", "flat"]
    path: str | None = None
    root_key: str = "hooks"
    version: int | None = None
    merge: bool = False
    timeout_key: str | None = "timeout"
    inject_event_name: bool = False
    matchers: Mapping[str, str] = field(default_factory=dict)
    flat_hooks: frozenset[str] = frozenset()
    windows_shell: Literal["posix", "cmd"] = "posix"


@dataclass(frozen=True)
class RuntimeSpec:
    """Declarative contract for one command-hook runtime.

    ``responses`` maps an event name to the JSON the runtime expects on stdout
    for it; events not listed get no output. ``event_aliases`` maps alternate
    spellings of an event name onto the canonical name used by ``rules`` and
    ``responses``. ``foreign_payload_keys`` are keys this runtime never sends;
    a payload carrying one came from another runtime reading this runtime's
    hook file, and is ignored. ``context_before_tool`` renders the stdout JSON
    that shows the model a line of context before a tool runs, leaving the call
    itself untouched; None where the runtime can't do that without denying or
    modifying the call. ``session_context`` renders the stdout JSON that puts
    the session-start text (memory index, where the user left off) in front of
    the model when ``session_context_event`` fires; None where no hook output
    reaches the model at session start. ``session_context_limit`` is how many
    characters of that text the runtime shows its model.
    """

    name: str
    source_sdk: str
    event_key: str
    hooks: tuple[str, ...]
    rules: Mapping[str, EventRule]
    metadata_keys: tuple[str, ...]
    config: HookConfig
    fields: FieldMap = FieldMap()
    responses: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    event_aliases: Mapping[str, str] = field(default_factory=dict)
    foreign_payload_keys: frozenset[str] = frozenset()
    probe_payload: Mapping[str, Any] = field(default_factory=dict)
    context_before_tool: Callable[[str], Mapping[str, Any]] | None = None
    session_context: Callable[[str], Mapping[str, Any]] | None = None
    session_context_event: str = "SessionStart"
    session_context_limit: int = SESSION_CONTEXT_CHARS

    def event_name(self, payload: Mapping[str, Any]) -> str:
        """Return *payload*'s canonical event name."""
        name = str(payload.get(self.event_key))
        return self.event_aliases.get(name, name)


@dataclass
class EventContext:
    """Resolved payload values supplied to a runtime's event rule."""

    spec: RuntimeSpec
    payload: dict[str, Any]
    session_id: str
    metadata: dict[str, Any]

    def value(self, field_name: str, default: Any = None) -> Any:
        """Return the first present alias for a common field."""
        aliases = getattr(self.spec.fields, field_name, (field_name,))
        for alias in aliases:
            if alias in self.payload:
                return self.payload[alias]
        return default

    def text(self, field_name: str, default: str = "") -> str:
        """Return a common field coerced to text, or *default* when missing or empty."""
        value = self.value(field_name)
        return default if value is None or value == "" else str(value)

    def optional_text(self, field_name: str) -> str | None:
        """Return a common field as text when present."""
        value = self.value(field_name)
        return None if value is None else str(value)

    def base(self) -> dict[str, Any]:
        """Return keyword arguments shared by every Event Protocol event."""
        return {
            "session_id": self.session_id,
            "source_sdk": self.spec.source_sdk,
            "metadata": self.metadata,
        }


class SpecAdapter(RuntimeAdapter):
    """Translate command-hook payloads using a :class:`RuntimeSpec`."""

    SPEC: RuntimeSpec

    def __init__(self, link: AgentLink, session_id: str | None = None) -> None:
        self._link = link
        self._session_id = session_id

    def get_runtime_hooks(self) -> dict[str, list[dict[str, Any]]]:
        """Return the runtime's hook configuration with its default command."""
        command = f"memgraph-context-graph hook run {self.SPEC.name}"
        return build_hooks_config(self.SPEC, command)

    def handle_payload(self, payload: dict[str, Any]) -> list[Event]:
        """Translate and emit every event described by *payload*.

        A payload naming no session (and no ``session_id`` given to the adapter)
        emits nothing: every event joins on its session, so it has nowhere to go.
        """
        rule = self.SPEC.rules.get(self.SPEC.event_name(payload))
        if rule is None or not self.SPEC.foreign_payload_keys.isdisjoint(payload):
            return []

        session_id = self._session_id or self._resolve_session_id(payload)
        if not session_id:
            return []
        context = EventContext(
            spec=self.SPEC,
            payload=payload,
            session_id=session_id,
            metadata=_metadata_from_payload(payload, self.SPEC.metadata_keys),
        )
        result = rule(context)
        events = result if isinstance(result, list) else ([] if result is None else [result])
        for event in events:
            self._link.emit(event)
        return events

    def _resolve_session_id(self, payload: dict[str, Any]) -> str:
        for key in self.SPEC.fields.session_id:
            value = payload.get(key)
            if value is not None and str(value):
                return str(value)
        return ""


def hook_specific_session_context(text: str) -> dict[str, Any]:
    """``SessionStart`` output that adds *text* to the model's context; Claude Code and Codex both read it."""
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}}


def pre_tool_use_context(text: str) -> dict[str, Any]:
    """``PreToolUse`` output that adds *text* to the model's context and leaves the call alone.

    Claude Code and Codex both accept it; it carries no ``permissionDecision``,
    so the tool runs as it would have. (Codex treats ``continue``/``stopReason``
    here as a failed hook run, so neither is added.)
    """
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": text}}


@dataclass(frozen=True)
class SpecPlugin:
    """Runtime registration (``RuntimeCLIPlugin``) derived from a :class:`RuntimeSpec`.

    ``init`` is ``None`` for a runtime with no project-local installer, which
    the CLI reports as "not implemented" (see ``RuntimeCLIPlugin``).
    ``native_memory`` is the harness's built-in memory, for runtimes whose
    memory Context Graph can replace (see ``memgraph_context_graph.memory_backend``).
    """

    spec: RuntimeSpec
    adapter_class: type[SpecAdapter]
    init: Installer | None = None
    native_memory: Any = None

    @property
    def name(self) -> str:
        """Return the runtime's registered name."""
        return self.spec.name

    @property
    def session_context_limit(self) -> int:
        """Return how many characters of session-start text the runtime shows its model."""
        return self.spec.session_context_limit

    @property
    def probe_payload(self) -> Mapping[str, Any]:
        """Return the payload ``doctor`` replays to smoke-test the runtime."""
        return self.spec.probe_payload

    def response_for_payload(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Return the JSON the runtime expects on stdout for *payload*, if any."""
        response = self.spec.responses.get(self.spec.event_name(payload))
        return None if response is None else dict(response)

    def context_before_tool_response(self, text: str) -> dict[str, Any] | None:
        """The stdout JSON that shows the model *text* before a tool runs; None where unsupported."""
        render = self.spec.context_before_tool
        return None if render is None else dict(render(text))

    def session_context_response(
        self, payload: Mapping[str, Any], text: Callable[[], str | None]
    ) -> dict[str, Any] | None:
        """The stdout JSON that shows the model ``text()`` at session start; None for any other payload.

        *text* is only called for this runtime's own session-start payload, since building it queries Memgraph.
        """
        render = self.spec.session_context
        if render is None or self.spec.event_name(payload) != self.spec.session_context_event:
            return None
        if self.spec.foreign_payload_keys & payload.keys():
            return None
        content = text()
        return dict(render(content)) if content else None

    def build_hooks_config(self, command: str, *, timeout: int = 30) -> dict[str, Any]:
        """Render the runtime's hook map using *command*."""
        return build_hooks_config(self.spec, command, timeout=timeout)


def json_hook_installer(spec: RuntimeSpec) -> Installer:
    """Return an ``init`` that writes *spec*'s project-local JSON hook file."""

    def init(
        project_dir: Path,
        connectors: list[str],
        *,
        hook_command: str | None = None,
        timeout: int = 30,
        force: bool = False,
    ) -> None:
        path = write_hook_config(spec, project_dir, connectors, hook_command=hook_command, timeout=timeout, force=force)
        print(f"Wrote {path}")

    return init


def build_hooks_config(spec: RuntimeSpec, command: str, *, timeout: int = 30) -> dict[str, list[dict[str, Any]]]:
    """Render the runtime-specific command-hook map for *spec*."""
    config: dict[str, list[dict[str, Any]]] = {}
    for hook_name in spec.hooks:
        hook_command = command
        if spec.config.inject_event_name:
            hook_command = f"{command} --event-name {_quote(hook_name, spec.config.windows_shell)}"
        command_entry: dict[str, Any] = {"command": hook_command, "type": "command"}
        if spec.config.timeout_key is not None:
            command_entry[spec.config.timeout_key] = timeout

        if spec.config.layout == "nested" and hook_name not in spec.config.flat_hooks:
            entry: dict[str, Any] = {"hooks": [command_entry]}
        else:
            entry = command_entry
        matcher = spec.config.matchers.get(hook_name)
        if matcher is not None:
            entry["matcher"] = matcher
        config[hook_name] = [entry]
    return config


def write_hook_config(
    spec: RuntimeSpec,
    project_dir: Path,
    connectors: list[str],
    *,
    hook_command: str | None = None,
    timeout: int = 30,
    force: bool = False,
) -> Path:
    """Write a runtime's project-local JSON hook configuration.

    Existing settings files are merged only when the runtime declares
    ``merge=True``: every hook entry this runtime's command didn't write is
    kept, and this runtime's own entries are replaced, so writing twice leaves
    one copy. Otherwise callers must pass ``force=True`` to replace the file.

    Raises:
        ValueError: if *spec* declares no config path, or an existing file to
            merge into is not a JSON object with an object-valued hook map.
        FileExistsError: if the file exists, is not mergeable, and *force* is false.
    """
    if spec.config.path is None:
        raise ValueError(f"{spec.name} has no project-local hook config file")
    config_path = project_dir / spec.config.path
    if config_path.exists() and not spec.config.merge and not force:
        raise FileExistsError(f"Refusing to overwrite existing {spec.name} config: {config_path} (pass force=True)")

    command = hook_command or hook_command_for(spec.name, connectors, windows_shell=spec.config.windows_shell)
    if hook_command is None and timeout != 30:
        from memgraph_context_graph.hooks.runner import deadline_for

        command = f"{command} --deadline {deadline_for(timeout):g}"
    hooks = build_hooks_config(spec, command, timeout=timeout)
    document: dict[str, Any]
    if config_path.exists() and spec.config.merge:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected a JSON object in {config_path}")
        document = loaded
    else:
        document = {}
    if spec.config.version is not None:
        document["version"] = spec.config.version
    existing_hooks = document.get(spec.config.root_key, {})
    if not isinstance(existing_hooks, dict):
        raise ValueError(f"Expected {spec.config.root_key!r} to be an object in {config_path}")
    merged = _without_own_entries(spec, existing_hooks)
    for event, entries in hooks.items():
        merged[event] = [*merged.get(event, []), *entries]
    document[spec.config.root_key] = merged

    config_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_keeping_newlines(config_path, json.dumps(document, indent=2) + "\n")
    return config_path


def has_hook_config(spec: RuntimeSpec, project_dir: Path) -> bool:
    """Whether *project_dir*'s hook file for *spec* holds an entry this runtime's command wrote."""
    hooks = _read_hooks(spec, project_dir)
    return hooks is not None and any(_is_own_entry(spec, entry) for entries in hooks.values() for entry in entries)


def remove_hook_config(spec: RuntimeSpec, project_dir: Path) -> bool:
    """Remove this runtime's entries from *project_dir*'s hook file, keeping everything else.

    A file left with nothing but an empty hook map (and ``version``) is deleted. Returns whether anything
    was removed.

    Raises:
        ValueError: if the file exists but isn't a JSON object with an object-valued hook map.
    """
    if not has_hook_config(spec, project_dir):
        return False
    config_path = project_dir / str(spec.config.path)
    document = json.loads(config_path.read_text(encoding="utf-8"))
    remaining = _without_own_entries(spec, document[spec.config.root_key])
    if remaining:
        document[spec.config.root_key] = remaining
    else:
        del document[spec.config.root_key]
    if set(document) <= {"version"}:
        config_path.unlink()
    else:
        write_text_keeping_newlines(config_path, json.dumps(document, indent=2) + "\n")
    return True


def _read_hooks(spec: RuntimeSpec, project_dir: Path) -> dict[str, list[Any]] | None:
    if spec.config.path is None:
        return None
    config_path = project_dir / spec.config.path
    if not config_path.is_file():
        return None
    document = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get(spec.config.root_key, {}), dict):
        raise ValueError(f"Expected a JSON object with an object {spec.config.root_key!r} in {config_path}")
    return {
        event: entries for event, entries in document.get(spec.config.root_key, {}).items() if isinstance(entries, list)
    }


def _without_own_entries(spec: RuntimeSpec, hooks: dict[str, Any]) -> dict[str, Any]:
    """*hooks* minus this runtime's own entries; events left empty are dropped."""
    kept: dict[str, Any] = {}
    for event, entries in hooks.items():
        if not isinstance(entries, list):
            kept[event] = entries
            continue
        others = [entry for entry in entries if not _is_own_entry(spec, entry)]
        if others:
            kept[event] = others
    return kept


def _is_own_entry(spec: RuntimeSpec, entry: Any) -> bool:
    """Whether a hook entry (flat, or a matcher group holding ``hooks``) runs this runtime's capture command."""
    marker = f"hook run {spec.name}"
    if isinstance(entry, dict) and isinstance(entry.get("hooks"), list):
        return any(_is_own_entry(spec, inner) for inner in entry["hooks"])
    return isinstance(entry, dict) and marker in str(entry.get("command", ""))


def hook_command_argv(runtime: str, connectors: list[str]) -> list[str]:
    """Build the installed hook command for *runtime* and *connectors* as argv."""
    executable = shutil.which("memgraph-context-graph")
    base = [executable] if executable else [sys.executable, "-m", "memgraph_context_graph.cli"]
    argv = [*base, "hook", "run", runtime]
    for connector in connectors:
        argv.extend(["--connector", connector])
    return argv


def hook_command_for(runtime: str, connectors: list[str], *, windows_shell: Literal["posix", "cmd"] = "posix") -> str:
    """Build the installed hook command for *runtime* and *connectors* as a shell string.

    On Windows a ``"cmd"`` *windows_shell* gets ``cmd.exe`` quoting, which
    leaves a path without spaces bare; elsewhere the command is POSIX-quoted.
    """
    argv = hook_command_argv(runtime, connectors)
    if _uses_cmd(windows_shell):
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def _uses_cmd(windows_shell: Literal["posix", "cmd"]) -> bool:
    return windows_shell == "cmd" and _ON_WINDOWS


def _quote(word: str, windows_shell: Literal["posix", "cmd"]) -> str:
    return subprocess.list2cmdline([word]) if _uses_cmd(windows_shell) else shlex.quote(word)


def _metadata_from_payload(payload: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: payload[key] for key in keys if key in payload and payload[key] is not None}


def event_user_id(context: EventContext) -> str | None:
    """Resolve the stable user identity for a session-start event."""
    return resolve_user_id(context.payload)


def string_or_none(value: Any) -> str | None:
    """Coerce *value* to text while preserving ``None``."""
    return None if value is None else str(value)


def extract_tool_result(tool_response: Any) -> tuple[Any, bool, str | None]:
    """Normalize common command-hook tool result shapes."""
    if not isinstance(tool_response, dict):
        return tool_response, False, None
    error = tool_response.get("error")
    exit_code = tool_response.get("exit_code", tool_response.get("exitCode"))
    is_error = bool(tool_response.get("is_error", False) or error or exit_code not in (None, 0))
    error_message = error or tool_response.get("stderr")
    result = tool_response.get(
        "content",
        tool_response.get(
            "llmContent", tool_response.get("text_result_for_llm", tool_response.get("textResultForLlm"))
        ),
    )
    if result is None:
        result = tool_response
    return result, is_error, string_or_none(error_message)


def session_start(context: EventContext) -> SessionStartEvent:
    """Default session-start rule: working directory, model, and user identity."""
    return SessionStartEvent(
        **context.base(),
        model=context.optional_text("model"),
        working_directory=context.optional_text("cwd"),
        user_id=event_user_id(context),
    )


def tool_start(context: EventContext) -> ToolStartEvent:
    """Default tool-start rule shared by every command-hook runtime."""
    return ToolStartEvent(
        **context.base(),
        tool_name=context.text("tool_name"),
        tool_input=context.value("tool_input"),
        tool_use_id=context.optional_text("tool_use_id"),
        agent_name=context.optional_text("agent_id"),
    )


def tool_end(context: EventContext) -> ToolEndEvent:
    """Default tool-end rule: normalize the result via :func:`extract_tool_result`."""
    result, is_error, error_message = extract_tool_result(context.value("tool_result"))
    return ToolEndEvent(
        **context.base(),
        tool_name=context.text("tool_name"),
        tool_use_id=context.optional_text("tool_use_id"),
        result=result,
        is_error=is_error,
        error_message=error_message,
        agent_name=context.optional_text("agent_id"),
    )


def tool_failure(context: EventContext, error_message: str | None) -> ToolEndEvent:
    """Tool-failure rule: a failed tool end carrying *error_message*, which each runtime sources differently."""
    return ToolEndEvent(
        **context.base(),
        tool_name=context.text("tool_name"),
        tool_use_id=context.optional_text("tool_use_id"),
        is_error=True,
        error_message=error_message,
        agent_name=context.optional_text("agent_id"),
    )


def agent_start(context: EventContext) -> AgentStartEvent:
    """Subagent-start rule: the agent is named by its id, falling back to its type."""
    agent_type = context.text("agent_type")
    return AgentStartEvent(**context.base(), agent_name=context.text("agent_id", agent_type), agent_type=agent_type)


def agent_end(context: EventContext) -> AgentEndEvent:
    """Subagent-stop rule: named as in :func:`agent_start`, with the subagent's final reply as its output."""
    agent_type = context.text("agent_type")
    return AgentEndEvent(
        **context.base(),
        agent_name=context.text("agent_id", agent_type),
        agent_type=agent_type,
        output=context.value("reply"),
    )


def session_end(context: EventContext) -> SessionEndEvent:
    """Session-end rule for runtimes whose payload carries no end status."""
    return SessionEndEvent(**context.base(), status="completed")


def turn_end(context: EventContext, *, reply: Any = None, reason: Any = None) -> list[Event]:
    """Default turn-end rule: the assistant's final reply, if any, then the turn end.

    Only the turn's final reply reaches a stop hook; text written before a tool
    call in the same turn is narration and is in no payload. A turn end never
    ends the session; runtimes with a session-end hook map that separately.
    """
    events: list[Event] = []
    text = string_or_none(reply)
    if text is not None and text.strip():
        # The reply is the message's content; a copy in its metadata would only double what is stored.
        metadata = {key: value for key, value in context.metadata.items() if value != reply}
        events.append(
            MessageEvent(
                session_id=context.session_id,
                source_sdk=context.spec.source_sdk,
                metadata=metadata,
                role="assistant",
                content=text,
            )
        )
    events.append(TurnEndEvent(**context.base(), reason=string_or_none(reason)))
    return events
