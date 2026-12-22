"""ActionsGraph: persist and query agent-session actions in Memgraph.

Graph Schema:
    Nodes:
        - (:Session) - LLM conversation sessions
        - (:Agent) - Subagent lifecycle (start/stop folded into one node)
        - (:Action) - Individual actions with labels for type (ToolCall, Message, etc.)

    Relationships:
        - (:Session)-[:HAS_ACTION]->(:Action) - top-level actions
        - (:Session)-[:HAS_AGENT]->(:Agent) - unconditional, every agent is session-reachable
        - (:Agent)-[:HAS_ACTION]->(:Action) - actions that happened inside that agent
        - (:Action)-[:SPAWNED]->(:Agent) - the tool call that spawned a subagent, when inferable
        - (:Action)-[:FOLLOWED_BY]->(:Action) - temporal sequence, scoped per-container
          (the Session's own chain, and each Agent's own separate chain)
        - (:Action)-[:PARENT_OF]->(:Action) - ToolResult/error back to its ToolCall
          (tool-call/result correlation; unrelated to subagent nesting)

    Tools are a property of the call (``tool_name``, ``is_mcp``, ``mcp_server``),
    not shared nodes: a per-tool node becomes a hub joining every session that
    ever called it, and nothing traverses it.
"""

from __future__ import annotations

import contextlib
import json
from datetime import datetime, timezone
from itertools import pairwise
from typing import Any, TypedDict

from memgraph_context_graph import graph_version
from memgraph_context_graph import session as session_node
from memgraph_toolbox.api.memgraph import Memgraph, merge_with_retry

from .models import (
    Action,
    ActionStatus,
    ActionType,
    Agent,
    ErrorEvent,
    Message,
    MessageRole,
    PermissionRequest,
    RateLimitEvent,
    Session,
    StructuredOutput,
    ToolCall,
    ToolResult,
    utc_timestamp,
)

#: The graph_version component whose epochs guard this package's part of the graph.
COMPONENT = "actions-graph"
#: The epoch from which writers keep each container's FOLLOWED_BY chain in timestamp order (see record_action).
CHAIN_EPOCH = 2


def _by_container(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    containers: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        containers.setdefault(row["container_id"], []).append(row)
    return containers


def _runs_in_order(actions: list[dict[str, Any]]) -> bool:
    """Whether one container's FOLLOWED_BY chain is a single line through all its actions in timestamp order.

    *actions* are rows of ``action_id``, ``stamp`` (a UTC timestamp), ``nexts``
    (the ids it is FOLLOWED_BY) and ``prevs`` (how many it follows).
    """
    nexts = {action["action_id"]: action["nexts"] for action in actions}
    heads = [action["action_id"] for action in actions if action["prevs"] == 0]
    if len(heads) != 1 or any(len(after) > 1 for after in nexts.values()):
        return False
    chain = [heads[0]]
    while nexts[chain[-1]] and len(chain) <= len(actions):
        chain.append(nexts[chain[-1]][0])
    if len(chain) != len(actions) or set(chain) != set(nexts):
        return False
    stamps = {action["action_id"]: action["stamp"] or "" for action in actions}
    return all(stamps[earlier] <= stamps[later] for earlier, later in pairwise(chain))


class _BaseActionKwargs(TypedDict):
    """Shape of the fields ``_row_to_action`` shares across every ``Action`` subclass.

    A closed key set (deliberately never ``action_type``) so splatting it into
    ``ToolCall(**base_kwargs, ...)`` etc. can't be misread as supplying that
    subclass-specific parameter, unlike a plain ``dict[str, <inferred union>]``.
    """

    action_id: str
    session_id: str
    timestamp: str
    status: ActionStatus
    duration_ms: int | None
    parent_action_id: str | None
    metadata: dict[str, Any]


#: The conversation turns: what the user and the assistant said, not tool traffic or system prompts.
_TURN_TYPES = (ActionType.USER_MESSAGE, ActionType.ASSISTANT_MESSAGE)


def _message_text(action: Action) -> str | None:
    """A turn's plain text, or None for anything that isn't a user or assistant message.

    Stored as its own property because ``properties`` is a JSON string that
    Cypher can't unpack, and both the full-text and the vector index need a
    plain property to cover. Content blocks contribute their ``text`` blocks only.
    """
    if not isinstance(action, Message) or action.action_type not in _TURN_TYPES:
        return None
    if isinstance(action.content, str):
        text = action.content
    else:
        text = "\n".join(
            block["text"]
            for block in action.content
            if block.get("type") == "text" and isinstance(block.get("text"), str)
        )
    return text or None


def _session_params(session: Session) -> dict[str, Any]:
    return {"session_id": session.session_id, **_session_fields(session)}


def _session_fields(session: Session) -> dict[str, Any]:
    """The Session Node properties actions-graph records, keyed as stored."""
    return {
        "started_at": session.started_at,
        "ended_at": session.ended_at,
        "status": session.status.value,
        "model": session.model,
        "total_cost_usd": session.total_cost_usd,
        "total_input_tokens": session.total_input_tokens,
        "total_output_tokens": session.total_output_tokens,
        "working_directory": session.working_directory,
        "git_branch": session.git_branch,
        "metadata": json.dumps(session.metadata),
    }


class ActionsGraph:
    """Store and query agent sessions, subagents, and their actions in Memgraph."""

    def __init__(self, memgraph: Memgraph | None = None, **kwargs: Any):
        """Initialize ActionsGraph.

        Args:
            memgraph: An existing Memgraph client instance. If not provided,
                      a new one is created using kwargs / environment variables.
            **kwargs: Forwarded to Memgraph() when memgraph is None.
        """
        self._db = memgraph or Memgraph(**kwargs)
        # Claude Code names the subagent-launching tool "Agent"; other surfaces call it "Task".
        self.agent_spawning_tool_names: set[str] = {"Agent", "Task"}

    # ------------------------------------------------------------------
    # Schema setup
    # ------------------------------------------------------------------

    @property
    def db(self) -> Memgraph:
        """The Memgraph client this graph reads and writes through, for Cypher this class does not wrap."""
        return self._db

    def setup(self) -> None:
        """Create the constraints and indexes, and bring a graph an older release wrote up to this one's shape.

        Raises the graph's writer epoch, so releases that would fork a
        FOLLOWED_BY chain stop writing, then repairs the chains they left
        (:meth:`repair_chains`). Safe to run again.

        Raises:
            RuntimeError: if the installed memgraph-context-graph doesn't know
                :data:`CHAIN_EPOCH`, so would turn this release away too.
        """
        session_node.setup(self._db)
        self._db.query("CREATE INDEX ON :Session(started_at);")
        self._db.query("CREATE INDEX ON :Session(status);")
        self._db.query("CREATE CONSTRAINT ON (a:Action) ASSERT a.action_id IS UNIQUE;")
        self._db.query("CREATE INDEX ON :Action(action_id);")
        self._db.query("CREATE INDEX ON :Action(timestamp);")
        self._db.query("CREATE INDEX ON :Action(action_type);")
        self._db.query("CREATE CONSTRAINT ON (a:Agent) ASSERT a.agent_id IS UNIQUE;")
        self._db.query("CREATE INDEX ON :Agent(agent_id);")
        self._db.query("CREATE INDEX ON :Agent(agent_type);")
        self._db.query("CREATE INDEX ON :Action(tool_name);")
        self._db.query("CREATE INDEX ON :Action(tool_use_id);")
        self._db.query("CREATE INDEX ON :Action(is_error);")
        self._raise_writer_epoch()
        self.repair_chains()

    def _raise_writer_epoch(self) -> None:
        """Turn away writers from before :data:`CHAIN_EPOCH`, whose FOLLOWED_BY writes would fork the chain.

        They append by arrival without taking the container's lock (see
        :meth:`record_action`), so beside this release's writers they fork the
        chain, and a fork moves with every action spliced in after it. Readers
        aren't turned away: an older one reads an ordered chain as well as an
        unordered one. A writer whose rules were cached before this ran stops
        once its cache expires (``graph_version.CHECK_INTERVAL``); the update it
        then needs runs :meth:`setup`, which repairs what it wrote meanwhile.

        Raises:
            RuntimeError: if the installed memgraph-context-graph doesn't know
                :data:`CHAIN_EPOCH`, so would turn this release away too.
        """
        if graph_version.known_epoch(COMPONENT) < CHAIN_EPOCH:
            raise RuntimeError(
                "actions-graph orders its FOLLOWED_BY chains from epoch "
                f"{CHAIN_EPOCH}, which the installed memgraph-context-graph doesn't know; "
                f"run {graph_version.UPDATE_COMMAND}"
            )
        # Only ever raised: a graph a later release moved further keeps its rule.
        self._db.query(
            """
            MERGE (schema:ContextGraphSchema {component: $component})
            SET schema.epoch = CASE WHEN coalesce(schema.epoch, 1) < $epoch THEN $epoch ELSE schema.epoch END,
                schema.min_writer_epoch = CASE WHEN coalesce(schema.min_writer_epoch, 0) < $epoch
                    THEN $epoch ELSE schema.min_writer_epoch END
            """,
            params={"component": COMPONENT, "epoch": CHAIN_EPOCH},
        )

    def repair_chains(self) -> int:
        """Rebuild every FOLLOWED_BY chain that isn't one line through its container's actions in timestamp order.

        Writers before :data:`CHAIN_EPOCH` linked each action after the last
        one written, so parallel hooks forked chains and late ones put actions
        out of order. A rebuilt chain orders its actions by timestamp, then by
        id; a chain already one line in timestamp order is left alone,
        so actions that tie keep the arrival order they were spliced in. Every
        stored timestamp is also put in UTC (:func:`utc_timestamp`), which the
        chain's string comparisons need. Safe to run again.

        Returns:
            How many chains were rebuilt.
        """
        offsets = self._db.query(
            """
            MATCH (a:Action) WHERE a.timestamp IS NOT NULL AND NOT a.timestamp ENDS WITH "+00:00"
            RETURN a.action_id AS action_id, a.timestamp AS stamp
            """
        )
        stamps = [
            {"action_id": row["action_id"], "stamp": utc_timestamp(row["stamp"])}
            for row in offsets
            if utc_timestamp(row["stamp"]) != row["stamp"]
        ]
        if stamps:
            self._db.query(
                "UNWIND $stamps AS row MATCH (a:Action {action_id: row.action_id}) SET a.timestamp = row.stamp",
                params={"stamps": stamps},
            )
        rebuilt = 0
        for label, key in (("Session", "session_id"), ("Agent", "agent_id")):
            rows = self._db.query(
                f"""
                MATCH (c:{label})-[:HAS_ACTION]->(a:Action)
                OPTIONAL MATCH (a)-[:FOLLOWED_BY]->(next:Action)
                OPTIONAL MATCH (prev:Action)-[:FOLLOWED_BY]->(a)
                RETURN c.{key} AS container_id, a.action_id AS action_id, a.timestamp AS stamp,
                       collect(DISTINCT next.action_id) AS nexts, count(DISTINCT prev) AS prevs
                """
            )
            for container_id, actions in _by_container(rows).items():
                if _runs_in_order(actions):
                    continue
                # The order is read under the container's lock, as in record_action, not taken from the rows
                # above: an action spliced in since they were read would lose its links and not be relinked.
                self._db.query(
                    f"""
                    MATCH (c:{label} {{{key}: $container_id}})
                    SET c.{key} = c.{key}
                    WITH c
                    OPTIONAL MATCH (c)-[:HAS_ACTION]->(:Action)-[old:FOLLOWED_BY]->(:Action)
                    DELETE old
                    WITH DISTINCT c
                    MATCH (c)-[:HAS_ACTION]->(a:Action)
                    WITH a ORDER BY coalesce(a.timestamp, ""), a.action_id
                    WITH collect(a) AS actions
                    UNWIND range(0, size(actions) - 2) AS i
                    WITH actions[i] AS prev, actions[i + 1] AS next
                    CREATE (prev)-[:FOLLOWED_BY]->(next)
                    """,
                    params={"container_id": container_id},
                )
                rebuilt += 1
        return rebuilt

    def drop(self) -> None:
        """Remove the uniqueness constraints this class creates; the Session Node's is shared, so it stays."""
        with contextlib.suppress(Exception):
            self._db.query("DROP CONSTRAINT ON (a:Action) ASSERT a.action_id IS UNIQUE;")
        with contextlib.suppress(Exception):
            self._db.query("DROP CONSTRAINT ON (a:Agent) ASSERT a.agent_id IS UNIQUE;")

    def clear(self) -> None:
        """Remove all session and action data from the graph."""
        self._db.query("MATCH (n) WHERE n:Session OR n:Agent OR n:Action DETACH DELETE n;")

    # An Agent belongs to one session unless an SDK adapter names it by a name every run
    # shares (``agent.name``), and its Actions carry no session id; so only an Agent no
    # other Session reaches is this session's, along with everything under it.
    _OWNED_AGENTS = """
        MATCH (s:Session {session_id: $session_id})-[:HAS_AGENT]->(agent:Agent)
        WHERE NOT EXISTS {
            MATCH (other:Session)-[:HAS_AGENT]->(agent) WHERE other.session_id <> $session_id
        }
    """

    def owned_action_ids(self, session_id: str) -> list[str]:
        """The ``action_id`` of every Action that is *session_id*'s alone: its own, and its unshared Agents'."""
        rows = self._db.query(
            f"""
            MATCH (:Session {{session_id: $session_id}})-[:HAS_ACTION]->(a:Action)
            RETURN a.action_id AS id
            UNION
            {self._OWNED_AGENTS}
            MATCH (agent)-[:HAS_ACTION]->(a:Action)
            RETURN a.action_id AS id
            """,
            params={"session_id": session_id},
        )
        return [row["id"] for row in rows]

    def forget_session(self, session_id: str) -> dict[str, int]:
        """Delete *session_id*'s Actions and the Agents only it reaches, with their Actions.

        An Agent another session also reaches stays, with every Action under it.
        The Session Node itself is left for ``memgraph_context_graph.session.delete``.

        Returns:
            How many ``actions`` and ``agents`` went, and how many ``shared_agents`` stayed.
        """
        actions = self._db.query(
            """
            MATCH (:Session {session_id: $session_id})-[:HAS_ACTION]->(a:Action)
            DETACH DELETE a
            RETURN count(*) AS n
            """,
            params={"session_id": session_id},
        )
        owned = self._db.query(
            f"""
            {self._OWNED_AGENTS}
            OPTIONAL MATCH (agent)-[:HAS_ACTION]->(nested:Action)
            WITH agent, collect(nested) AS nested
            FOREACH (a IN nested | DETACH DELETE a)
            WITH agent, size(nested) AS actions
            DETACH DELETE agent
            RETURN count(agent) AS agents, sum(actions) AS actions
            """,
            params={"session_id": session_id},
        )
        shared = self._db.query(
            "MATCH (:Session {session_id: $session_id})-[:HAS_AGENT]->(agent:Agent) RETURN count(agent) AS n",
            params={"session_id": session_id},
        )
        agents, nested = (owned[0]["agents"], owned[0]["actions"] or 0) if owned else (0, 0)
        return {
            "actions": actions[0]["n"] + nested,
            "agents": agents,
            "shared_agents": shared[0]["n"] if shared else 0,
        }

    # ------------------------------------------------------------------
    # Session operations
    # ------------------------------------------------------------------

    def create_session(self, session: Session) -> Session:
        """Create a new session in the graph.

        Args:
            session: Session object to persist

        Returns:
            The persisted session
        """
        self._db.query(
            """
            CREATE (s:Session {
                session_id: $session_id,
                started_at: $started_at,
                ended_at: $ended_at,
                status: $status,
                model: $model,
                total_cost_usd: $total_cost_usd,
                total_input_tokens: $total_input_tokens,
                total_output_tokens: $total_output_tokens,
                working_directory: $working_directory,
                git_branch: $git_branch,
                metadata: $metadata
            })
            """,
            params=_session_params(session),
        )

        return session

    def ensure_session(self, session: Session) -> Session:
        """Create a session if missing, preserving an existing session.

        This is used by event connectors where concurrent first events for a
        session can arrive before an explicit session-start event.
        """
        session_node.ensure(self._db, session.session_id, **_session_fields(session))
        return session

    def record_session_start(self, session: Session) -> Session:
        """Create a session, or fill in its start fields if it already exists.

        A runtime can deliver a session's first prompt or tool event before
        its start event, and those events create the session without start
        details. Existing values win, except ``started_at``, which keeps the
        earliest timestamp seen.
        """
        session_node.ensure(self._db, session.session_id, **_session_fields(session))
        self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})
            SET s.started_at = CASE
                    WHEN s.started_at IS NULL OR $started_at < s.started_at THEN $started_at
                    ELSE s.started_at
                END,
                s.model = coalesce(s.model, $model),
                s.working_directory = coalesce(s.working_directory, $working_directory),
                s.git_branch = coalesce(s.git_branch, $git_branch)
            """,
            params=_session_params(session),
        )
        return session

    def find_unanswered_tool_call(self, session_id: str, tool_name: str) -> str | None:
        """Return the oldest ToolCall of *tool_name* in a session that has no result yet.

        Used to link a ToolResult to its call when the runtime sends no
        tool-call id. Oldest-first pairs parallel calls of one tool in the
        order they started.
        """
        rows = self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})
            OPTIONAL MATCH (s)-[:HAS_ACTION]->(direct:Action:ToolCall {tool_name: $tool_name})
            OPTIONAL MATCH (s)-[:HAS_AGENT]->(:Agent)-[:HAS_ACTION]->(nested:Action:ToolCall {tool_name: $tool_name})
            WITH collect(direct) + collect(nested) AS calls
            UNWIND calls AS call
            WITH call WHERE NOT (call)-[:PARENT_OF]->(:ToolResult)
            RETURN call.action_id AS action_id
            ORDER BY call.timestamp ASC
            LIMIT 1
            """,
            params={"session_id": session_id, "tool_name": tool_name},
        )
        return rows[0]["action_id"] if rows else None

    def get_session(self, session_id: str) -> Session | None:
        """Retrieve a session by ID.

        Args:
            session_id: Unique session identifier

        Returns:
            Session object or None if not found
        """
        rows = self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})
            RETURN s.session_id AS session_id,
                   s.started_at AS started_at,
                   s.ended_at AS ended_at,
                   s.status AS status,
                   s.model AS model,
                   s.total_cost_usd AS total_cost_usd,
                   s.total_input_tokens AS total_input_tokens,
                   s.total_output_tokens AS total_output_tokens,
                   s.working_directory AS working_directory,
                   s.git_branch AS git_branch,
                   s.metadata AS metadata
            """,
            params={"session_id": session_id},
        )

        if not rows:
            return None

        row = rows[0]
        return self._row_to_session(row)

    def end_session(
        self,
        session_id: str,
        *,
        status: ActionStatus = ActionStatus.COMPLETED,
        total_cost_usd: float | None = None,
        total_input_tokens: int | None = None,
        total_output_tokens: int | None = None,
    ) -> Session | None:
        """Mark a session as ended.

        Args:
            session_id: Session to end
            status: Final status
            total_cost_usd: Total cost in USD
            total_input_tokens: Total input tokens
            total_output_tokens: Total output tokens

        Returns:
            Updated session or None if not found
        """
        ended_at = datetime.now(timezone.utc).isoformat()

        sets = ["s.ended_at = $ended_at", "s.status = $status"]
        params: dict[str, Any] = {
            "session_id": session_id,
            "ended_at": ended_at,
            "status": status.value,
        }

        if total_cost_usd is not None:
            sets.append("s.total_cost_usd = $total_cost_usd")
            params["total_cost_usd"] = total_cost_usd
        if total_input_tokens is not None:
            sets.append("s.total_input_tokens = $total_input_tokens")
            params["total_input_tokens"] = total_input_tokens
        if total_output_tokens is not None:
            sets.append("s.total_output_tokens = $total_output_tokens")
            params["total_output_tokens"] = total_output_tokens

        self._db.query(
            f"""
            MATCH (s:Session {{session_id: $session_id}})
            SET {", ".join(sets)}
            """,
            params=params,
        )

        return self.get_session(session_id)

    def list_sessions(
        self,
        *,
        limit: int = 100,
        status: ActionStatus | None = None,
    ) -> list[Session]:
        """List sessions with optional filtering.

        Args:
            limit: Maximum number of sessions to return
            status: Filter by status

        Returns:
            List of sessions ordered by start time (newest first)
        """
        where_clauses = []
        params: dict[str, Any] = {"limit": limit}

        if status:
            where_clauses.append("s.status = $status")
            params["status"] = status.value

        where_str = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        rows = self._db.query(
            f"""
            MATCH (s:Session)
            {where_str}
            RETURN s.session_id AS session_id,
                   s.started_at AS started_at,
                   s.ended_at AS ended_at,
                   s.status AS status,
                   s.model AS model,
                   s.total_cost_usd AS total_cost_usd,
                   s.total_input_tokens AS total_input_tokens,
                   s.total_output_tokens AS total_output_tokens,
                   s.working_directory AS working_directory,
                   s.git_branch AS git_branch,
                   s.metadata AS metadata
            ORDER BY s.started_at DESC
            LIMIT $limit
            """,
            params=params,
        )

        return [self._row_to_session(row) for row in rows]

    # ------------------------------------------------------------------
    # Agent operations
    # ------------------------------------------------------------------

    def start_agent(self, agent: Agent) -> Agent:
        """Start tracking a subagent as a first-class node.

        Creates the Agent node, links it unconditionally to its Session via
        HAS_AGENT (even if the spawning action can't be inferred -- keeping
        an ambiguous Agent reachable rather than orphaned), and attempts to
        link the specific Action that spawned it via SPAWNED, using the
        three-tier temporal-inference rule (open, agent-spawning tool calls
        in this session; disambiguated by matching agent_type against the
        candidate's tool_input; genuine ambiguity resolves to no link).

        Args:
            agent: Agent to persist

        Returns:
            The persisted agent
        """
        # Hook processes for one subagent's first events race to create it; none for a forgotten session.
        merge_with_retry(
            self._db,
            """
            OPTIONAL MATCH (forgotten:ForgottenSession {session_id: $session_id})
            WITH forgotten WHERE forgotten IS NULL
            MERGE (a:Agent {agent_id: $agent_id})
            ON CREATE SET
                a.agent_type = $agent_type,
                a.started_at = $started_at,
                a.status = $status,
                a.description = $description,
                a.metadata = $metadata
            ON MATCH SET
                a.agent_type = CASE WHEN coalesce(a.agent_type, '') = '' THEN $agent_type ELSE a.agent_type END,
                a.started_at = CASE
                    WHEN a.started_at IS NULL OR $started_at < a.started_at THEN $started_at
                    ELSE a.started_at
                END,
                a.description = CASE WHEN coalesce(a.description, '') = '' THEN $description ELSE a.description END,
                a.metadata = CASE WHEN coalesce(a.metadata, '{}') = '{}' THEN $metadata ELSE a.metadata END
            """,
            params={
                "session_id": agent.session_id,
                "agent_id": agent.agent_id,
                "agent_type": agent.agent_type,
                "started_at": agent.started_at,
                "status": agent.status.value,
                "description": agent.description,
                "metadata": json.dumps(agent.metadata),
            },
        )

        self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})
            MATCH (a:Agent {agent_id: $agent_id})
            MERGE (s)-[:HAS_AGENT]->(a)
            """,
            params={"session_id": agent.session_id, "agent_id": agent.agent_id},
        )

        spawning_action_id = self._infer_spawning_action(agent.session_id, agent.agent_type)
        if spawning_action_id:
            self._db.query(
                """
                MATCH (parent:Action {action_id: $action_id})
                MATCH (a:Agent {agent_id: $agent_id})
                MERGE (parent)-[:SPAWNED]->(a)
                """,
                params={"action_id": spawning_action_id, "agent_id": agent.agent_id},
            )

        return agent

    def ensure_agent(self, agent_id: str, session_id: str, *, agent_type: str = "", started_at: str) -> None:
        """Make sure a subagent's Agent node exists and hangs off its Session.

        For actions the runtime attributes to a subagent that arrive before (or
        without) its start event: hook processes run concurrently, and a start
        hook can fail or be lost. Without this, :meth:`record_action` finds no
        Agent and files the subagent's actions under the parent session,
        flattening the timeline. A later :meth:`start_agent` fills in what this
        couldn't know and still infers the spawning action.
        """
        merge_with_retry(
            self._db,
            """
            OPTIONAL MATCH (forgotten:ForgottenSession {session_id: $session_id})
            WITH forgotten WHERE forgotten IS NULL
            MERGE (a:Agent {agent_id: $agent_id})
            ON CREATE SET
                a.agent_type = $agent_type,
                a.started_at = $started_at,
                a.status = $status,
                a.description = '',
                a.metadata = '{}'
            WITH a
            MATCH (s:Session {session_id: $session_id})
            MERGE (s)-[:HAS_AGENT]->(a)
            """,
            params={
                "agent_id": agent_id,
                "session_id": session_id,
                "agent_type": agent_type,
                "started_at": started_at,
                "status": ActionStatus.IN_PROGRESS.value,
            },
        )

    def end_agent(
        self,
        agent_id: str,
        *,
        status: ActionStatus = ActionStatus.COMPLETED,
        last_assistant_message: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Agent | None:
        """Mark an agent as finished.

        Args:
            agent_id: Agent to end
            status: Final status
            last_assistant_message: Final assistant message/output
            metadata: Additional metadata to merge in (e.g. stop_hook_active)

        Returns:
            Updated agent or None if not found
        """
        ended_at = datetime.now(timezone.utc).isoformat()

        existing = self.get_agent(agent_id)
        merged_metadata = {**(existing.metadata if existing else {}), **(metadata or {})}

        self._db.query(
            """
            MATCH (a:Agent {agent_id: $agent_id})
            SET a.ended_at = $ended_at,
                a.status = $status,
                a.last_assistant_message = $last_assistant_message,
                a.metadata = $metadata
            """,
            params={
                "agent_id": agent_id,
                "ended_at": ended_at,
                "status": status.value,
                "last_assistant_message": last_assistant_message,
                "metadata": json.dumps(merged_metadata),
            },
        )

        return self.get_agent(agent_id)

    def get_agent(self, agent_id: str) -> Agent | None:
        """Retrieve an agent by ID.

        Args:
            agent_id: Unique agent identifier

        Returns:
            Agent object or None if not found
        """
        rows = self._db.query(
            """
            MATCH (a:Agent {agent_id: $agent_id})
            OPTIONAL MATCH (s:Session)-[:HAS_AGENT]->(a)
            RETURN a.agent_id AS agent_id,
                   a.agent_type AS agent_type,
                   s.session_id AS session_id,
                   a.started_at AS started_at,
                   a.ended_at AS ended_at,
                   a.status AS status,
                   a.description AS description,
                   a.last_assistant_message AS last_assistant_message,
                   a.metadata AS metadata
            """,
            params={"agent_id": agent_id},
        )
        if not rows:
            return None
        return self._row_to_agent(rows[0])

    def get_session_agents(self, session_id: str) -> list[Agent]:
        """Get all agents spawned within a session.

        Args:
            session_id: Session ID

        Returns:
            List of agents ordered by start time
        """
        rows = self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})-[:HAS_AGENT]->(a:Agent)
            RETURN a.agent_id AS agent_id,
                   a.agent_type AS agent_type,
                   s.session_id AS session_id,
                   a.started_at AS started_at,
                   a.ended_at AS ended_at,
                   a.status AS status,
                   a.description AS description,
                   a.last_assistant_message AS last_assistant_message,
                   a.metadata AS metadata
            ORDER BY a.started_at
            """,
            params={"session_id": session_id},
        )
        return [self._row_to_agent(row) for row in rows]

    def _infer_spawning_action(self, session_id: str, agent_type: str) -> str | None:
        """Infer which Action spawned a new Agent (the three-tier rule).

        Tier 1: filter open tool calls (no PostToolUse yet, not already linked
        to another Agent via SPAWNED) by agent-spawning tool name, anywhere in
        the session -- directly under it or inside another Agent.
        Tier 2: if more than one is open, disambiguate by matching this
        Agent's agent_type against each candidate's tool_input subagent_type.
        Tier 3: genuine ambiguity (still more than one match) returns None
        rather than guessing.
        """
        rows = self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})
            OPTIONAL MATCH (s)-[:HAS_ACTION]->(direct:Action:ToolCall)
            OPTIONAL MATCH (s)-[:HAS_AGENT]->(:Agent)-[:HAS_ACTION]->(nested:Action:ToolCall)
            WITH collect(DISTINCT direct) + collect(DISTINCT nested) AS calls
            UNWIND calls AS call
            WITH DISTINCT call
            WHERE call.tool_name IN $spawn_tool_names
            OPTIONAL MATCH (call)-[:PARENT_OF]->(has_result:Action:ToolResult)
            OPTIONAL MATCH (call)-[:SPAWNED]->(has_spawned:Agent)
            WITH call, has_result, has_spawned
            WHERE has_result IS NULL AND has_spawned IS NULL
            RETURN call.action_id AS action_id, call.timestamp AS timestamp, call.properties AS properties
            ORDER BY call.timestamp DESC
            """,
            params={"session_id": session_id, "spawn_tool_names": list(self.agent_spawning_tool_names)},
        )

        if not rows:
            return None
        if len(rows) == 1:
            return rows[0]["action_id"]

        # Tier 2: disambiguate by matching agent_type against tool_input.subagent_type
        matches = []
        for row in rows:
            props = json.loads(row["properties"]) if row.get("properties") else {}
            tool_input = props.get("tool_input")
            if isinstance(tool_input, dict) and tool_input.get("subagent_type") == agent_type:
                matches.append(row["action_id"])

        if len(matches) == 1:
            return matches[0]

        # Tier 3: genuine ambiguity -- an honest null, never a guess
        return None

    def _agent_exists(self, agent_id: str) -> bool:
        rows = self._db.query(
            "MATCH (a:Agent {agent_id: $agent_id}) RETURN count(a) AS c",
            params={"agent_id": agent_id},
        )
        return bool(rows and rows[0]["c"] > 0)

    # ------------------------------------------------------------------
    # Action operations
    # ------------------------------------------------------------------

    def record_action(self, action: Action, *, container_agent_id: str | None = None) -> Action:
        """Record an action in the graph.

        Creates the action node, links it to its container, and puts it into
        that container's FOLLOWED_BY chain by timestamp, not by when it
        arrives, all in one transaction. Hooks don't write in the order things
        happened: parallel tool calls run theirs at once, and a hook run in the
        background can land after the next one. So the action goes after the
        latest action stamped no later than it (after any it ties with, keeping
        arrival order for a tie), and before whatever followed that one; first
        in the chain if nothing is earlier. Its timestamp is stored in UTC.

        An action whose action_id is already stored (the same event delivered
        twice) is not recorded again, and nothing is recorded when the
        container doesn't exist.

        Args:
            action: Action to record
            container_agent_id: Links the action under this Agent (and its
                FOLLOWED_BY chain) when that Agent node exists; otherwise under
                the Session. Some adapters (e.g. OpenAI Agents SDK) name every
                running agent, not only real subagents, so a missing Agent
                falls back rather than dropping the link.

        Returns:
            The recorded action
        """
        container_agent_id = (
            container_agent_id if container_agent_id and self._agent_exists(container_agent_id) else None
        )
        type_labels = self._get_type_labels(action)
        labels_str = ":Action" + "".join(f":{lbl}" for lbl in type_labels)

        props = self._action_to_props(action)

        # Promoted fields: first-class node properties for graph traversal
        _tool_name: str | None = props.get("tool_name") or getattr(action, "tool_name", None)
        # Promoted so other components can join on the harness's own id for the call
        # (resources-graph links a Touch to the ToolCall that fetched it).
        _tool_use_id: str | None = props.get("tool_use_id") or None
        _is_error: bool = bool(getattr(action, "is_error", False))
        _is_mcp: bool = bool(getattr(action, "is_mcp", False))
        _mcp_server: str | None = getattr(action, "mcp_server", None)
        text = _message_text(action)

        if container_agent_id:
            label, key, container_id = "Agent", "agent_id", container_agent_id
        else:
            label, key, container_id = "Session", "session_id", action.session_id
        created = merge_with_retry(
            self._db,
            self._RECORD_ACTION.format(label=label, key=key, labels=labels_str),
            params={
                "container_id": container_id,
                "session_id": action.session_id,
                "action_id": action.action_id,
                "action_type": action.action_type.value,
                "timestamp": utc_timestamp(action.timestamp),
                "status": action.status.value,
                "duration_ms": action.duration_ms,
                "parent_action_id": action.parent_action_id,
                "metadata": json.dumps(action.metadata),
                "tool_name": _tool_name,
                "tool_use_id": _tool_use_id,
                "is_error": _is_error,
                "is_mcp": _is_mcp,
                "mcp_server": _mcp_server,
                "text": text,
                "properties": json.dumps(props),
            },
        )
        if not created:
            return action

        if action.parent_action_id:
            self._db.query(
                """
                MATCH (parent:Action {action_id: $parent_id})
                MATCH (child:Action {action_id: $child_id})
                MERGE (parent)-[:PARENT_OF]->(child)
                """,
                params={"parent_id": action.parent_action_id, "child_id": action.action_id},
            )

        return action

    # Creating the action, linking it under its container and splicing it into the
    # chain are one transaction. Nothing ever sees an action outside its container
    # (forgetting a session, which deletes by HAS_ACTION, would miss it, and a
    # redelivery would find it stored and stop), nor in its container but not yet in
    # the chain (another writer would take it for the tail).
    #
    # Writers into one container also run one at a time, or each splices against a
    # snapshot missing the other's action and the chain forks. Memgraph lets two
    # transactions add edges to one node, but aborts the second of two that set its
    # property, even to the value it has: so the container's key is set to itself
    # first, and the driver's managed transaction retries the aborted writer after
    # the first commits, when it sees the other's action.
    #
    # A forgotten session's late events (a hook still running when it was forgotten)
    # leave no Action behind, holding text nothing would ever delete. An action_id
    # names the event it came from, so one already stored means the event was
    # delivered twice. Timestamps are UTC (`utc_timestamp`), so comparing them as
    # strings compares instants. The container label, key and action labels are
    # fixed strings; every value is a parameter.
    _RECORD_ACTION = """
        MATCH (c:{label} {{{key}: $container_id}})
        SET c.{key} = c.{key}
        WITH c
        OPTIONAL MATCH (forgotten:ForgottenSession {{session_id: $session_id}})
        OPTIONAL MATCH (existing:Action {{action_id: $action_id}})
        WITH c, forgotten, existing WHERE forgotten IS NULL AND existing IS NULL
        CREATE (curr{labels} {{
            action_id: $action_id,
            action_type: $action_type,
            timestamp: $timestamp,
            status: $status,
            duration_ms: $duration_ms,
            parent_action_id: $parent_action_id,
            metadata: $metadata,
            tool_name: $tool_name,
            tool_use_id: $tool_use_id,
            is_error: $is_error,
            is_mcp: $is_mcp,
            mcp_server: $mcp_server,
            text: $text,
            properties: $properties
        }})
        CREATE (c)-[:HAS_ACTION]->(curr)
        WITH c, curr
        OPTIONAL MATCH (c)-[:HAS_ACTION]->(p:Action)
        WHERE p <> curr AND p.timestamp <= curr.timestamp
        OPTIONAL MATCH (p)-[:FOLLOWED_BY]->(after_p:Action)
        WITH c, curr, p, after_p
        ORDER BY CASE WHEN after_p IS NULL OR after_p.timestamp > curr.timestamp THEN 0 ELSE 1 END,
                 p.timestamp DESC
        WITH c, curr, collect(p)[0] AS pred
        OPTIONAL MATCH (c)-[:HAS_ACTION]->(head:Action)
        WHERE pred IS NULL AND head <> curr AND NOT (:Action)-[:FOLLOWED_BY]->(head)
        WITH curr, pred, head
        ORDER BY head.timestamp
        WITH curr, pred, collect(head)[0] AS head
        OPTIONAL MATCH (pred)-[old:FOLLOWED_BY]->(succ:Action)
        WITH curr, pred, old, coalesce(succ, head) AS next
        DELETE old
        FOREACH (_ IN CASE WHEN pred IS NULL THEN [] ELSE [1] END | MERGE (pred)-[:FOLLOWED_BY]->(curr))
        FOREACH (_ IN CASE WHEN next IS NULL THEN [] ELSE [1] END | MERGE (curr)-[:FOLLOWED_BY]->(next))
        RETURN DISTINCT curr.action_id AS action_id
    """

    def record_tool_call(
        self,
        session_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str | None = None,
        **kwargs: Any,
    ) -> ToolCall:
        """Convenience method to record a tool call.

        Args:
            session_id: Session ID
            tool_name: Name of the tool
            tool_input: Tool input parameters
            tool_use_id: Optional tool use ID for correlation
            **kwargs: Additional ToolCall fields

        Returns:
            The recorded ToolCall
        """
        action = ToolCall(
            session_id=session_id,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_use_id=tool_use_id,
            **kwargs,
        )
        self.record_action(action)
        return action

    def record_tool_result(
        self,
        session_id: str,
        tool_use_id: str,
        tool_name: str,
        content: str | list[dict[str, Any]] | None = None,
        is_error: bool = False,
        error_message: str | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        """Convenience method to record a tool result.

        Args:
            session_id: Session ID
            tool_use_id: ID of the tool call
            tool_name: Name of the tool
            content: Result content
            is_error: Whether the execution failed
            error_message: Error message if failed
            **kwargs: Additional ToolResult fields

        Returns:
            The recorded ToolResult
        """
        action = ToolResult(
            session_id=session_id,
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            content=content,
            is_error=is_error,
            error_message=error_message,
            **kwargs,
        )
        self.record_action(action)
        return action

    def record_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str | list[dict[str, Any]],
        **kwargs: Any,
    ) -> Message:
        """Convenience method to record a message.

        Args:
            session_id: Session ID
            role: Message role (user, assistant, system)
            content: Message content
            **kwargs: Additional Message fields

        Returns:
            The recorded Message
        """
        action = Message(
            session_id=session_id,
            role=role,
            content=content,
            **kwargs,
        )
        self.record_action(action)
        return action

    def get_action(self, action_id: str) -> Action | None:
        """Retrieve an action by ID.

        Args:
            action_id: Unique action identifier

        Returns:
            Action object or None if not found
        """
        rows = self._db.query(
            """
            MATCH (a:Action {action_id: $action_id})
            OPTIONAL MATCH (s:Session)-[:HAS_ACTION]->(a)
            RETURN a.action_id AS action_id,
                   s.session_id AS session_id,
                   a.action_type AS action_type,
                   a.timestamp AS timestamp,
                   a.status AS status,
                   a.duration_ms AS duration_ms,
                   a.parent_action_id AS parent_action_id,
                   a.metadata AS metadata,
                   a.tool_name AS tool_name,
                   a.is_error AS is_error,
                   a.is_mcp AS is_mcp,
                   a.properties AS properties,
                   labels(a) AS labels
            """,
            params={"action_id": action_id},
        )

        if not rows:
            return None

        return self._row_to_action(rows[0])

    def get_session_actions(
        self,
        session_id: str,
        *,
        action_type: ActionType | None = None,
        limit: int = 1000,
    ) -> list[Action]:
        """Get all actions for a session, including those inside subagents.

        Every Agent is directly session-reachable via HAS_AGENT, so this
        traverses both the session's own top-level actions and each agent's
        actions -- at any nesting depth, since a nested agent still gets its
        own direct HAS_AGENT from the session rather than chaining through
        its spawning agent (a flat single-hop match here would silently drop
        all subagent activity).

        Args:
            session_id: Session ID
            action_type: Filter by action type
            limit: Maximum number of actions

        Returns:
            List of actions ordered by timestamp
        """
        params: dict[str, Any] = {"session_id": session_id, "limit": limit}
        where_str = ""

        if action_type:
            where_str = "WHERE a.action_type = $action_type"
            params["action_type"] = action_type.value

        rows = self._db.query(
            f"""
            MATCH (s:Session {{session_id: $session_id}})
            OPTIONAL MATCH (s)-[:HAS_ACTION]->(direct:Action)
            OPTIONAL MATCH (s)-[:HAS_AGENT]->(:Agent)-[:HAS_ACTION]->(nested:Action)
            WITH s, collect(DISTINCT direct) + collect(DISTINCT nested) AS actions
            UNWIND actions AS a
            WITH s, a
            {where_str}
            RETURN s.session_id AS session_id,
                   a.action_id AS action_id,
                   a.action_type AS action_type,
                   a.timestamp AS timestamp,
                   a.status AS status,
                   a.duration_ms AS duration_ms,
                   a.parent_action_id AS parent_action_id,
                   a.metadata AS metadata,
                   a.tool_name AS tool_name,
                   a.is_error AS is_error,
                   a.is_mcp AS is_mcp,
                   a.properties AS properties,
                   labels(a) AS labels
            ORDER BY a.timestamp
            LIMIT $limit
            """,
            params=params,
        )

        return [self._row_to_action(row) for row in rows]

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------

    def get_tool_usage_stats(
        self,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Get tool usage statistics.

        Args:
            session_id: Optional session filter

        Returns:
            List of tool usage statistics
        """
        params: dict[str, Any] = {}
        if session_id:
            match_clause = "MATCH (s:Session {session_id: $session_id})-[:HAS_ACTION]->(a:Action:ToolCall)"
            params["session_id"] = session_id
        else:
            match_clause = "MATCH (a:Action:ToolCall)"

        rows = self._db.query(
            f"""
            {match_clause}
            RETURN a.tool_name AS tool_name,
                   a.is_mcp AS is_mcp,
                   a.mcp_server AS mcp_server,
                   count(a) AS call_count,
                   avg(a.duration_ms) AS avg_duration_ms,
                   sum(CASE WHEN a.status = 'failed' THEN 1 ELSE 0 END) AS error_count
            ORDER BY call_count DESC
            """,
            params=params,
        )

        return [dict(row) for row in rows]

    def get_action_sequence(
        self,
        session_id: str,
        *,
        include_content: bool = False,
    ) -> list[dict[str, Any]]:
        """Get the sequence of actions in a session.

        Args:
            session_id: Session ID
            include_content: Whether to include full action content

        Returns:
            List of actions in sequence with relationships
        """
        rows = self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})-[:HAS_ACTION]->(a:Action)
            RETURN a.action_id AS action_id,
                   a.action_type AS action_type,
                   a.timestamp AS timestamp,
                   a.status AS status,
                   a.properties AS properties
            ORDER BY a.timestamp
            """,
            params={"session_id": session_id},
        )
        followed_by = {
            row["action_id"]: row["next_action_id"]
            for row in self._db.query(
                """
                MATCH (s:Session {session_id: $session_id})-[:HAS_ACTION]->(a:Action)
                MATCH (a)-[:FOLLOWED_BY]->(next:Action)
                RETURN a.action_id AS action_id, next.action_id AS next_action_id
                """,
                params={"session_id": session_id},
            )
        }
        child_ids: dict[str, list[str]] = {}
        for row in self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})-[:HAS_ACTION]->(a:Action)
            MATCH (a)-[:PARENT_OF]->(child:Action)
            RETURN a.action_id AS action_id, child.action_id AS child_action_id
            """,
            params={"session_id": session_id},
        ):
            child_ids.setdefault(row["action_id"], []).append(row["child_action_id"])

        result = []
        for row in rows:
            item = {
                "action_id": row["action_id"],
                "action_type": row["action_type"],
                "timestamp": row["timestamp"],
                "status": row["status"],
                "next_action_id": followed_by.get(row["action_id"]),
                "child_action_ids": child_ids.get(row["action_id"], []),
            }
            if include_content:
                item["properties"] = json.loads(row["properties"]) if row["properties"] else {}
            result.append(item)

        return result

    def get_session_summary(self, session_id: str) -> dict[str, Any]:
        """Get a summary of a session.

        Args:
            session_id: Session ID

        Returns:
            Summary statistics for the session
        """
        rows = self._db.query(
            """
            MATCH (s:Session {session_id: $session_id})
            OPTIONAL MATCH (s)-[:HAS_ACTION]->(a:Action)
            RETURN s.session_id AS session_id,
                   s.started_at AS started_at,
                   s.ended_at AS ended_at,
                   s.status AS status,
                   s.model AS model,
                   s.total_cost_usd AS total_cost_usd,
                   s.total_input_tokens AS total_input_tokens,
                   s.total_output_tokens AS total_output_tokens,
                   count(a) AS action_count,
                   sum(CASE WHEN a.action_type = 'tool_call' THEN 1 ELSE 0 END) AS tool_call_count,
                   sum(CASE WHEN a.action_type = 'user_message' THEN 1 ELSE 0 END) AS user_message_count,
                   sum(CASE WHEN a.action_type = 'assistant_message' THEN 1 ELSE 0 END) AS assistant_message_count,
                   sum(CASE WHEN a.status = 'failed' THEN 1 ELSE 0 END) AS error_count
            """,
            params={"session_id": session_id},
        )

        if not rows:
            return {}

        row = rows[0]
        return {
            "session_id": row["session_id"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "status": row["status"],
            "model": row["model"],
            "total_cost_usd": row["total_cost_usd"],
            "total_input_tokens": row["total_input_tokens"],
            "total_output_tokens": row["total_output_tokens"],
            "action_count": row["action_count"],
            "tool_call_count": row["tool_call_count"],
            "user_message_count": row["user_message_count"],
            "assistant_message_count": row["assistant_message_count"],
            "error_count": row["error_count"],
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_type_labels(self, action: Action) -> list[str]:
        """Get additional labels for an action based on its type."""
        labels = []
        if isinstance(action, ToolCall):
            labels.append("ToolCall")
        elif isinstance(action, ToolResult):
            labels.append("ToolResult")
        elif isinstance(action, Message):
            labels.append("Message")
            labels.append(action.role.value.title() + "Message")
        elif isinstance(action, StructuredOutput):
            labels.append("StructuredOutput")
        elif isinstance(action, PermissionRequest):
            labels.append("PermissionRequest")
        elif isinstance(action, ErrorEvent):
            labels.append("ErrorEvent")
        elif isinstance(action, RateLimitEvent):
            labels.append("RateLimitEvent")
        return labels

    def _action_to_props(self, action: Action) -> dict[str, Any]:
        """Extract type-specific properties from an action."""
        props: dict[str, Any] = {}

        if isinstance(action, ToolCall):
            props["tool_input"] = action.tool_input
            props["tool_use_id"] = action.tool_use_id
            props["mcp_server"] = action.mcp_server
        elif isinstance(action, ToolResult):
            props["tool_use_id"] = action.tool_use_id
            props["content"] = action.content
            props["error_message"] = action.error_message
        elif isinstance(action, Message):
            props["role"] = action.role.value
            props["content"] = action.content
            props["message_id"] = action.message_id
            props["model"] = action.model
            props["usage"] = action.usage
        elif isinstance(action, StructuredOutput):
            props["output_type"] = action.output_type
            props["output_data"] = action.output_data
            props["schema"] = action.schema
            props["validation_passed"] = action.validation_passed
        elif isinstance(action, PermissionRequest):
            props["tool_input"] = action.tool_input
            props["decision"] = action.decision
            props["reason"] = action.reason
        elif isinstance(action, ErrorEvent):
            props["error_type"] = action.error_type
            props["error_message"] = action.error_message
            props["error_details"] = action.error_details
            props["recoverable"] = action.recoverable
        elif isinstance(action, RateLimitEvent):
            props["rate_limit_status"] = action.rate_limit_status
            props["rate_limit_type"] = action.rate_limit_type
            props["resets_at"] = action.resets_at
            props["utilization"] = action.utilization

        return props

    def _row_to_session(self, row: dict[str, Any]) -> Session:
        """Convert a database row to a Session object."""
        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return Session(
            session_id=row["session_id"],
            started_at=row["started_at"],
            ended_at=row.get("ended_at"),
            status=ActionStatus(row["status"]) if row.get("status") else ActionStatus.IN_PROGRESS,
            model=row.get("model"),
            total_cost_usd=row.get("total_cost_usd"),
            total_input_tokens=row.get("total_input_tokens", 0),
            total_output_tokens=row.get("total_output_tokens", 0),
            working_directory=row.get("working_directory"),
            git_branch=row.get("git_branch"),
            metadata=metadata or {},
        )

    def _row_to_agent(self, row: dict[str, Any]) -> Agent:
        """Convert a database row to an Agent object."""
        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return Agent(
            agent_id=row["agent_id"],
            agent_type=row.get("agent_type") or "",
            session_id=row.get("session_id") or "",
            started_at=row["started_at"],
            ended_at=row.get("ended_at"),
            status=ActionStatus(row["status"]) if row.get("status") else ActionStatus.IN_PROGRESS,
            description=row.get("description") or "",
            last_assistant_message=row.get("last_assistant_message"),
            metadata=metadata or {},
        )

    def _row_to_action(self, row: dict[str, Any]) -> Action:
        """Convert a database row to an Action object."""
        action_type = ActionType(row["action_type"])
        props = json.loads(row["properties"]) if row.get("properties") else {}
        metadata = json.loads(row["metadata"]) if row.get("metadata") else {}

        base_kwargs: _BaseActionKwargs = {
            "action_id": row["action_id"],
            "session_id": row.get("session_id") or "",
            "timestamp": row["timestamp"],
            "status": ActionStatus(row["status"]) if row.get("status") else ActionStatus.COMPLETED,
            "duration_ms": row.get("duration_ms"),
            "parent_action_id": row.get("parent_action_id"),
            "metadata": metadata,
        }

        if action_type == ActionType.TOOL_CALL:
            return ToolCall(
                **base_kwargs,
                tool_name=row.get("tool_name") or "",
                tool_input=props.get("tool_input", {}),
                tool_use_id=props.get("tool_use_id"),
                is_mcp=(row["is_mcp"] if row.get("is_mcp") is not None else props.get("is_mcp", False)),
                mcp_server=row.get("mcp_server") or props.get("mcp_server"),
            )
        elif action_type == ActionType.TOOL_RESULT:
            return ToolResult(
                **base_kwargs,
                tool_use_id=props.get("tool_use_id", ""),
                tool_name=row.get("tool_name") or "",
                content=props.get("content"),
                is_error=bool(row.get("is_error")),
                error_message=props.get("error_message"),
            )
        elif action_type in (
            ActionType.USER_MESSAGE,
            ActionType.ASSISTANT_MESSAGE,
            ActionType.SYSTEM_MESSAGE,
        ):
            role = MessageRole(props.get("role", "user"))
            return Message(
                **base_kwargs,
                role=role,
                content=props.get("content", ""),
                message_id=props.get("message_id"),
                model=props.get("model"),
                usage=props.get("usage"),
            )
        elif action_type == ActionType.STRUCTURED_OUTPUT:
            return StructuredOutput(
                **base_kwargs,
                output_type=props.get("output_type", ""),
                output_data=props.get("output_data"),
                schema=props.get("schema"),
                validation_passed=props.get("validation_passed", True),
            )
        elif action_type == ActionType.PERMISSION_REQUEST:
            return PermissionRequest(
                **base_kwargs,
                tool_name=row.get("tool_name") or "",
                tool_input=props.get("tool_input", {}),
                decision=props.get("decision"),
                reason=props.get("reason"),
            )
        elif action_type == ActionType.ERROR:
            return ErrorEvent(
                **base_kwargs,
                error_type=props.get("error_type", ""),
                error_message=props.get("error_message", ""),
                error_details=props.get("error_details"),
                recoverable=props.get("recoverable", True),
            )
        elif action_type == ActionType.RATE_LIMIT:
            return RateLimitEvent(
                **base_kwargs,
                rate_limit_status=props.get("rate_limit_status", ""),
                rate_limit_type=props.get("rate_limit_type"),
                resets_at=props.get("resets_at"),
                utilization=props.get("utilization"),
            )
        else:
            return Action(**base_kwargs, action_type=action_type)
