# AGENTS.md

Guidance for coding agents working in `memgraph/ai-toolkit`. Keep it in sync
with the codebase — update it in the same PR as the change that makes part
of it stale.

## What this repo is

Memgraph AI Toolkit — a `uv` workspace of independently-versioned Python
packages for building AI/agent applications on Memgraph: core DB utilities,
framework integrations (LangChain, MCP, LightRAG), a document-to-graph
pipeline, a SQL-to-graph migration agent, and **Context Graph**, a family of
components that turn coding-agent sessions (Claude Code, Codex, Copilot CLI,
Cursor, OpenCode, Antigravity CLI, Grok Build) into a queryable Memgraph graph.

## Repository layout

| Path | What it is |
|---|---|
| `memgraph-toolbox/` | Core Memgraph client/tooling. Dependency of nearly everything else here. |
| `integrations/langchain-memgraph/` | LangChain graph store, QA chain, toolkit. |
| `integrations/mcp-memgraph/` | MCP server exposing Memgraph to LLMs. |
| `integrations/lightrag-memgraph/` | LightRAG storage backends (KV/vector/doc-status/graph) on Memgraph. |
| `hygm/` | The general graph model (ontology) component, domain-free: node types with a hierarchy, properties and keys, relation types with `start_labels`/`end_labels`, its validation gate, the model file (format versions 1 and 2, JSON Schemas, conformance fixtures), profiles as a mechanism (a registry and the shape of each profile's settings; their meaning lives with their owners), mapping files binding a model's types to sources, the operations a model evolves by, OWL import and export, lint for the design guidelines, a `hygm` command line, and the Memgraph plan a model implies (`memgraph_plan`/`apply_plan`; the caller supplies the client). Knows no consumer: nothing in it mentions conversations, sessions or an extractor (`docs/contract.md`, 5.6). Not the same package as `agents/structured2graph`'s HyGM. `hygm/rust/` is a second implementation of the model layer (read, validate, resolve) as the `hygm` crate, for consumers that can't call Python; it runs the same conformance fixtures, so a contract change updates both in one PR (`cd hygm/rust && cargo test`). |
| `unstructured2graph/` | Chunks unstructured input (files/URLs/text) and runs entity/relation extraction through a pluggable `ExtractionBackend` (`GLiNER2Backend` by default -- local and LLM-free; `LightRAGBackend` retained -- LLM-based). Outside the Context Graph family but shares its testing conventions. Owns hygm's `extraction` and `conversation` profiles (`unstructured2graph.profile`: mention identity, value types, the speaker rule). |
| `agents/structured2graph/` | MySQL/Postgres → Memgraph migration agent, published as `structured2graph`. Has its own `.python-version` but resolves from the root `uv.lock`; run it with `cd agents/structured2graph && uv run structured2graph`. |
| `context-graph/` | The Context Graph family — see below. |
| `scripts/dev-memgraph.sh` | Local dev lifecycle: exploration Memgraph + isolated test Memgraph for the context-graph family and unstructured2graph. |
| `skills/release/SKILL.md` | Release process for every PyPI/Docker-published package. |

### The Context Graph family (`context-graph/`)

| Package | Role |
|---|---|
| `memgraph-context-graph` | Event hub. Normalizes runtime hooks / SDK activity into a shared Event Protocol and routes it to graph connectors. `memgraph_context_graph.sdk` makes Context Graph the memory of a Claude Agent SDK or OpenAI Agents SDK app, in-process (capture, session context, `recall`/`memory` tools). Also serves components' read tools (e.g. sessions-graph's `recall`) to the harness's model over stdio MCP (`memgraph-context-graph mcp`), and installs the family: `setup` finds or starts Memgraph and wires every agent, and `uninstall` removes the wiring and, on the user's yes or `--all`, the graph, config and tool, both asking a few questions inline on a terminal (`context-graph/scripts/install.sh` and the plugins' `bootstrap.sh` are shims onto it). |
| `actions-graph` | Records tool calls/results/messages/subagent activity as `(:Action)`/`(:Agent)` nodes — observability, not memory. |
| `skills-graph` | Tracks Agent-Skills-spec `(:Skill)` usage per session. |
| `sessions-graph` | Owns `(:User)`/`(:Session)`, durable `(:Memory)` writes/recall, and session reconciliation into extracted entities (local, no LLM). Owns hygm's `learning` profile, the conversational default model (`sessions_graph.default_model`) and derivation, which learns a model from sessions (`sessions_graph.derive_strategy`). |
| `spaces` (`context-graph-spaces`) | The Enterprise edition: personal and shared spaces for many users on one licensed Memgraph, isolated by Memgraph's own multi-tenancy and access control. Prints a server to run (`context-graph-spaces compose`), makes its first admin login and checks it (`init`), and provisions from an admin's spec (`plan|apply`). Community (the default `edition`) never imports it. |
| `viewer` (`context-graph-viewer`) | Read-only Textual terminal viewer for plugin users (`memgraph-context-graph ui`): capture health (the hooks' local capture-failure log plus the graph), pipeline state, session anatomy and the knowledge graph. Polls Memgraph, never writes; every Cypher it sends lives in `queries.py`. |
| `resources-graph` | Remembers public GitHub resources the agent touched: hooks record private `(:Touch)` nodes, the out-of-band `resources-graph sweep` stores shared `(:Resource)`s, and the `resource` tool serves them from memory. |

Everything joins on a shared, idempotently-`MERGE`d `(:Session {session_id})`
node; only `sessions-graph` owns `(:User)` and `HAD_SESSION`. Create it through
`memgraph_context_graph.session.ensure` (and its constraint through
`session.setup`), never with a component's own `MERGE`: hooks race to create a
new session, and only `ensure` retries the uniqueness conflict. Each component
therefore depends on `memgraph-context-graph`, not just its connector.

**Graph epochs.** Every installed client checks the graph's per-component
`(:ContextGraphSchema)` rules before it writes or reads
(`memgraph_context_graph/graph_version.py`, "Graph Epoch" in its `CONTEXT.md`).
That rule is frozen into every client ever shipped, so never change what those
properties mean. A release that changes a component's shape so that an older
client would write it wrong or misread it must raise that component's epoch in
`graph_version.EPOCHS` and set `min_writer_epoch`/`min_reader_epoch` in the
graph from its migration; a purely additive change raises nothing. Two more
records are read by releases other than the one that wrote them: the
refused-event spool's line format (`refused_events.FORMAT_VERSION`, keep a
reader for every version) and `Session.captured_by`, set when a session is
created, which tells a migration that an install from before epochs is still
capturing.

Substantial design work in this family is tracked as GitHub issues labeled
`wayfinder:map` (title `Map: ...`), broken into `wayfinder:grilling` /
`wayfinder:research` / `wayfinder:prototype` / `wayfinder:task` child issues,
using this repo's `/grilling`, `/domain-modeling`, and `/research` skills.
Closed maps preserve design decisions; their implementation plans may describe work
that has already shipped. Verify linked implementation PRs, current code, and package
releases before treating those plans as pending. Check open maps before starting non-trivial work here:
```bash
gh issue list --label wayfinder:map --state open
```

## Environment & setup

- Use a separate git worktree for each repository task so existing work stays isolated.

- Python `>=3.10`, dependency/workspace manager is `uv`. Workspace members are
  listed in the root `pyproject.toml` under `[tool.uv.workspace]`.
- `unstructured2graph` declares GLiNER2's local inference dependencies directly
  because upstream's `[local]` extra caps Transformers below v5. GLiNER2 2.0.0
  and Transformers 5.5.4 are pinned together; validate real model extraction and
  embedding consumers before widening them.
- Install a package editable with its test extras, e.g.:
  ```bash
  uv pip install -e memgraph-toolbox"[test]"   # quote extras on zsh/macOS
  ```
- Working from a nested worktree under this checkout (e.g.
  `.claude/worktrees/<name>/`)? Run `uv venv` there first. With no local
  `.venv`, `uv pip install -e ...`/`uv run --package ...` walk up and
  silently reuse — and mutate — the outer checkout's shared `.venv`,
  repointing its editable installs at whichever worktree you happen to run
  from. That's a real collision if another worktree or session relies on
  that same shared environment.
- Run a workspace package's own suite via `uv run --package <name> --extra test pytest ...`
  (see `.github/workflows/tests.yaml` for the exact invocation per package,
  including which extras each one needs — e.g. `skills-graph`, `actions-graph`,
  and `sessions-graph` all also need `--extra memgraph-context-graph`, and
  `sessions-graph` additionally needs `--extra reconciliation`).

## Common commands

**Lint / format** (matches `.github/workflows/lint.yaml`):
```bash
ruff check .
ruff format --check .
# to fix locally:
ruff check --fix . && ruff format .
```
`.pre-commit-config.yaml` runs the same ruff hooks plus
trailing-whitespace/end-of-file-fixer/check-yaml/check-toml/large-file/merge-conflict checks.

**Tests, non-context-graph packages** — start a plain Memgraph container and
run pytest in the package directory (see `tests.yaml` and the package's
README for per-package extras/env vars, e.g. `langchain-memgraph` and
`memgraph-toolbox`'s evaluation extras need `OPENAI_API_KEY`).

**Tests, Context Graph family + unstructured2graph** — these test against a
*real* Memgraph, not mocks (see Testing policy below). Don't hand-start a
stray container for these; `scripts/dev-memgraph.sh` owns the disposable test
instance so the automated suite can never collide with or wipe your
exploration data:
```bash
./scripts/dev-memgraph.sh test                  # Context Graph + HyGM + unstructured2graph
./scripts/dev-memgraph.sh test sessions-graph    # one package
./scripts/dev-memgraph.sh test-down              # reclaim the test container when done
./scripts/dev-memgraph.sh test-enterprise        # context-graph-spaces, on its own licensed container
```
`test-enterprise` needs `MEMGRAPH_ENTERPRISE_LICENSE` and `MEMGRAPH_ORGANIZATION_NAME`
(environment, or `.env` at the repo root); the Community suites stay on an
unlicensed container on purpose.
For parallel checkouts, override `AI_TOOLKIT_TEST_CONTAINER` and
`AI_TOOLKIT_TEST_PORT` together to select an isolated test instance. Exploration
uses `AI_TOOLKIT_DEV_CONTAINER`/`AI_TOOLKIT_DEV_PORT`. Test fixtures must honor
`MEMGRAPH_URL` (and eval's `EVAL_MEMGRAPH_URL`) instead of hardcoding port 7687.
`dogfood-env` creates a private session config and prints only its
`CONTEXT_GRAPH_CONFIG` export; remove that temporary file after the session.
`hooks-local`/`hooks-restore` back up and restore the selected config file.

The same script also drives a disposable *exploration* Memgraph
(`up`/`hooks-local`/`inspect`/`reconcile`/`down`) for dogfooding against your
own real Claude Code session — see `./scripts/dev-memgraph.sh --help`.

**Changing how the graph is built by default.** The GLiNER2 checkpoint,
decoder or caps, hygm's default model, the value pass, the user resolver,
windowing: any of these changes what every user's graph holds. Run
`context-graph-eval kg --observe --baseline context-graph/eval/baselines/kg-beam-100k.json`
before and after, put the comparison in the PR, and save a new baseline in the
same PR when the change is intended. See the eval README's `kg` section.

## Code style

- `ruff`, line length 120, target `py310`. Several naming-convention rules
  (`N803`/`N806`/`N812`/`N815`) are deliberately ignored repo-wide because
  graph/DB code follows external casing conventions (e.g. `G` for a graph
  variable, Cypher/SQL identifier casing) — don't add per-line `noqa` for
  those, the ignore is already global in root `pyproject.toml`.
- `isort`'s `known-first-party` list is maintained by hand in
  `pyproject.toml` — add your package's import name there if you add a new
  workspace member.
- Prefer expressive names, small functions, and clear control flow over
  explanatory comments.
- Comments should explain intent, invariants, external constraints, or
  non-obvious tradeoffs. Do not use comments to narrate obvious operations or
  restate the code.
- Public modules, classes, functions, and methods need docstrings describing
  behavior, parameters, return values, and raised exceptions where relevant.
  Use the existing concise style unless a package establishes a more detailed
  convention; do not copy documentation templates containing placeholder text.
- Keep comments and docstrings synchronized with the implementation. Remove
  commented-out code and stale notes when the related code changes.
- TODOs must describe the missing behavior and include an issue reference:
  `TODO(#123): ...`. Use a normal code comment for a temporary local note,
  not an owner-only TODO.
- Every `noqa`, `type: ignore`, and `pragma: no cover` suppression must be
  narrow and include a specific reason. Prefer fixing the underlying issue or
  narrowing the suppression over adding a broad file-level exemption. The
  `agents/structured2graph` entry points (`main.py`, `core/migration_agent.py`)
  are a documented legacy exception until they are made lint-clean.
- Comments around Cypher/SQL must document security boundaries, parameterization
  decisions, transaction semantics, or graph-model invariants when those facts
  are not clear from the code. Never interpolate untrusted values into queries.

## Type checking

This repo standardizes on [`ty`](https://docs.astral.sh/ty/) (Astral's type
checker — same vendor as `uv`/`ruff`), not `mypy` or `pyright`. **Enforced in
CI**, blocking: `.github/workflows/lint.yaml`'s `typecheck` job. `ty` resolves
imports through installed packages (unlike `ruff`, which is purely
syntactic), and cross-package imports span the whole workspace (e.g.
`memgraph-context-graph` optionally imports `skills-graph`/`actions-graph`/
`sessions-graph`), so CI syncs the full workspace before checking:
```bash
uv sync --all-packages --all-extras
ty check .
```
For a quick local check of just what you touched, without a full sync, you
can still point `ty` at one package's own venv — but expect spurious
unresolved-import diagnostics for anything that imports across packages:
```bash
uvx ty check <package>/src --python .venv
```

## Testing policy: prefer real Memgraph over mocks

A cross-cutting rule for the Context Graph family and unstructured2graph,
established after two real bugs (a missing `--connector` flag requirement,
and `actions-graph` defaulting to the wrong agent-spawning tool name) shipped
past a fully-green, fully-mocked test suite and were only caught by
`scripts/dev-memgraph.sh test-graph-model` against a real Claude Code
session.

**Keep mocked**: hook/adapter → Event Protocol translation and Event
Protocol → persistence-call translation (pure mapping, proven for real one
layer down); pure model/dataclass validation with no I/O; exception branches
a real Memgraph genuinely can't trigger; the LLM boundary in tests that
aren't specifically about LLM behavior (real-LLM tests exist too, gated
behind `requires_openai_key`-style skip markers — not deleted).

**Convert to real e2e, or delete outright**: any test that asserts on the
literal Cypher query string sent to a mocked client rather than executing
it — a plausible-looking string can still be rejected by real Memgraph.
Delete it if a real `test_e2e.py` already proves the same behavior; convert
it (same scenario, executed against a real Memgraph, asserted on the
resulting graph shape) if nothing else covers it. Prefer a real instance of
another package's class over a hand-rolled fake standing in for it (e.g.
don't fake `ActionsGraph` inside `sessions-graph`'s tests) — a fake can
silently drift from the real shape as that package evolves.

## PR and issue conventions

The first line of every PR and issue body, above `Closes #N` and any
template, is a TL;DR: one sentence that says what we are changing, how, and
why, so a teammate who reads nothing else knows what it is and whether it
matters to them. Write it in the words of the product and the problem, not of
types, functions or files, and rewrite it when the PR's scope changes:

```markdown
**TL;DR:** Hooks stop waiting on Memgraph while Claude Code runs a tool, so a
slow or unreachable graph no longer makes every tool call feel sluggish.
```

## Commit conventions

Subject line is `<package>: <imperative, lowercase summary> (#PR)`, e.g.
`sessions-graph: recall reads memory files first, through a memories lane`.
Cross-cutting family changes use `context-graph: ...`.

**Issue numbers in code comments.** The provenance of a *change* — which PR
made it, which bug it closed — belongs in the commit body or PR description,
never in a code comment. That was tried and explicitly reverted: the code
outlives the ticket, and "fixes #123" in a comment ages into a dangling
pointer that tells a later reader nothing about the code in front of them.

The exception is a pointer to a **decision or evidence the code implements**,
which is a design reference like an ADR, not provenance. `# Coverage
hard-gates, efficiency ranks within it (#309)` is citing the ticket where that
was decided; `# added in #309` is not.

The test: *would a reader who knows nothing about this code's history need
that pointer to judge whether the code should still exist?* A guard is the
clearest case — it looks arbitrary until you can find what it caught, and
without the citation the cheapest way to evaluate it is to delete it and see
what breaks.

Keep them sparse and attached to the reasoning, not sprinkled. A comment whose
content is a number has failed the test on its own terms.

Credentials note: hook subprocesses (Claude Code/Codex) resolve Memgraph and
LLM config **values** — URLs, keys, flags — **only** from the config file,
never from environment variables at runtime. Non-interactive hook subprocesses
don't source shell profiles, so an env-var-only path would silently work in
your interactive shell and silently fail in the hook. Keep that boundary when
touching `memgraph-context-graph`'s hook/config code.

A user can make Context Graph their harness memory with
`memgraph-context-graph setup <runtime> --memory-backend context-graph`
(map #484, ADR 0006), for any of the seven agents. This switch is per user, never per project. It turns
the harness's built-in memory off in its user-level config, imports what that
memory held, and sets `[memory] backend` in the config file. Nothing writes to
both memories; handing back (`--memory-backend native` or `uninstall`) copies
the graph's memories into the harness's store where it has one (Claude Code
exactly; Codex as ad-hoc notes its consolidation folds in). That setting is
the one source of truth that switches on the MCP `memory` tool and the
session-start memory index. The `memory` tool writes only `(:Memory)` files;
everything derived stays background-only.

One env var is read at hook runtime, and it is not an exception to the rule
above so much as a different question: `CONTEXT_GRAPH_CONFIG` selects **which
file** to read, never what is in it (ADR 0003). The failure mode the rule
guards against is ambient environment drifting out of step with the config
file; this is the opposite — a parent process hands the path down explicitly
to a subprocess it spawns, so nothing is ambient and nothing can drift. It
exists because the config file is otherwise a single global: pointing one
session's hooks at a different Memgraph would silently redirect every other
session on the machine. Config *values* stay file-only.

`CONTEXT_GRAPH_PROFILE` is the same kind of selector, one level down. It picks which
`[profiles.<name>]` of that file applies (ADR 0008). Hooks (`hook run <runtime>`) and the
MCP server (`mcp --agent <runtime>`, or `CONTEXT_GRAPH_AGENT`, which the plugins set because an
older installed CLI would refuse the flag) pick their agent's profile from `[agents]` the same way.
A profile holds only the destination (`edition`, `[memgraph]`, `[memory]`); keep privacy
settings out of it.

## Releases

All release workflows are manual (`workflow_dispatch` from the Actions tab);
bump the subproject's `pyproject.toml` version before dispatching. Full
package-to-workflow mapping and required secrets: `skills/release/SKILL.md`.

## Agent skills

### Issue tracker

GitHub Issues in `memgraph/ai-toolkit`, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Multi-context: root `CONTEXT-MAP.md` points to per-package `CONTEXT.md` files and package-level `docs/adr/`. See `docs/agents/domain.md`.
