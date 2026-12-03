# hygm conformance fixtures

Files every reader of hygm's formats runs, in any language, so that readers
agree on what is valid and why something isn't. The rules are in
[`../docs/contract.md`](../docs/contract.md); the JSON Schemas ship in the
package under `src/hygm/schema/`.

```
model/
  imports/<name>.model.yaml      the models the import fixtures import; not fixtures themselves
  valid/<name>.yaml|.json        must load; read, written and read again, it is the same model
  invalid/<code>/<name>.yaml     must be refused with error code <code> (contract, section 9)
mapping/
  models/<name>.model.yaml       the models the mapping fixtures name; not fixtures themselves
  valid/<name>.yaml|.json        must load with its model; read, written and read again, it is the same mapping
  invalid/<code>/<name>.yaml     must be refused with error code <code>
resolved/
  valid/<name>.json              `hygm resolve` of model/valid/<name>.*, byte for byte
  invalid/<code>/<name>.json     a resolved file a reader refuses with error code <code>
written/<name>.json              model/valid/<name>.* written back, byte for byte
evolution/
  models/<name>.model.yaml       the models the evolution fixtures change; not fixtures themselves
  apply/valid/<name>.json        a model, operations, and the model they make, written back
  apply/invalid/<code>/<name>.json  a model and operations refused with error code <code>
  diff/<name>.json               two models and the operations that turn the first into the second
```

- Each invalid fixture holds exactly one problem, so its directory names the
  one code a reader must report. A reader may report others beside it only
  when the same problem breaks several rules.
- A fixture whose problem is structural also fails its format version's JSON
  Schema; the others need the contract's rules a schema can't express.
- YAML fixtures avoid YAML 1.1 booleans (`on`, `yes`, `y`) as plain
  strings, which readers disagree on.

- A model fixture's `imports` paths are relative to the fixture, as the
  contract says (4.12), and point into `model/imports/`, so the fixture
  directories hold only fixtures. `import_cycle/self.yaml` imports itself.
  A reader resolves them from the fixture's own location; a round trip
  writes the `imports` back and resolves them the same way. A missing
  import is `unknown_model`; an imported file that is itself invalid is
  refused with its own code.
- A mapping fixture's `model` is a path relative to the fixture, into
  `mapping/models/`, so the fixture directories hold only mappings.
  `shop.model.yaml` serves most fixtures, and `cellar.model.yaml` those
  that bind against refined facets and relation restrictions (contract,
  4.14–4.16); `broken.model.yaml` exists only to be refused (`unknown_model`).
- A mapping reader reports exactly the fixture's code for every invalid
  mapping fixture, never another beside it.
- Two mapping codes are not yet in the contract's table, proposed with this
  reader: `duplicate_source` (two sources with one name) and
  `endpoint_columns` (a `table` relation's `from`/`to` column count differs
  from the `id` of the endpoint's table binding in the same source, or from
  the endpoint type's `key` when it has none there). `duplicate_property`
  also covers one property bound twice in one binding.

- Every model fixture under `model/valid/` has its resolved form under
  `resolved/valid/`, with the same name and a `.json` suffix (contract,
  4.18). After a change to a model fixture or the resolver, rewrite it with
  `hygm resolve model/valid/<name>.yaml -o resolved/valid/<name>.json`, and
  review the diff: it is the change every resolved-form reader sees.
- A resolved invalid fixture is the resolved `v2-shop` (or, for a relation
  restriction, `v2-relation-facets`) with one problem, refused with one of
  the four codes in the contract's 4.18 table: `unknown_model`,
  `unknown_version`, `unknown_key`, `unknown_type`. `hygm resolve ... --check`
  keeps the valid outputs current in CI.

- Every model fixture under `model/valid/` has its written form under
  `written/`, with the same name and a `.json` suffix: what
  `hygm convert model/valid/<name>.yaml written/<name>.json` writes. A
  writer writes those bytes, and reading them back (with `imports` resolved
  from the model fixture's own directory) gives the same model.

- An evolution fixture names its model by a path relative to itself, into
  `evolution/models/`. A `set_imports` path is relative to that model, as
  its own `imports` are, since it ends up in the written model.
- An `apply/valid` fixture holds `model`, `operations` and `expected`.
  Applying the operations writes `expected` byte for byte (two-space
  indented JSON, as `written/`), and each operation, read and written
  again, is the same JSON, key order included: the operations are in their
  canonical form. `hygm apply <model> <operations.json>` prints `expected`.
- An `apply/invalid/<code>` fixture holds `model` and `operations`; reading
  or applying the operations is refused with `<code>`, whichever step
  finds it. `apply` validates only the result, so these include results
  that fail the model's own gate (`unknown_parent`, `undeclared_endpoint`).
- A `diff` fixture holds `a`, `b` and `operations`: `diff(a, b)` finds
  exactly those operations, written as JSON, and applying them to `a`
  gives `b`.

hygm runs them in `tests/test_conformance.py` (models and their written forms),
`tests/test_evolution_conformance.py` (evolution),
`tests/test_mapping_conformance.py` (mappings) and `tests/test_resolved.py`
(the resolved form).
The Rust crate in [`../rust/`](../rust/) runs the model fixtures, the
valid resolved outputs and the written forms in `tests/conformance.rs`, and
the evolution fixtures in `tests/evolution.rs`, so a fixture change fails
whichever implementation hasn't followed it.
