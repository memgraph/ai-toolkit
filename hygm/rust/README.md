# hygm (Rust)

hygm's model layer in Rust, for consumers that can't call Python: read a
model file, validate it, resolve it, change it with evolution operations,
and write it back. The files are the contract
([`../docs/contract.md`](../docs/contract.md)); this crate and the Python
package are two readers of them, held together by the shared
[conformance fixtures](../conformance/).

```rust
let model = hygm::load_model("shop.model.yaml")?;   // imports resolved, validated
let resolved = hygm::resolved_to_json(&model)?;     // byte for byte `hygm resolve`

let ops = [hygm::operation_from_value(&raw_op, "changeset", None)?];
let changed = hygm::apply(&model, &ops)?;           // validated, imports checked
let written = hygm::model_to_json(&changed)?;       // byte for byte `hygm convert <model> <out>.json`
```

| Function | What it does |
|---|---|
| `load_model(path)` | Reads a YAML or JSON model file, version 1 or 2, with its imports, and validates it. |
| `model_from_value(value, source, resolver)` | The same for a model given as data; an `ImportResolver` resolves `imports`, or a model that has them is refused (`unknown_model`). |
| `read_model(...)` | Format checks only, without the validation gate. |
| `validate_model(&model)` | The hard gate (contract, section 9): every issue, each with its contract code. |
| `resolve_model(&model)`, `resolved_to_json(&model)` | The resolved form (contract, 4.18). |
| `model_to_value(&model)`, `model_to_json(&model)` | The model file again, version 1 when it still fits, else version 2 with defaults left out; an importing model writes its `imports` paths and its own types. |
| `Operation`, `OpName`, `operation_from_value(...)`, `operation_to_value(&op)` | The evolution operations (contract, section 11) and their JSON form, every `op` the Python package defines; `OpName::ALL` lists them. |
| `apply(&model, &ops)`, `apply_unvalidated(...)` | The model the operations make; only the result is validated. |
| `diff(&a, &b)` | The operations that turn `a` into `b`. |
| `FileImports::new(path)` | An `ImportResolver` for paths relative to a model file, as `load_model` resolves them: for a `set_imports` operation, or a model read back after writing. |

Errors carry the contract's codes (`ErrorCode`), the same ones the Python
reader reports for the same file.

`validate_model` also repeats the checks reading makes (identifiers, counts,
one property's facets), so a model edited through its public fields gets the
same answer as one read from a file. Values are `serde_json` values with
`arbitrary_precision` on: an integer of any size keeps its digits, as Python's
int does, so take a `Number`'s text rather than `as_i64` when it may be large.

## Where it differs from the Python package

- **YAML 1.2.** Python reads YAML 1.1, so plain scalars such as `yes`, `on`
  or an unquoted date parse differently. The fixtures avoid them; quote such
  values, or hand the crate JSON.
- **No version-1 profile hook.** A version-1 file implies nothing beyond its
  node-level `identity`, as in Python without `version_1_profiles`.
- **Writing is JSON only.** `model_to_json` writes what `hygm convert` writes
  for a `.json` output; there is no YAML writer.
- **Not ported yet:** reading a resolved file, mappings, lint, OWL and the
  Memgraph plan.

## Development

```bash
cargo test                                   # unit tests and every conformance fixture
cargo fmt --check && cargo clippy --all-targets -- -D warnings
```

When a fixture or the contract changes, change the Python and the Rust side
in the same PR; CI runs both.
