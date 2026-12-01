# hygm (Rust)

hygm's model layer in Rust, for consumers that can't call Python: read a
model file, validate it, and resolve it. The files are the contract
([`../docs/contract.md`](../docs/contract.md)); this crate and the Python
package are two readers of them, held together by the shared
[conformance fixtures](../conformance/).

```rust
let model = hygm::load_model("shop.model.yaml")?;   // imports resolved, validated
let resolved = hygm::resolved_to_json(&model)?;     // byte for byte `hygm resolve`
```

| Function | What it does |
|---|---|
| `load_model(path)` | Reads a YAML or JSON model file, version 1 or 2, with its imports, and validates it. |
| `model_from_value(value, source, resolver)` | The same for a model given as data; an `ImportResolver` resolves `imports`, or a model that has them is refused (`unknown_model`). |
| `read_model(...)` | Format checks only, without the validation gate. |
| `validate_model(&model)` | The hard gate (contract, section 9): every issue, each with its contract code. |
| `resolve_model(&model)`, `resolved_to_json(&model)` | The resolved form (contract, 4.18). |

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
- **Not ported yet:** writing a model back (`model_to_mapping`), reading a
  resolved file, mappings, lint, evolution operations, OWL and the
  Memgraph plan.

## Development

```bash
cargo test                                   # unit tests and every conformance fixture
cargo fmt --check && cargo clippy --all-targets -- -D warnings
```

When a fixture or the contract changes, change the Python and the Rust side
in the same PR; CI runs both.
