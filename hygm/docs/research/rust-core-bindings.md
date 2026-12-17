# Research: one Rust core for hygm, with Python and JavaScript bindings

Ticket: #802, part of the map #800 ("hygm as a general, stateless ontology
processor"). The decision belongs to a later grilling ticket (#806). This
note gathers the facts and ends with a recommendation and its trade-offs.

Sources were read on `origin/main` at `82c11af`. Paths below are relative to
the repository root. Sizes marked "measured" come from a throwaway probe
built on this research branch's base (Rust 1.99.1, aarch64 macOS), described
in [How the sizes were measured](#how-the-sizes-were-measured).

## The answer in short

- **Yes, the Rust crate can become the single core.** It already covers the
  model layer: reading, validation, resolve, writing (JSON), and every
  evolution operation with apply and diff. It runs the same conformance
  fixtures as Python. About 40% of hygm's Python is still Python-only:
  mappings, lint, OWL import and export, the Memgraph plan and seed, the
  YAML writer and the CLI.
- **JavaScript: WebAssembly through wasm-bindgen is the cheap route.** One
  platform-independent package serves browsers and Node. The core alone is
  about 0.55 MB of WebAssembly (about 0.2 MB gzipped), measured. Adding an
  RDF stack for OWL brings it to about 1 MB (about 0.37 MB gzipped).
  napi-rs adds a per-platform build matrix that hygm does not need, because
  hygm is stateless and does no heavy I/O.
- **Python: PyO3 with maturin works, but it changes what `hygm` on PyPI is.**
  One pure wheel becomes about six platform wheels (with the stable ABI),
  every developer and CI job that installs hygm from the workspace needs a
  Rust toolchain, and YAML parsing moves from YAML 1.1 to 1.2.
- **The binding surface can be narrow** because the contract is files: model
  text or JSON in, model JSON, findings or operations out. Python and
  JavaScript keep their own thin types over that.
- **Recommendation:** finish the port in the core first, with conformance
  fixtures for each part. Ship JavaScript as WebAssembly from the core.
  Switch the Python package to a PyO3 binding only once the core covers
  everything the package does, behind an unchanged Python API. LLM producers
  stay in the host language.

## 1. What the Rust crate covers today, module by module

The Rust crate is `hygm/rust` (version 0.1.0, `publish = false`, Apache-2.0).
Its README states its scope and the gaps
([`hygm/rust/README.md`](../../rust/README.md)): "Not ported yet: reading a
resolved file, mappings, lint, OWL and the Memgraph plan." Its dependencies
are small: `serde_json` (with arbitrary precision and preserved order),
`yaml-rust2`, `indexmap`, `num-bigint`, `num-traits` and `caseless`
([`hygm/rust/Cargo.toml`](../../rust/Cargo.toml)). The Python package
depends only on PyYAML, plus rdflib behind the `owl` extra
([`hygm/pyproject.toml`](../../pyproject.toml)).

Line counts are from `wc -l` on `origin/main`.

| Area | Python (lines) | Rust (lines) | State in Rust |
|---|---|---|---|
| Types (model, node, relation, property, individual, ontology) | `types.py` 791, `identifiers.py` 34 | `types.rs` 786 | Ported. |
| Reading model files (v1 and v2, YAML and JSON, imports) | `format.py` 1011 (reads and writes), `strategies/manual.py` 102 | `reader.rs` 952, `load.rs` 110, `json.rs` 321, `temporal.rs` 172 | Ported. Two differences: YAML 1.2 instead of 1.1, and no version-1 profile hook. |
| Validation (the hard gate, contract section 9) | `validation.py` 592, `facets.py` 263 | `validation.rs` 656, `facets.rs` 321, `error.rs` 130 | Ported, same error codes. |
| Profiles | `profiles.py` 133 | `profiles.rs` 65 | Ported for what the gate checks. |
| Resolve (contract 4.18) | `resolved.py` 221 | `resolve.rs` 368 | Writing the resolved form is ported, byte for byte. Reading a resolved file back is not. |
| Writer | in `format.py` | `writer.rs` 403 | JSON only, byte for byte what `hygm convert` writes. No YAML writer. |
| Evolution (operations, apply, diff) | `evolution/` 1631 | `evolution/` 1999 | Ported: every operation, apply and diff, with their conformance fixtures. |
| Mapping (contract section 6) | `mapping/` 856 | none | Not ported. Conformance fixtures already exist. |
| Lint (contract 9.1) | `lint.py` 464, `reserved_words.py` 34 | none | Not ported. No conformance fixtures. |
| OWL import | `strategies/owl.py` 770 | none | Not ported. Needs an RDF parser. |
| OWL export | `strategies/owl_export.py` 390 | none | Not ported. Needs an RDF serializer. |
| Memgraph plan | `plan/memgraph.py` 345 | none | Not ported. |
| Seed (individuals into Memgraph) | `plan/seed.py` 175 | none | Not ported. |
| CLI | `cli.py` 211 | none | Not ported. |
| JSON Schemas | `schema/*.json` | none | Data files; the crate does not ship them. |
| LLM producers | not in hygm | none | See below. |

Sources: [`hygm/src/hygm/`](../../src/hygm/),
[`hygm/rust/src/`](../../rust/src/),
[`hygm/rust/src/lib.rs`](../../rust/src/lib.rs).

**How the two are kept together.** The conformance fixtures under
[`hygm/conformance/`](../../conformance/README.md) cover models (valid and
invalid by error code), the resolved form, written forms and evolution
(apply and diff). The Rust crate runs the model, resolved, written and
evolution fixtures. Python also runs the mapping fixtures. A CI job,
`test-hygm-rust`, runs format, clippy and tests on every hygm change
([`.github/workflows/tests.yaml`](../../../.github/workflows/tests.yaml)).
Lint, OWL, plan and seed have Python tests but no shared fixtures.

**LLM producers live outside hygm.** The contract lists
`LlmRecommendationStrategy` as "hygm" and `LlmSchemaStrategy` as
structured2graph's
([`hygm/docs/contract.md`](../../docs/contract.md), section 8). In the code,
`LlmRecommendationStrategy` is in sessions-graph
(`context-graph/sessions-graph/src/sessions_graph/derive_strategy.py`, 747
lines) and the schema strategy is in structured2graph
(`agents/structured2graph/structured2graph/core/hygm/strategies/llm.py`, 970
lines, built on LangChain chat models). They use hygm's types, validation
and evolution operations, which the core already has.

## 2. The three binding routes

All three routes can call the same crate. What differs is how the result is
built, shipped and used.

### PyO3 with maturin (Python)

- **Build and packaging.** maturin builds a wheel from a Cargo crate, with
  `pyproject.toml` pointing at the maturin build backend. It can also build
  an sdist, which holds the same files as `cargo package`
  ([maturin, distribution](https://www.maturin.rs/distribution.html)). A
  mixed layout keeps Python code beside the compiled module, so a Python
  facade can stay.
- **Platforms and wheels.** PyO3's stable ABI (`abi3`) gives one wheel per
  platform for every Python version from a chosen minimum, such as 3.10
  ([PyO3, building and distribution](https://pyo3.rs/main/building-and-distribution.html)).
  The usual set is Linux x86_64 and aarch64 (manylinux), musllinux, macOS
  x86_64 and arm64, and Windows x64: about six wheels a release instead of
  hygm's one pure wheel today. Linux wheels for PyPI need a manylinux image
  or zig as the linker, and maturin audits them for manylinux compliance
  (maturin, distribution). Anything without a wheel falls back to the sdist
  and needs a Rust toolchain.
- **Artifact size.** Measured: the core alone is about 0.7 MB as a native
  library, about 1 MB with an RDF stack. PyO3's glue adds to that. A wheel is
  zipped, so expect a wheel in the hundreds of kilobytes, against tens of
  kilobytes for today's pure-Python wheel.
- **CI cost.** `maturin generate-ci github` writes a GitHub Actions workflow
  with the build matrix and publishing, including PyPI trusted publishing
  (maturin, distribution). The release grows from one Ubuntu job to about
  six jobs. The crate compiles in about 10 seconds in release mode here
  (measured), so the cost is runner jobs and their setup, not compile time.
  The repository is public, so standard GitHub-hosted runners are free.
- **API ergonomics.** A `#[pyclass]` can be frozen, must be `Send` and
  `Sync`, and cannot be generic. It can only inherit from Rust-defined
  classes ([PyO3, classes](https://pyo3.rs/main/class.html)). It is not a
  Python dataclass: `dataclasses.replace`, field introspection and pickling
  have to be added by hand. hygm's public types are frozen dataclasses today,
  and consumers construct them by keyword
  ([`hygm/src/hygm/types.py`](../../src/hygm/types.py)). The simpler shape is
  to keep those dataclasses in Python and cross into Rust with the model
  file's JSON at each call. Models are small, so the conversion cost is
  small.
- **Known pitfalls.**
  - Free-threaded CPython cannot load `abi3` wheels. It needs `abi3t`
    wheels (PEP 803, Python 3.15 and later) or version-specific builds, and
    maturin 1.14 or later (PyO3, building and distribution).
  - Without `PYO3_BUILD_EXTENSION_MODULE` the module links libpython and
    breaks manylinux; maturin 1.9.4 and later set it (same source).
  - `cargo test` on macOS fails with extension-module settings unless
    features are adjusted (same source).
  - PyPy needs its own platform-tagged builds (same source).

### WebAssembly through wasm-bindgen (JavaScript and TypeScript)

- **Build and packaging.** wasm-pack wraps wasm-bindgen and writes a `pkg/`
  directory with the `.wasm` file, JavaScript glue, TypeScript declarations
  and a `package.json`. Targets are `bundler`, `nodejs`, `web`, `no-modules`
  and `deno` ([wasm-pack, build](https://rustwasm.github.io/docs/wasm-pack/commands/build.html)).
  One build is platform-independent, so one npm package runs in browsers,
  Node, Deno and bundlers.
- **Artifact size.** Measured with `opt-level = "z"`, LTO and no wasm-opt:
  the core is about 550 KB of WebAssembly (about 205 KB gzipped). With
  oxrdfio and oxrdf for OWL it is about 1 MB (about 365 KB gzipped).
  wasm-bindgen's glue and wasm-opt change this a little; the order of
  magnitude holds.
- **Platforms.** Any JavaScript runtime with WebAssembly. No per-platform
  matrix.
- **CI cost.** One job that installs the `wasm32-unknown-unknown` target and
  runs the build and tests. No platform matrix.
- **API ergonomics.** Strings and JSON cross the boundary well. Structured
  values cross through serde, either with `serde-wasm-bindgen` (direct, more
  boundary calls, smaller code) or as JSON (often faster, larger code)
  ([wasm-bindgen, arbitrary data with serde](https://wasm-bindgen.github.io/wasm-bindgen/reference/arbitrary-data-with-serde.html)).
  TypeScript types come from the generated `.d.ts`. hygm's model JSON can be
  typed from its JSON Schemas.
- **Known pitfalls.**
  - **Maintenance moved.** The rustwasm organization was archived in
    September 2025. wasm-bindgen moved to a new `wasm-bindgen` organization
    with new maintainers. wasm-pack was archived or handed to its existing
    maintainers ([Inside Rust, sunsetting the rustwasm GitHub org](https://blog.rust-lang.org/inside-rust/2025/07/21/sunsetting-the-rustwasm-github-org/)).
    The wasm-pack repository says it has moved to `wasm-bindgen/wasm-pack`
    ([github.com/drager/wasm-pack](https://github.com/drager/wasm-pack)).
    Plain `cargo build` plus the `wasm-bindgen` CLI works without wasm-pack.
  - **No filesystem.** `wasm32-unknown-unknown` has no file access, so
    `load_model(path)` cannot work there. Imports must come through the
    crate's `ImportResolver`, backed by text the caller hands in. That fits
    the map's "stateless" rule anyway.
  - **Randomness.** The oxrdf crate pulls `getrandom` (for blank-node ids),
    which does not build for `wasm32-unknown-unknown` until its `wasm_js`
    feature is turned on (measured; see
    [getrandom, WebAssembly support](https://docs.rs/getrandom/latest/getrandom/#webassembly-support)).
  - **Panics.** A Rust panic aborts the WebAssembly instance. The core's
    errors have to stay `Result`s with contract codes, as they are today.

### Native Node addon through napi-rs (JavaScript on Node only)

- **Build and packaging.** `napi new` scaffolds a project; `napi build`
  makes a `.node` addon, an `index.js` loader and `index.d.ts`. The usual
  layout is one small root package plus one optional npm package per
  platform under `optionalDependencies`; the loader picks the one for the
  current OS, CPU and libc
  ([napi-rs, getting started](https://napi.rs/docs/introduction/getting-started)).
- **Platforms.** Each target needs its own config entry, npm directory and
  CI job (same source). It can also build a `wasm32-wasip1-threads` fallback
  that runs when no native binary matches. In browsers that fallback needs
  `SharedArrayBuffer`, so a cross-origin-isolated page, and the Node WASI
  loader opens the whole host filesystem
  ([napi-rs, WebAssembly](https://napi.rs/docs/concepts/webassembly)).
- **Artifact size.** About the native library size above per platform
  package, so under 1 MB each; a user downloads only their own.
- **CI cost.** A platform matrix like PyO3's, plus the npm publishing of one
  package per platform. The template's GitHub Actions workflow does this.
- **API ergonomics.** Good for Node: classes, async functions and
  TypeScript declarations are generated. It gives nothing in browsers
  without the WASI fallback and its constraints.
- **Known pitfalls.** The per-platform npm packages must stay in step on
  every release. A missing platform falls back to WASI or fails. Node-API
  level and Node version must be chosen up front (same source).

### The routes side by side

| | PyO3 + maturin | wasm-bindgen | napi-rs |
|---|---|---|---|
| Serves | CPython | browsers, Node, Deno, bundlers | Node (browsers only through the WASI fallback) |
| Artifacts a release | about 6 wheels and an sdist | 1 npm package | 1 root package and 1 per platform |
| Size (core / with RDF) | about 0.7 MB / 1 MB native, zipped in the wheel | about 0.2 MB / 0.37 MB gzipped | about 0.7 MB / 1 MB per platform |
| CI | platform matrix | one job | platform matrix |
| Filesystem | yes | no; caller hands in text | yes |
| Main risk | changes the PyPI package for every consumer | toolchain stewardship moved in 2025 | most release work for the least reach |

## 3. Moving each Python-only part into the core

Sizes are rough. The parts already ported came out at about 1.1 to 1.3 times
their Python line count in Rust, and the estimates use that ratio.

| Part | Rough Rust size | Dependencies | What it takes |
|---|---|---|---|
| Mapping (types, reading, validation, rendering) | 950 to 1,100 lines | none new | The mapping conformance fixtures already exist, so this is the best-checked port. |
| Lint | 500 to 600 lines | none new; a regex crate at most | Write lint fixtures first (a model and its expected findings), since nothing shared pins lint today. The English plural heuristics and the GQL reserved-word list port directly. |
| Memgraph plan | 350 to 450 lines | none | The plan is derived and deterministic (contract 7.1), so the core can compute statements. Applying them, and reading the constraints a database already has, needs a database session; that part stays with the caller, which matches "stateless". Needs plan fixtures. |
| Seed | 200 to 250 lines | none | Same split: the core writes the statements and their parameters; the caller runs them. |
| OWL import | 900 to 1,100 lines | an RDF parser and graph | Port the mapping table in contract section 10. RDF lists (`owl:unionOf`, `owl:oneOf`, `owl:hasKey`) must be walked by hand. Local `owl:imports` go through a resolver, as model imports do. Needs OWL fixtures. |
| OWL export | 450 to 550 lines | an RDF serializer | Port `model_to_owl` and the `hygm:` annotations. Output will not match rdflib's bytes, only its meaning; the existing round-trip rule (reads back as itself, up to order) still holds. |
| Reading a resolved file | about 250 lines | none | Small. Resolved invalid fixtures already exist. |
| YAML writer | 150 to 250 lines | `yaml-rust2` has an emitter | The contract pins the JSON written form only. The YAML style would have to be pinned by fixtures, or Python's style accepted as the reference. |
| Version-1 profile hook | about 100 lines | none | Small. |
| CLI | about 250 lines | an argument parser | Optional. A Rust binary would also answer the map's open question about shipping a CLI without Python. |
| JSON Schemas | none | none | Ship the existing files with each binding. |
| LLM producers | do not move | an LLM client, prompts | They call a model over the network. That is I/O and product-specific, which the map's "stateless" and "general" rules keep out of the core. The core already gives them what they share: types, validation, operations, apply and diff. |

**RDF crates for OWL.** rdflib parses RDF/XML, N3, N-Triples, N-Quads,
Turtle, TriG, TriX, JSON-LD, HexTuples, RDFa and Microdata
([rdflib](https://rdflib.readthedocs.io/en/stable/)). hygm's tests use
Turtle, RDF/XML, JSON-LD and N-Triples. In Rust:

- **oxrdfio** (Oxigraph project, 0.2.8) parses and serializes JSON-LD, N3,
  N-Quads, N-Triples, RDF/XML, TriG and Turtle
  ([docs.rs/oxrdfio](https://docs.rs/oxrdfio/latest/oxrdfio/)). With
  **oxrdf** for the in-memory graph it covers every format hygm's tests use.
  It loses TriX, HexTuples, RDFa and Microdata, which no ontology in hygm's
  tests uses. It builds for WebAssembly (measured, with the getrandom
  feature above). **oxttl** alone covers only the Turtle family
  ([docs.rs/oxttl](https://docs.rs/oxttl/latest/oxttl/)).
- **sophia** (0.10.0) is a broader RDF toolkit, with RDF/XML and JSON-LD
  behind features ([docs.rs/sophia](https://docs.rs/sophia/latest/sophia/)).
  It would work, but oxrdfio is the smaller fit.
- **horned-owl** (7.1.0) is an OWL 2 library, not just RDF
  ([docs.rs/horned-owl](https://docs.rs/horned-owl/latest/horned_owl/)). hygm
  maps OWL to its own model through RDF triples, as the Python code does
  with rdflib, so an OWL object model is more than it needs.

Python's OWL import turns off rdflib's literal normalization so dates keep
the text they were written with
([`hygm/src/hygm/strategies/owl.py`](../../src/hygm/strategies/owl.py)).
oxrdf keeps a literal's lexical form, so the Rust port would not need that
workaround.

**In total**, the missing parts are about 3,500 to 4,500 lines of Rust,
on top of the crate's 6,340 today, plus new shared fixtures for lint,
OWL, plan and seed.

## 4. What it means for `hygm` on PyPI and its consumers

Today `hygm` 0.4.0 is a pure-Python wheel built by hatchling and published
by one Ubuntu job
([`.github/workflows/release-hygm.yaml`](../../../.github/workflows/release-hygm.yaml)).
Its consumers are unstructured2graph, sessions-graph and structured2graph,
each requiring `hygm>=0.3.0`, and sessions-graph also uses it as a uv
workspace member. They use the frozen dataclasses (`HygmModel`, `NodeType`,
`RelationType`, `Property`), `validate_model`, the evolution operations with
`apply` and `diff`, profiles, identifier checks and, in structured2graph,
mappings. They construct these types directly. sessions-graph's
`LlmRecommendationStrategy` builds on `apply` and `diff`.

If `hygm` became a PyO3 binding:

- **Install.** Users on a platform with a wheel see no change. Users on any
  other platform need a Rust toolchain to build from the sdist. That
  includes some Alpine, uncommon Linux architectures and new Python builds
  (free-threaded) until wheels exist.
- **Development in this repository.** The uv workspace builds `hygm` from
  source, so every developer and every CI job that installs a consumer needs
  a Rust toolchain. A Rust change also needs a rebuild of the extension
  before Python sees it. This is the largest day-to-day cost.
- **API.** If the dataclasses stay in Python as a facade and only the work
  moves into Rust, imports and types do not change for consumers. If the
  types become `#[pyclass]` objects, every consumer that uses
  `dataclasses.replace`, field introspection or pickling breaks.
- **Behaviour.** The same error codes, by the fixtures. But YAML is read as
  1.2, not 1.1, so plain `yes`, `on` or unquoted dates read differently
  ([`hygm/rust/README.md`](../../rust/README.md)). Error message text may
  differ, though codes match. OWL import reads fewer RDF formats (above), and
  OWL export bytes change.
- **Versions.** Consumers require `hygm>=0.3.0` with no upper bound, so they
  would pick up a binding release on the next install. A binding release
  should be a new minor version, tested against the three consumers first,
  or they should pin below it until it is.
- **Release.** One job becomes a wheel matrix; the release gains a Rust build
  and a manylinux audit, and publishing should move to trusted publishing.

## Recommendation and trade-offs

1. **Finish the core first, behind fixtures.** Port mapping (fixtures
   exist), then lint, plan and seed, then OWL import and export with
   oxrdfio. Write shared fixtures for each before porting it, so Python and
   Rust agree on it. Until this is done, a Python binding would have to mix
   Rust and Python implementations of the same contract.
2. **JavaScript gets WebAssembly from the core.** One package, no platform
   matrix, about 0.2 to 0.4 MB gzipped. It serves browser tools (for example
   a product UI such as Memgraph Lab) and Node alike. Skip napi-rs unless a
   Node consumer needs something WebAssembly cannot do; hygm is stateless
   and does no I/O, so none is known. Products written in Rust can link the
   crate directly, with no binding at all. That covers every Memgraph
   product the map names (Memgraph, Memgraph Zero, Memgraph Lore, the
   ai-toolkit producers) through one of the three routes.
3. **Python becomes a binding last, under the same API.** Once the core
   covers what the package does, `hygm` switches its internals to a PyO3
   module and keeps its Python dataclasses, names and `ModelError` as a thin
   facade. Data crosses the boundary as model JSON.
4. **LLM producers stay in the host language.** The core supplies the
   deterministic parts they share.

Trade-offs to weigh in #806:

- **For one core:** one implementation of the contract instead of two, so
  no drift; JavaScript and Rust consumers get everything Python has; a Rust
  CLI without Python becomes possible.
- **Against it, or for doing it late:** Python users and developers take on
  a compiled dependency and a wheel matrix; the Python team edits Rust for
  every contract change; YAML 1.1 behaviour changes; OWL export bytes change.
- **The middle path is today's model:** two implementations held together
  by conformance fixtures, with the resolved form
  ([`hygm/src/hygm/resolved.py`](../../src/hygm/resolved.py)) serving
  readers that only need a validated model. It costs a second
  implementation of every feature, and every feature without fixtures can
  drift. It is the cheapest choice while Python is the only full
  implementation, and the costliest once three languages need everything.

## How the sizes were measured

A throwaway Rust library outside the repository depended on `hygm/rust` by
path and exported one function that reads two models from YAML, validates
one, diffs them, writes and reads the operations, applies them, and writes
the resolved and written forms. That keeps the whole public model layer in
the binary. A second probe added oxrdfio 0.2.8 and oxrdf 0.3.6, parsing
Turtle, RDF/XML, JSON-LD and N-Triples into a graph and writing Turtle.

Both were built with `opt-level = "z"`, LTO, one codegen unit, stripping and
`panic = "abort"`, for `wasm32-unknown-unknown` and for the host
(aarch64-apple-darwin, as a stand-in for a native Python or Node module).
No wasm-opt, and no binding glue.

| Build | WebAssembly | gzip -9 | Native library |
|---|---|---|---|
| Core | 562,512 bytes | 207,908 bytes | 684,896 bytes |
| Core and RDF | 1,011,535 bytes | 372,230 bytes | 985,072 bytes |

A clean release build of the core probe took about 10 seconds; its
dependency tree has 43 crates.
