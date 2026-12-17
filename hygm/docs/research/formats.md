# Formats hygm could import and export

Research for #803, part of the map #800 ("hygm as a general, stateless
ontology processor"). Written 2026-12-17 against `main` @ `82c11af`. The
ordering of the work is not decided here; that is #808.

## The question

Which ontology and schema formats should hygm read and write? For each
candidate: what it can and can't carry compared with a hygm model, whether a
model survives the trip there and back, whether import, export or both make
sense, how widely it is used, and what parsers exist in Python and Rust.

## The short answer

- **No format other than OWL carries a whole hygm model.** OWL does it today
  only with `hygm:` annotations for what it has no construct for
  (contract, section 10). Any other format reaches a full round trip only the
  same way: a side channel for the rest.
- **Two formats come close: LinkML and SHACL.** LinkML has almost every hygm
  concept by name, including inheritance with refinement, enums, keys,
  counts, bounds, defaults, units, aliases, inverse, symmetric and imports.
  It lacks relation properties as a first-class idea. SHACL, read together
  with the RDFS or OWL it sits on, carries properties with facets, counts,
  value lists and relation ranges. It lacks keys, abstract, inverse and
  symmetric. Both can round-trip with annotations, as OWL does.
- **The property-graph formats are projections, not exports.** A GQL graph
  type, a Neo4j graph type and Memgraph's own schema each hold labels,
  property types, required properties and relation endpoints. None holds
  descriptions in the type itself, counts, inverse, facets beyond type and
  nullability, or individuals. hygm can import them (with care about
  hierarchy) and project to them, but not export to them losslessly.
- **Memgraph's schema information and SQL catalogs are imports of live
  structure.** They say what a database holds, not what a domain means. A
  caller fetches them and passes them in; hygm stays stateless.
- **JSON Schema and GraphQL SDL are projections.** They describe documents and
  APIs. They have no edges with properties and no endpoints, so a graph model
  loses its shape on the way.

## What a hygm model holds (the baseline)

From `hygm/docs/contract.md` and `hygm/README.md`. A model has:

| Area | What it carries |
|---|---|
| Node types | label, description, `parents` (multiple, a DAG), `abstract`, `disjoint_with`, `key`, `iri` |
| Relation types | label, description, `start_labels`/`end_labels`, properties, `min_count`/`max_count` per start node, `inverse_of`, `symmetric` |
| Properties | name, logical type (`string`, `integer`, `float`, `decimal`, `boolean`, `date`, `datetime`, `json`), `required`, `values` (an enum), `min_count`/`max_count` (lists), `default`, `value`, `minimum`/`maximum`, `unit` |
| Refinement | a subtype narrows an inherited property (4.15) or relation (`relation_restrictions`, 4.16) |
| Names | `synonyms`, `names` per language, `aliases` (former names), `provenance` |
| Model | the `ontology` block (scope, competency questions, conventions), `imports`, `individuals` |
| Profiles | per-consumer settings that never change the core's meaning |

The map's terms decide what "support" means for each format:

- **Import**: the format becomes a model. It refuses what it can't carry.
- **Export**: the model becomes the format with no loss; importing it back
  gives the same model.
- **Projection**: the model becomes what one product needs. One-way and
  deliberately partial.

So a format that can't hold a hygm feature, and has nowhere to put it, can
be imported and projected to, but not exported to.

## The candidates

### 1. ISO GQL graph types (ISO/IEC 39075:2024)

GQL is the ISO property-graph query language, first edition 2024, with a
corrigendum (Cor 1) since. Its clause 4.13.2 defines graph types and graph
element types: node types, edge types, property types and key label sets,
and clause 12 has `CREATE GRAPH TYPE`
([FDIS table of contents](https://cdn.standards.iteh.ai/samples/76120/f29557f998604a4d889d64a51862f92d/ISO-IEC-FDIS-39075.pdf)).
The normative text is paid; the feature summary below follows the PG-Schema
paper's comparison of GQL's first version
([Angles et al., PG-Schema, Proc. ACM Manag. Data 2023](https://arxiv.org/abs/2211.10962)).

| hygm | GQL graph type |
|---|---|
| node type, label | node type with a label set |
| relation type, endpoints | edge type with source and destination node types; directed or undirected |
| property, type | property type with a value type |
| `required` | a value type that is `NOT NULL` |
| `parents` | none. A subtype's ancestor labels can be listed in its label set, but nothing marks them as inheritance |
| `key` | none in the first edition (no key or uniqueness constraints) |
| `values` | none (no enum value type) |
| `abstract`, `disjoint_with` | none |
| counts, bounds, `default`, `value`, `unit` | none |
| `inverse_of` | none; `symmetric` maps loosely to an undirected edge type |
| descriptions, names, synonyms, aliases | none |
| `imports`, individuals, `ontology` block | none |

- **Round trip:** no. Most of a model has no place to go, and GQL defines no
  annotation mechanism for a graph type.
- **Import / export:** import yes, for a schema someone already wrote in GQL.
  Hierarchy has to be guessed from label-set containment, which is ambiguous,
  so an importer should leave `parents` empty unless told otherwise.
  Projection yes: a product that speaks GQL wants a graph type. Not an
  export.
- **Maturity:** an ISO standard, but graph types are a thin part of the first
  edition. The PG-Schema authors expect a richer schema language in a later
  edition.
- **Parsers:** no maintained Python or Rust library parses GQL graph types.
  The openGQL project publishes an ANTLR grammar for the 2024 standard
  ([opengql/grammar](https://github.com/opengql/grammar), Apache-2.0).
  ANTLR generates Python parsers; Rust targets for ANTLR are third-party.

### 2. PG-Schema

A schema language for property graphs from the LDBC working group behind
GQL, meant to feed a later GQL edition
([arXiv 2211.10962](https://arxiv.org/abs/2211.10962)). It adds what GQL's
first edition lacks.

| hygm | PG-Schema |
|---|---|
| node and relation types, endpoints | node types and edge types; endpoints may be alternatives |
| `parents` (multiple) | inheritance by composing earlier types (`&`); edge types extend edge types |
| `abstract` | `ABSTRACT` types |
| properties, `required` | typed properties, `OPTIONAL` for the not-required ones |
| `key` | PG-Keys: `EXCLUSIVE MANDATORY SINGLETON` over a property |
| `imports` | `IMPORTS` of graph types |
| open vs closed | `OPEN` types and `STRICT`/`LOOSE` graph types (hygm is always open: declared properties are a floor) |
| `values`, bounds, `default`, `value`, `unit` | none in the paper; a property-constraints extension (PG-Schema-PC) adds range and cardinality constraints on properties |
| relation counts | not in PG-Schema; the paper names general cardinality as a possible extension |
| inverse, symmetric, disjoint, descriptions, names, individuals | none |

- **Round trip:** no, for the same reasons as GQL, though less is lost.
- **Import / export:** import and projection, if a product adopts it. Today
  no product does.
- **Maturity:** a research proposal, not a standard. One prototype exists.
- **Parsers:** Rust: the `pgschema` crate, "a prototype of PG-Schema with
  property constraints", part of rudof
  ([rudof-project/rudof, pgschema](https://github.com/rudof-project/rudof/tree/master/pgschema)).
  Python: only through rudof's Python bindings (`pyrudof`), if they expose
  it. The paper points to a parser artifact on Zenodo.

### 3. Neo4j's schema

Neo4j has constraints (property uniqueness, existence, property type, and
node or relationship keys; all but uniqueness are Enterprise Edition)
([Neo4j constraints](https://neo4j.com/docs/cypher-manual/current/schema/constraints/)).
Since 2026.02 (preview) and 2026.06 (generally available) it also has
**graph types** in Cypher 25, Enterprise Edition
([Neo4j graph types](https://neo4j.com/docs/cypher-manual/current/schema/graph-types/)).

| hygm | Neo4j graph type |
|---|---|
| node type | node element type with an identifying label |
| `parents` | implied labels, added to every node with the identifying label: the flattened ancestor list, not a hierarchy |
| relation type, endpoints | relationship element type with optional source and target labels; one label per end |
| property type, `required` | property type, `NOT NULL` |
| `key` | `IS KEY` (existence plus uniqueness) |
| `values`, counts, bounds, defaults, inverse, symmetric, descriptions | none |

Graph types are open: they constrain only what they name
([set graph types](https://neo4j.com/docs/cypher-manual/current/schema/graph-types/set-graph-types/)).

- **Round trip:** no.
- **Import / export:** import and projection. A graph type's implied labels
  give a better hint at hierarchy than GQL's label sets, since one label is
  marked as identifying. Not an export.
- **Parsers:** none for the DDL. The caller reads the graph type through the
  database (`SHOW CURRENT GRAPH TYPE`) with the official drivers, which
  matches hygm's stateless rule.

The Neo4j GraphQL Library also describes a graph in GraphQL SDL, with
`@node`, `@relationship` and `@relationshipProperties` directives
([directives](https://neo4j.com/docs/graphql/current/directives/)); see
GraphQL below.

### 4. Memgraph's schema information

Memgraph describes a running database three ways:

- `SHOW SCHEMA INFO` (with `--schema-info-enabled`) returns JSON: `nodes` by
  label set with a `count` and, per property, its `count`,
  `filling_factor` and observed `types`; `edges` with `type`,
  `start_node_labels`, `end_node_labels` and properties; `node_constraints`
  (`unique`, `existence`, `data_type`); `node_indexes`; `edge_indexes`; and
  `enums` with their values. When descriptions are set, matching entries
  carry a `description`
  ([schema](https://memgraph.com/docs/querying/schema)).
- Constraints: existence (one label, one property), uniqueness (one or more
  properties) and data type (`IS TYPED`), all on nodes only
  ([constraints](https://memgraph.com/docs/fundamentals/constraints)).
  Enums are created with their values and typed onto properties
  ([data types](https://memgraph.com/docs/fundamentals/data-types)).
- Server-side descriptions on the database, labels, edge types, and label
  and edge-type properties (`SET DESCRIPTION`, `SHOW DESCRIPTIONS`)
  ([server-side descriptions](https://memgraph.com/docs/database/database-management/server-side-descriptions)).

| hygm | Memgraph |
|---|---|
| node type | a label (the schema info groups nodes by label set) |
| `parents` | none: an ancestor label and an extra label look the same |
| relation type, endpoints | edge type with observed start and end labels |
| property type | observed types; `IS TYPED` constraint when declared |
| `required` | existence constraint; also guessable from `filling_factor` 100% |
| `key` | uniqueness constraint (Memgraph has no key constraint, so `required` comes from existence constraints) |
| `values` | an enum, when the property is typed with it |
| descriptions | server-side descriptions: one plain text per element, no languages |
| `decimal` | none: Memgraph has no decimal type |
| counts, bounds, defaults, `value`, inverse, symmetric, abstract, disjoint, synonyms, names, aliases, individuals | none |
| relation constraints | none: no constraints on edges |

- **What it is:** a description of the data in one database, not a design.
  Observed types and endpoints can contradict each other or be accidental.
  An importer should mark what it infers with `provenance: {source:
  catalog}` (or a new source name) and confidence, and let lint report it
  as `unreviewed`.
- **Round trip:** no. hygm already writes a projection to Memgraph (the
  Memgraph plan, contract 7.1: constraints, indexes, enums). Adding
  `SET DESCRIPTION` statements to that plan would carry descriptions too.
  Reading the result back loses hierarchy, counts, facets, inverse and the
  rest.
- **Import / export:** import yes, with the caller running the query and
  passing the JSON in. Projection yes (the plan exists). Not an export.
- **Value:** it is the native format of Memgraph, so it is how an ontology
  gets bootstrapped from an existing Memgraph database, and how hygm can
  diff a model against what a database actually holds.
- **Parsers:** plain JSON in both languages. No library needed.

### 5. SQL catalogs (information_schema)

The SQL standard's information schema has views for `tables`, `columns`
(with `data_type`, `is_nullable`, `column_default`), `table_constraints`,
`key_column_usage`, `referential_constraints` and `check_constraints`
([PostgreSQL: the information schema](https://www.postgresql.org/docs/current/information-schema.html)).
Comments are not in the standard views; each database keeps them in its own
catalog.

| hygm | SQL catalog |
|---|---|
| node type | a table (a guess: join tables become relations) |
| property, type, `required` | column, data type, `NOT NULL` |
| `key` | primary key or a unique constraint |
| relation type, endpoints | foreign key (or a join table with two) |
| `default` | column default (often an expression, not a value) |
| `values`, bounds | check constraints, as SQL text to parse; or a database's enum type |
| `decimal` | `NUMERIC`/`DECIMAL` |
| descriptions | vendor-specific comments, not in `information_schema` |
| hierarchy, inverse, symmetric, names, synonyms, individuals | none |

- **Round trip:** no. Many models share one schema and the reverse.
- **Import / export:** import yes; the contract already plans
  `CatalogStrategy` ("tables, columns, keys, foreign keys, in a documented
  source-neutral shape", section 8), producing a model and a mapping. The
  source-neutral shape is the point: each database's catalog differs, and
  the caller fetches it. SQL DDL out is a projection, and only if a product
  needs it.
- **Maturity:** universal.
- **Parsers:** the catalog is query results, not text. A shape of rows in
  JSON needs no parser. Check constraints and defaults are SQL fragments;
  hygm should take only the simple cases (`IN (...)`, `BETWEEN`) and leave
  the rest as provenance notes rather than parse SQL.

### 6. SHACL

The W3C language for validating RDF graphs: a Recommendation since July
2017 ([SHACL](https://www.w3.org/TR/shacl/)). SHACL 1.2 is a Working Draft
as of 17 December 2026 ([SHACL 1.2 Core](https://www.w3.org/TR/shacl12-core/)).

| hygm | SHACL (with the RDFS/OWL it sits on) |
|---|---|
| node type | a node shape targeting a class (`sh:targetClass`, or a shape that is also a class) |
| `parents` | `rdfs:subClassOf` in the data or shapes graph; SHACL has no hierarchy of its own |
| property, type | property shape with `sh:path`, `sh:datatype` |
| relation type, end labels | property shape with `sh:class` (the range) |
| `required`, counts | `sh:minCount`, `sh:maxCount` |
| `values` | `sh:in` |
| `minimum`, `maximum` | `sh:minInclusive`, `sh:maxInclusive` |
| `value` | `sh:hasValue` |
| `default` | `sh:defaultValue` (non-validating) |
| descriptions, display names | `sh:name`, `sh:description` (non-validating) |
| refinement in a subtype | a subclass's own shape adds constraints; constraints only add up, which matches hygm's narrowing |
| relation restrictions | a property shape on the subtype's shape with a narrower `sh:class` or counts |
| `key` | none in 1.0. 1.2 drafts list `sh:uniqueValuesFor`; its fit to `key` needs checking when 1.2 is final |
| `unit` | none in 1.0; listed among 1.2's non-validating metadata |
| `abstract`, `inverse_of`, `symmetric`, `disjoint_with` | none (they live in OWL, alongside) |
| relation properties | none: RDF edges have no properties (1.2 adds shapes for reifiers) |
| individuals | data, not shapes; the same RDF graph can carry them |
| synonyms, names | via SKOS and `rdfs:label` beside the shapes, as the OWL importer reads them now |

- **Round trip:** yes, if the export writes SHACL and OWL into one graph and
  keeps `hygm:` annotations for the rest, as the OWL export does. SHACL
  alone, no.
- **Import / export:** both. SHACL is how many published vocabularies state
  their constraints, so import has real input. The EU's DCAT-AP, for one,
  ships its rules as SHACL shapes
  ([SEMICeu/DCAT-AP releases](https://github.com/SEMICeu/DCAT-AP)).
  A SHACL import can reuse the OWL importer's RDF reading.
- **Maturity:** a W3C Recommendation with several validators and wide use in
  data catalogues and enterprise knowledge graphs.
- **Parsers:** Python: rdflib (already hygm's `owl` extra) reads the triples;
  pySHACL validates
  ([RDFLib/pySHACL](https://github.com/RDFLib/pySHACL), Apache-2.0, SHACL
  1.0). Rust: rudof has a `shacl` crate and converters between shape
  languages ([rudof](https://github.com/rudof-project/rudof),
  Apache-2.0/MIT); Oxigraph's crates parse RDF
  ([oxigraph](https://github.com/oxigraph/oxigraph)).

ShEx, the other RDF shape language, carries much the same (shapes, triple
constraints with cardinality, value sets, `CLOSED`, inverse arcs). It is a
W3C Community Group report (2.1, October 2019), not a W3C standard
([ShEx 2.1](https://shex.io/shex-semantics/)), and less used. rudof covers
it in Rust, and converts SHACL to ShEx. Not worth its own importer before
SHACL.

### 7. LinkML

A YAML modeling language for linked data, Apache-2.0, with generators to
many other formats ([LinkML](https://linkml.io/linkml/)). Its metamodel is
the closest to hygm's of anything surveyed
([metamodel source](https://github.com/linkml/linkml-model)).

| hygm | LinkML |
|---|---|
| node type, description | class, `description` |
| `parents` (multiple) | `is_a` (one parent) plus `mixins` (many) |
| `abstract` | `abstract` |
| `disjoint_with` | `disjoint_with` |
| property, type | slot with a `range` (a type or enum) |
| `required`, counts | `required`, `multivalued`, `minimum_cardinality`, `maximum_cardinality` |
| `values` | an enum's `permissible_values`, each with its own description and `meaning` (an ontology IRI) |
| `minimum`, `maximum` | `minimum_value`, `maximum_value` |
| `default` | `ifabsent` |
| `value` | `equals_string` (and related) |
| `unit` | `unit` (with UCUM codes) |
| `key` | `identifier`, `key`, or `unique_keys` (named compound keys) |
| refinement in a subtype | `slot_usage`, whose constraints "are always additive" ([slots](https://linkml.io/linkml/schemas/slots.html)) |
| relation type, endpoints | a slot whose range is a class; its domain is the class that uses it |
| `inverse_of`, `symmetric` | `inverse`, `symmetric` |
| relation properties | none directly: a relation with properties becomes a class marked `represents_relationship` (status "testing" in the metamodel) |
| relation counts | the slot's cardinality |
| synonyms, names, aliases | `aliases`, `structured_aliases` with `in_language`, `local_names` |
| `iri` | `class_uri`, `slot_uri` |
| `imports`, `ontology` block | `imports`; schema-level `description`, `version` |
| profiles, provenance | `annotations` (free key-value) |
| individuals | instance data in separate files, validated against the schema |

- **Round trip:** likely yes. The gaps are relation properties (a modeling
  convention LinkML is still settling) and hygm-only details, which fit in
  `annotations`. One mismatch to settle: LinkML defines slots once and
  reuses them across classes, while hygm declares properties per type, as
  OWL export already handles by giving each property its own IRI.
- **Import / export:** both. LinkML is also a hub. Its generators write JSON
  Schema, SHACL, ShEx, OWL, SQL DDL, GraphQL, Protobuf, Pydantic, Rust and
  more; its schema-automator imports OWL, RDFS, SHACL, SQL, JSON Schema, XSD
  and others ([schema-automator CLI](https://linkml.io/schema-automator/cli.html)).
  A hygm ↔ LinkML bridge would reach those formats, at LinkML's fidelity,
  without hygm owning each one.
- **Maturity:** active, used in biomedical and environmental data (the
  Biolink Model is written in LinkML,
  [biolink/biolink-model](https://github.com/biolink/biolink-model)), less
  known outside research data.
- **Parsers:** Python: the official `linkml` and `linkml-runtime` packages
  ([linkml/linkml](https://github.com/linkml/linkml)). Rust: LinkML's own
  Rust generator emits code from a schema but is "still under development"
  ([Rust generator](https://linkml.io/linkml/generators/rust.html)); no
  official runtime reads a schema. A LinkML schema is plain YAML, so a Rust
  reader for the subset hygm needs is small.

### 8. JSON Schema

The JSON vocabulary for describing JSON documents; draft 2020-12 is the
current published dialect
([validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation)).
hygm already ships JSON Schemas *of its own file format*; this section is
about describing a model's *instances* in JSON Schema.

| hygm | JSON Schema |
|---|---|
| node type | an object schema in `$defs` |
| property, type, `required` | `properties`, `type`, `required` |
| `values`, `value` | `enum`, `const` |
| `minimum`, `maximum` | `minimum`, `maximum` (numbers only; dates as `format: date` strings) |
| counts on a list | `minItems`, `maxItems` |
| `default`, description | `default`, `description`, `title` (annotations) |
| `parents` | `allOf` of the parent's schema: composition, not a named hierarchy |
| relation types, endpoints | none: a nested object or a `$ref` is containment, not an edge |
| `key` | none (no uniqueness across documents) |
| inverse, symmetric, abstract, disjoint, names, synonyms, individuals | none |

- **Round trip:** no.
- **Import / export:** projection, and a useful one: a JSON Schema per node
  type is what an LLM's structured output or an agent tool's parameters
  take, so producers that extract nodes from text could use it. Import is
  weak: a document schema does not say which nested objects are entities
  and which are values.
- **Maturity:** ubiquitous (OpenAPI, tool definitions, configuration).
- **Parsers:** Python `jsonschema`
  ([python-jsonschema/jsonschema](https://github.com/python-jsonschema/jsonschema));
  Rust `jsonschema`
  ([Stranger6667/jsonschema](https://github.com/Stranger6667/jsonschema)).
  Writing one needs no library.

### 9. GraphQL SDL

The schema language of GraphQL APIs. The latest edition is September 2026
([GraphQL editions](https://spec.graphql.org/)); its type system is
described in, for example, the October 2021 edition
([GraphQL spec](https://spec.graphql.org/October2021/)).

| hygm | GraphQL SDL |
|---|---|
| node type | object type |
| `parents`, `abstract` | interfaces (which may implement interfaces); fields are not inherited and must be redeclared |
| property, type | field with a scalar type; `Int` is 32-bit, so `integer` doesn't fit without a custom scalar |
| `required` | non-null `!` |
| list properties | list types `[T]` |
| `values` | enum type |
| relation type, endpoints | a field whose type is an object type; direction and properties need directives |
| descriptions | descriptions (Markdown strings) |
| everything else | custom directives, which are only as standard as whoever defines them |

- **Round trip:** only with hygm-owned directives, which no one else reads.
- **Import / export:** projection for products that expose a GraphQL API.
  Import is possible from schemas written for the Neo4j GraphQL Library,
  whose `@node`, `@relationship` and `@relationshipProperties` directives
  carry a graph's shape; plain API schemas say less.
- **Maturity:** very widely used for APIs; rarely used as an ontology.
- **Parsers:** Python `graphql-core`
  ([graphql-python/graphql-core](https://github.com/graphql-python/graphql-core));
  Rust `apollo-parser` and `apollo-compiler`
  ([apollographql/apollo-rs](https://github.com/apollographql/apollo-rs)).

### 10. SKOS

The W3C vocabulary for thesauri and taxonomies, a Recommendation since 2009
([SKOS Reference](https://www.w3.org/TR/skos-reference/)). Concepts are
individuals linked by `skos:broader`/`skos:narrower`, not classes; the
spec says SKOS is "not a formal knowledge representation language".

| hygm | SKOS |
|---|---|
| `names`, `synonyms` | `skos:prefLabel`, `skos:altLabel` (hygm's OWL import already reads these) |
| description | `skos:definition` |
| `parents` | `skos:broader`, if the caller treats concepts as types |
| individuals | `skos:Concept`s, if the caller treats concepts as instances |
| properties, relations, keys, facets | none |

- **Round trip:** no.
- **Import / export:** import of a taxonomy, either as a type hierarchy or as
  individuals of one `Concept` type; the caller has to choose, since SKOS
  does not say. Export of a type hierarchy as a concept scheme is a
  projection for taxonomy tools.
- **Parsers:** rdflib in Python, Oxigraph's crates in Rust.

### 11. RDFS without OWL

RDF Schema 1.1 is a Recommendation; RDF 1.2 Schema is a Working Draft as
of November 2026 ([RDF 1.2 Schema](https://www.w3.org/TR/rdf12-schema/)). It
has classes, `subClassOf`, properties with `domain` and `range`, and
labels and comments. It has no cardinality, keys or enumerations; the
spec leaves those to "richer Web Ontology languages such as OWL".

- hygm's OWL importer looks for `owl:Class`, `owl:ObjectProperty` and
  `owl:DatatypeProperty` (`strategies/owl.py`). An RDFS-only vocabulary
  declares `rdfs:Class` and `rdf:Property`, so the importer would need to
  read those too, splitting properties into relations and data properties
  by their range.
- Schema.org is the largest such vocabulary: types in a multiple-inheritance
  hierarchy, properties with several domains and ranges given by
  `domainIncludes`/`rangeIncludes` ([schema.org data model](https://schema.org/docs/datamodel.html)).
- **Round trip:** a subset of OWL's; export is the OWL export with the OWL
  terms dropped, so it is a projection.
- **Worth it as an extension of the OWL import**, not as a format of its
  own.

### 12. Others considered

- **Avro and Protocol Buffers** describe serialized records: no edges, no
  hierarchy in Protobuf, no shared identity. Not useful as ontology
  formats. LinkML already generates Protobuf if anyone needs it.
- **DCTAP** (tabular application profiles) is a spreadsheet way to write
  shapes; rudof converts it to ShEx. Interesting for business users, too
  niche for now.
- **OWL** is already imported and exported (contract, section 10). It
  stays the reference for what a full round trip looks like.

## Comparison

"Round trip" means hygm → format → hygm gives the same model. "Near" means
yes with `hygm:` annotations or similar for what the format lacks.

| Format | Hierarchy | Keys | Enums | Facets and counts | Relation properties | Descriptions | Round trip | Makes sense as | Python | Rust | Standing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OWL (today) | yes | yes | yes | yes | annotations | yes | yes (with `hygm:`) | import, export | rdflib | Oxigraph crates | W3C Recommendation |
| LinkML | yes | yes | yes, with meanings | yes | as a class | yes | near | import, export, hub | official | generator only | active, research data |
| SHACL (+ OWL) | via RDFS | 1.2 draft | yes | yes | no (1.2 reifiers) | yes | near | import, export | rdflib, pySHACL | rudof, Oxigraph | W3C Recommendation |
| GQL graph type | no | no | no | type and `NOT NULL` | yes | no | no | import, projection | ANTLR grammar | ANTLR grammar | ISO standard, thin on schema |
| PG-Schema | yes | yes (PG-Keys) | no | partly (PC extension) | yes | no | no | import, projection | none | `pgschema` prototype | research proposal |
| Neo4j graph type | flattened | yes | no | type and `NOT NULL` | yes | no | no | import, projection | driver | driver | product feature, 2026 |
| Memgraph schema info | no | uniqueness | yes | type, existence | yes | yes | no | import, projection (plan exists) | JSON | JSON | product feature |
| SQL catalog | no | yes | sometimes | type, nullability | via join tables | vendor comments | no | import (planned) | rows | rows | universal |
| JSON Schema | composition | no | yes | yes | no | yes | no | projection | jsonschema | jsonschema | ubiquitous |
| GraphQL SDL | interfaces | no | yes | non-null, lists | directives | yes | no | projection, import (Neo4j style) | graphql-core | apollo-rs | ubiquitous for APIs |
| SKOS | concepts | no | no | no | no | yes | no | import (taxonomies) | rdflib | Oxigraph crates | W3C Recommendation |
| RDFS only | yes | no | no | no | no | yes | no | import (extend OWL) | rdflib | Oxigraph crates | W3C Recommendation |

## Which look most valuable (unranked)

The order is #808's decision. These stand out, for different reasons:

- **Memgraph's schema information**: the native format of Memgraph, and the
  only way to start an ontology from a graph that already exists or to
  check a model against one. The projection side (the Memgraph plan) exists;
  the import side and descriptions are missing.
- **SQL catalogs**: already planned as `CatalogStrategy`, and the source of
  most enterprise data that becomes a graph.
- **LinkML**: the closest model to hygm and a hub to many other formats, so
  one bridge buys a lot of reach.
- **SHACL**: the W3C standard for constraints, with real published shapes to
  import, and an export that sits naturally beside the existing OWL export.
- **GQL graph types**: the ISO standard for property-graph schemas, the
  natural projection for products that speak GQL, even though the first
  edition carries little. Neo4j graph types and PG-Schema follow the same
  shape, so one design covers all three.
- **JSON Schema**: a cheap projection with immediate use for LLM structured
  output and agent tools.

Notes for the decision:

- **The Rust crate reads no RDF today.** OWL, SHACL, SKOS and RDFS in Rust
  would need an RDF parser (Oxigraph's crates or rudof's). The JSON-shaped
  imports (Memgraph's schema information, a SQL catalog shape, LinkML's YAML,
  JSON Schema) need nothing new in either language.
- **Imports of live structure need a provenance source.** `provenance.source`
  has `catalog` for SQL; a Memgraph schema import may need its own value, or
  may reuse `catalog`.
- **Hierarchy is the hardest thing to import from property-graph formats.**
  GQL, Neo4j and Memgraph all flatten ancestors into label sets. An importer
  should not invent `parents` from co-occurring labels without the caller
  asking.

## Sources

Primary sources are linked inline. hygm facts come from
`hygm/docs/contract.md`, `hygm/README.md` and
`hygm/src/hygm/strategies/owl.py` at `82c11af`. The GQL feature summary
comes from the PG-Schema paper, since the standard's text is not public.
