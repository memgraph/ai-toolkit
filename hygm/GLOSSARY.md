# hygm

hygm is a general, stateless ontology processor. It reads an ontology from
any format it imports, decides what the ontology means, and hands every
consumer the same ontology in the shape that consumer needs. It keeps
nothing: storing, versioning and acting on an ontology belong to the
consumers. `docs/contract.md` is the normative contract; this file fixes the
words.

## The ontology

**Ontology**:
A description of what a graph holds: its node types, relation types,
properties, hierarchy, keys and individuals, with their meaning.
_Avoid_: schema, graph model, data model

**Model file**:
hygm's own file format for an ontology. "hygm model" names this format and
nothing else.
_Avoid_: model (for the ontology itself), schema file

**Node type**:
A kind of entity in the domain, named by its label, such as `Customer`.
_Avoid_: class, label (for the type itself), entity type

**Relation type**:
A kind of relationship between node types, with the node types it may start
and end at.
_Avoid_: edge type, relationship type, object property

**Property**:
A named, typed value a node type or relation type carries.
_Avoid_: attribute, field, column

**Key**:
The properties whose values identify one instance of a node type; equal key
values mean one entity.
_Avoid_: primary key, id

**Individual**:
A named instance that belongs to the ontology itself, such as a fixed
country or status.
_Avoid_: instance (for data), seed row

**Alias**:
A former name of a type or property, kept so old queries keep their meaning.
_Avoid_: old name, synonym (a synonym is a current alternative name)

**Provenance**:
What produced a fact in the ontology, how confident it was, and whether a
Modeler reviewed it.
_Avoid_: source (alone), lineage

**Inferred**:
A fact whose provenance says a producer made it and no Modeler has reviewed
it yet.
_Avoid_: guessed, unconfirmed, draft

**Modeler**:
A person who writes or confirms the ontology.
_Avoid_: user, admin, author (for people only)

## What hygm does

**Import**:
Turning a format into an ontology. An import refuses what it can't carry.
_Avoid_: load, parse, convert

**Export**:
Turning an ontology into a format, losing no meaning: importing the export
back gives the same ontology.
_Avoid_: serialize, dump, save

**Resolved form**:
hygm's canonical output: one valid ontology with imports, inheritance and
restrictions worked out, so its readers only parse it. Every projection is
made from it.
_Avoid_: compiled model, normalized model, projection (it is not one)

**Projection**:
What one consumer needs, made from the resolved form. It goes one way and is
deliberately partial, but only where its coverage table says so.
_Avoid_: plan, view, rendering, export (an export loses nothing)

**Coverage table**:
A projection's list of every feature of the resolved form, each marked
carried, ignored (with the reason) or refused.
_Avoid_: mapping table, support matrix

**Fingerprint**:
A stable hash of an ontology's resolved form, the same in every language.
Consumers compare fingerprints to tell whether something they hold is stale.
_Avoid_: checksum, version, hash (alone)

**Validation**:
The checks every ontology passes before anyone uses it; an invalid ontology
gets no resolved form and no projection.
_Avoid_: gate, verify

**Lint**:
Design-guideline advice on a valid ontology; it never refuses one.
_Avoid_: validation (lint is advice), warnings

**Operation**:
One change to an ontology, a pure function from an ontology to an ontology,
such as renaming a node type.
_Avoid_: change, edit, migration (migrating data is the consumer's)

**Diff**:
The operations that turn one ontology into another.
_Avoid_: delta, patch

**Producer**:
Anything that makes an ontology, and optionally a mapping, from some input:
an OWL file, a SQL catalog, text. Its output passes validation like any
other.
_Avoid_: generator, strategy (in prose), extractor

## What belongs to consumers

**Consumer**:
Anything that reads hygm's output: a Memgraph product, an ai-toolkit tool,
or a tool outside Memgraph.
_Avoid_: client, user, integration

**Profile**:
Settings one consumer needs that must travel with the ontology, kept inside
the model file under a name that consumer owns and registers.
_Avoid_: extension, plugin, namespace

**Mapping**:
A separate file that says which source each type and property comes from.
An ontology without a mapping is complete.
_Avoid_: binding (a consumer's own word), source config

**Conformance fixtures**:
The shared files, with their expected results, that every hygm
implementation in every language must reproduce exactly.
_Avoid_: test data, golden files

## What fits where

hygm and each consumer know as little about each other as possible. To place
a feature, ask in order:

1. **Is it about the domain, and would every consumer read it the same
   way?** It goes in the **core** of the ontology (node types, properties,
   keys, aliases, provenance).
2. **Does only one consumer need it, but it must travel with the ontology**
   (survive export and import, or reach another copy of that consumer)? It
   goes in that consumer's **profile**.
3. **Otherwise** it is the **consumer's own state**: stored ontologies,
   versions, history, authors, bindings to sources, confirmations, data
   checks, migrations.

A profile setting moves into the core only when a second consumer needs it
with the same meaning.

| Concern | Lives in |
|---|---|
| what an ontology means; validation, lint, resolve, diff, operations | hygm |
| import, export, projections, the fingerprint function | hygm |
| matching one ontology to another (no source needed) | hygm (not yet specified) |
| settings one consumer needs carried with the ontology | that consumer's profile |
| storing ontologies, versions, history, who changed what | the consumer |
| reaching sources, reading their catalogs, running queries | the consumer, which passes what it read to hygm |
| matching a source to an ontology, checking it against data | the consumer |
| LLM proposers | outside hygm; their output passes validation like any producer's |
