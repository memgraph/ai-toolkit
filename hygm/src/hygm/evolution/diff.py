"""The operations between two models (docs/contract.md, section 11)."""

from collections.abc import Mapping, Sequence
from typing import Any

from ..types import HygmModel, NodeType, Property, RelationType
from .apply import apply
from .operations import (
    AddIndividual,
    AddNodeType,
    AddProperty,
    AddRelationType,
    Kind,
    Operation,
    OrderIndividuals,
    OrderNodeTypes,
    OrderProperties,
    OrderRelationTypes,
    ProfileLevel,
    RemoveIndividual,
    RemoveNodeType,
    RemoveProperty,
    RemoveRelationType,
    RenameNodeType,
    RenameProperty,
    RenameRelationType,
    SetAbstract,
    SetAliases,
    SetDescription,
    SetDisjointWith,
    SetEndpoints,
    SetImports,
    SetIndividual,
    SetInverse,
    SetIri,
    SetKey,
    SetNames,
    SetOntology,
    SetParents,
    SetProfile,
    SetProperty,
    SetProvenance,
    SetRelationCounts,
    SetRelationRestrictions,
    SetSymmetric,
    SetSynonyms,
)


def diff(a: HygmModel, b: HygmModel) -> tuple[Operation, ...]:
    """The operations that turn `a` into `b`: ``apply(a, diff(a, b)) == b``.

    A rename is told from a removal and an addition by `b`'s aliases (4.19):
    a type of `b` that `a` lacks, with an alias naming a type of `a` that
    `b` lacks, is that type renamed, and likewise a property within one
    type. Of several such aliases the latest wins. Anything else renamed,
    individuals included, comes out as remove plus add; a caller that knows
    better (derivation's merges) records its own operations instead.

    The list is meant to be applied whole, as apply() does, validating only
    the result: it renames first, then removes what `b` lacks, then adds and
    changes types and individuals, then fixes the order, and a step in
    between may name something a later step adds. A type added whole, or a
    property or individual set whole, carries every key.
    """
    renames = _renames(a, b)
    a = apply(a, renames, validate=False)
    ops: list[Operation] = list(renames)
    b_nodes = {t.label: t for t in b.node_types}
    b_relations = {r.label: r for r in b.relation_types}
    b_individuals = {i.id: i for i in b.individuals}
    a_nodes = {t.label: t for t in a.node_types}
    a_relations = {r.label: r for r in a.relation_types}
    a_individuals = {i.id: i for i in a.individuals}
    ops += [RemoveNodeType(t.label) for t in a.node_types if t.label not in b_nodes]
    ops += [RemoveRelationType(r.label) for r in a.relation_types if r.label not in b_relations]
    ops += [RemoveIndividual(i.id) for i in a.individuals if i.id not in b_individuals]
    for node in b.node_types:
        ops += _node_changes(a_nodes[node.label], node) if node.label in a_nodes else [AddNodeType(node)]
    for relation in b.relation_types:
        before = a_relations.get(relation.label)
        ops += _relation_changes(before, relation) if before else [AddRelationType(relation)]
    ops += _profile_changes(a.profiles, b.profiles, "model", None)
    if a.ontology != b.ontology:
        ops.append(SetOntology(b.ontology))
    if a.imports != b.imports:
        ops.append(SetImports(b.imports))
    for individual in b.individuals:
        before = a_individuals.get(individual.id)
        if before is None:
            ops.append(AddIndividual(individual))
        elif before != individual:
            ops.append(SetIndividual(individual))
    if _kept_order(a.node_labels(), b.node_labels()) != b.node_labels():
        ops.append(OrderNodeTypes(b.node_labels()))
    if _kept_order(a.relation_labels(), b.relation_labels()) != b.relation_labels():
        ops.append(OrderRelationTypes(b.relation_labels()))
    b_ids = tuple(b_individuals)
    if _kept_order(tuple(a_individuals), b_ids) != b_ids:
        ops.append(OrderIndividuals(b_ids))
    return tuple(ops)


def _renames(a: HygmModel, b: HygmModel) -> list[Operation]:
    """The renames `b`'s aliases record (4.19): types first, then properties, each applied before the next is sought."""
    ops: list[Operation] = []
    for t in b.node_types:
        former = _former(t.aliases, t.label, a.node_labels(), b.node_labels())
        if former is not None:
            ops.append(RenameNodeType(former, t.label))
    for r in b.relation_types:
        former = _former(r.aliases, r.label, a.relation_labels(), b.relation_labels())
        if former is not None:
            ops.append(RenameRelationType(former, r.label))
    a = apply(a, ops, validate=False)
    kinds: tuple[tuple[Kind, tuple[NodeType | RelationType, ...]], ...] = (
        ("node", b.node_types),
        ("relation", b.relation_types),
    )
    for kind, b_types in kinds:
        for t in b_types:
            for prop in t.properties:
                before = a.node_type(t.label) if kind == "node" else a.relation_type(t.label)
                if before is None:
                    continue
                names = tuple(p.name for p in before.properties)
                former = _former(prop.aliases, prop.name, names, tuple(p.name for p in t.properties))
                if former is not None:
                    rename = RenameProperty(kind, t.label, former, prop.name)
                    ops.append(rename)
                    a = apply(a, [rename], validate=False)
    return ops


def _former(aliases: tuple[str, ...], name: str, before: tuple[str, ...], after: tuple[str, ...]) -> str | None:
    """The latest of `aliases` naming what `before` has and `after` lacks, if `name` is new; else None."""
    if name in before:
        return None
    return next((alias for alias in reversed(aliases) if alias in before and alias not in after), None)


def _kept_order(before: Sequence[str], after: Sequence[str]) -> tuple[str, ...]:
    """The order removals and appended additions leave, before any reordering."""
    return (*(label for label in before if label in after), *(label for label in after if label not in before))


def _node_changes(a: NodeType, b: NodeType) -> list[Operation]:
    ops: list[Operation] = []
    if a.description != b.description:
        ops.append(SetDescription("node", b.label, b.description))
    if a.iri != b.iri:
        ops.append(SetIri("node", b.label, b.iri))
    if a.parents != b.parents:
        ops.append(SetParents(b.label, b.parents))
    if a.key != b.key:
        ops.append(SetKey(b.label, b.key))
    if a.abstract != b.abstract:
        ops.append(SetAbstract(b.label, b.abstract))
    if a.disjoint_with != b.disjoint_with:
        ops.append(SetDisjointWith(b.label, b.disjoint_with))
    if a.relation_restrictions != b.relation_restrictions:
        ops.append(SetRelationRestrictions(b.label, b.relation_restrictions))
    ops += _name_changes("node", a, b)
    ops += _profile_changes(_node_profiles(a), _node_profiles(b), "node", b.label)
    ops += _property_changes("node", b.label, a.properties, b.properties)
    return ops


def _relation_changes(a: RelationType, b: RelationType) -> list[Operation]:
    ops: list[Operation] = []
    if a.description != b.description:
        ops.append(SetDescription("relation", b.label, b.description))
    if a.iri != b.iri:
        ops.append(SetIri("relation", b.label, b.iri))
    if (a.start_labels, a.end_labels) != (b.start_labels, b.end_labels):
        ops.append(SetEndpoints(b.label, b.start_labels, b.end_labels))
    if (a.min_count, a.max_count) != (b.min_count, b.max_count):
        ops.append(SetRelationCounts(b.label, b.min_count, b.max_count))
    if a.inverse_of != b.inverse_of:
        ops.append(SetInverse(b.label, b.inverse_of))
    if a.symmetric != b.symmetric:
        ops.append(SetSymmetric(b.label, b.symmetric))
    ops += _name_changes("relation", a, b)
    ops += _profile_changes(a.profiles, b.profiles, "relation", b.label)
    ops += _property_changes("relation", b.label, a.properties, b.properties)
    return ops


def _name_changes(kind: Kind, a: NodeType | RelationType, b: NodeType | RelationType) -> list[Operation]:
    ops: list[Operation] = []
    if a.synonyms != b.synonyms:
        ops.append(SetSynonyms(kind, b.label, b.synonyms))
    if a.names != b.names:
        ops.append(SetNames(kind, b.label, b.names))
    if a.aliases != b.aliases:
        ops.append(SetAliases(kind, b.label, b.aliases))
    if a.provenance != b.provenance:
        ops.append(SetProvenance(kind, b.label, b.provenance))
    return ops


def _node_profiles(node: NodeType) -> dict[str, dict[str, Any]]:
    return {name: dict(settings) for name, settings in node.profiles.items()}


def _profile_changes(
    a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]], kind: ProfileLevel, label: str | None
) -> list[Operation]:
    # A property's profiles change with the rest of it, through SetProperty.
    return [
        SetProfile(name, b.get(name), kind, label)
        for name in (*a, *(name for name in b if name not in a))
        if a.get(name) != b.get(name)
    ]


def _property_changes(kind: Kind, label: str, a: tuple[Property, ...], b: tuple[Property, ...]) -> list[Operation]:
    before = {p.name: p for p in a}
    after = {p.name: p for p in b}
    ops: list[Operation] = [RemoveProperty(kind, label, p.name) for p in a if p.name not in after]
    for prop in b:
        if prop.name not in before:
            ops.append(AddProperty(kind, label, prop))
        elif before[prop.name] != prop:
            ops.append(SetProperty(kind, label, prop))
    names = tuple(p.name for p in b)
    if _kept_order([p.name for p in a], names) != names:
        ops.append(OrderProperties(kind, label, names))
    return ops
