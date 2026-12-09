"""Applying operations: each a pure function from a model to a model (docs/contract.md, section 11)."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

from ..errors import ModelError
from ..format import check_import_order, check_imports
from ..profiles import label_settings
from ..types import HygmModel, Individual, NodeType, Property, RelationType
from ..validation import validate_model
from .operations import (
    AddIndividual,
    AddNodeType,
    AddProperty,
    AddRelationType,
    MergeNodeTypes,
    MergeRelationTypes,
    Operation,
    OrderIndividuals,
    OrderNodeTypes,
    OrderProperties,
    OrderRelationTypes,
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

Owner = NodeType | RelationType


def apply(model: HygmModel, operations: Iterable[Operation], *, validate: bool = True) -> HygmModel:
    """`model` with `operations` applied in order; `model` itself is never changed.

    Only the result is validated, so a list may pass through invalid models
    on the way: removing a type leaves what names it for a later operation
    to change. Renames and merges carry through to everything naming what
    they rename.

    Args:
        model: The model to start from.
        operations: What to apply, in order.
        validate: False to skip validate_model() on the result, for a caller
            that applies a list in parts.

    Raises:
        ModelError: unknown_type, undeclared_property, duplicate_label,
            duplicate_property, unknown_individual, duplicate_individual or
            invalid_operation when an operation doesn't apply to the model it
            meets, naming which one; the codes of validate_model() when the
            result fails it; duplicate_label or duplicate_individual when
            the result lacks or changes a type or individual one of its
            imports declares, or two imports declare one differently; or
            invalid_operation when the result puts an imported declaration
            in an order a model file can't keep.
    """
    for index, operation in enumerate(operations):
        try:
            model = _APPLY[type(operation)](model, operation)
        except ModelError as e:
            raise ModelError(e.codes, f"Operation {index} ({operation.op}): {e}") from e
    if validate:
        result = validate_model(model)
        if not result.success:
            problems = "; ".join(issue.message for issue in result.critical_issues)
            codes = [issue.code or "invalid_format" for issue in result.critical_issues]
            raise ModelError(codes, f"The operations leave an invalid model: {problems}")
        check_imports(model)
        check_import_order(model)
    return model


def _node(model: HygmModel, label: str) -> NodeType:
    node = model.node_type(label)
    if node is None:
        raise ModelError("unknown_type", f"no node type {label!r}")
    return node


def _relation(model: HygmModel, label: str) -> RelationType:
    relation = next((r for r in model.relation_types if r.label == label), None)
    if relation is None:
        raise ModelError("unknown_type", f"no relation type {label!r}")
    return relation


def _owner(model: HygmModel, kind: str, label: str) -> Owner:
    return _node(model, label) if kind == "node" else _relation(model, label)


def _with(model: HygmModel, changed: Owner) -> HygmModel:
    """`model` with the type of `changed`'s kind and label replaced by it, in place."""
    if isinstance(changed, NodeType):
        return replace(model, node_types=tuple(changed if t.label == changed.label else t for t in model.node_types))
    return replace(
        model, relation_types=tuple(changed if r.label == changed.label else r for r in model.relation_types)
    )


def _declared(owner: Owner, name: str) -> Property:
    prop = next((p for p in owner.properties if p.name == name), None)
    if prop is None:
        raise ModelError("undeclared_property", f"{owner.label!r} declares no property {name!r}")
    return prop


def _free(model: HygmModel, kind: str, label: str) -> None:
    taken = model.node_labels() if kind == "node" else model.relation_labels()
    if label in taken:
        raise ModelError("duplicate_label", f"{kind} type {label!r} already exists")


def _relabel(labels: tuple[str, ...], source: str, target: str, *, drop: str | None = None) -> tuple[str, ...]:
    renamed = (target if label == source else label for label in labels)
    return tuple(dict.fromkeys(label for label in renamed if label != drop))


def _relabel_everywhere(model: HygmModel, source: str, target: str) -> HygmModel:
    """Every parent, endpoint, disjoint type and label-valued profile setting naming node type `source` names `target`."""
    nodes = tuple(
        replace(
            t,
            parents=_relabel(t.parents, source, target, drop=t.label),
            disjoint_with=_relabel(t.disjoint_with, source, target, drop=t.label),
            relation_restrictions=tuple(
                replace(r, end_labels=_relabel(r.end_labels, source, target)) if r.end_labels else r
                for r in t.relation_restrictions
            ),
        )
        for t in model.node_types
    )
    relations = tuple(
        replace(
            r,
            start_labels=_relabel(r.start_labels, source, target),
            end_labels=_relabel(r.end_labels, source, target),
        )
        for r in model.relation_types
    )
    profiles = {
        name: {
            key: target if key in label_settings(name, "model") and value == source else value
            for key, value in settings.items()
        }
        for name, settings in model.profiles.items()
    }
    individuals = tuple(replace(i, type=target) if i.type == source else i for i in model.individuals)
    return replace(model, node_types=nodes, relation_types=relations, profiles=profiles, individuals=individuals)


def _add_node_type(model: HygmModel, op: AddNodeType) -> HygmModel:
    _free(model, "node", op.node_type.label)
    return replace(model, node_types=(*model.node_types, op.node_type))


def _remove_node_type(model: HygmModel, op: RemoveNodeType) -> HygmModel:
    _node(model, op.label)
    return replace(model, node_types=tuple(t for t in model.node_types if t.label != op.label))


def _rename_node_type(model: HygmModel, op: RenameNodeType) -> HygmModel:
    _node(model, op.label)
    if op.to == op.label:
        raise ModelError("invalid_operation", f"renaming {op.label!r} to itself")
    _free(model, "node", op.to)
    model = replace(model, node_types=tuple(_renamed(t, op.to) if t.label == op.label else t for t in model.node_types))
    return _relabel_everywhere(model, op.label, op.to)


def _with_alias(aliases: tuple[str, ...], old: str, new: str) -> tuple[str, ...]:
    """`aliases` after renaming `old` to `new`: `old` last, and `new`, a current name again, no longer one (4.19)."""
    return (*(a for a in aliases if a not in (old, new)), old)


def _renamed(owner: Owner, to: str) -> Owner:
    return replace(owner, label=to, aliases=_with_alias(owner.aliases, owner.label, to))


def _merge_node_types(model: HygmModel, op: MergeNodeTypes) -> HygmModel:
    _node(model, op.label)
    _node(model, op.into)
    if op.label == op.into:
        raise ModelError("invalid_operation", f"merging {op.label!r} into itself")
    model = replace(model, node_types=tuple(t for t in model.node_types if t.label != op.label))
    return _relabel_everywhere(model, op.label, op.into)


def _add_relation_type(model: HygmModel, op: AddRelationType) -> HygmModel:
    _free(model, "relation", op.relation_type.label)
    return replace(model, relation_types=(*model.relation_types, op.relation_type))


def _remove_relation_type(model: HygmModel, op: RemoveRelationType) -> HygmModel:
    _relation(model, op.label)
    return replace(model, relation_types=tuple(r for r in model.relation_types if r.label != op.label))


def _rename_relation_type(model: HygmModel, op: RenameRelationType) -> HygmModel:
    _relation(model, op.label)
    if op.to == op.label:
        raise ModelError("invalid_operation", f"renaming {op.label!r} to itself")
    _free(model, "relation", op.to)
    model = replace(
        model,
        relation_types=tuple(_renamed(r, op.to) if r.label == op.label else r for r in model.relation_types),
    )
    return _relation_relabeled(model, op.label, op.to)


def _relation_relabeled(model: HygmModel, source: str, target: str) -> HygmModel:
    """Every `inverse_of`, relation restriction and individual's relationship naming relation type `source` names `target`."""
    relations = tuple(replace(r, inverse_of=target) if r.inverse_of == source else r for r in model.relation_types)
    nodes = tuple(
        replace(
            t,
            relation_restrictions=tuple(
                replace(r, relation=target) if r.relation == source else r for r in t.relation_restrictions
            ),
        )
        for t in model.node_types
    )
    individuals = tuple(
        replace(i, relations={target if name == source else name: ids for name, ids in i.relations.items()})
        if source in i.relations
        else i
        for i in model.individuals
    )
    return replace(model, node_types=nodes, relation_types=relations, individuals=individuals)


def _union(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    # An empty side means "any label", so a union with one stays unconstrained.
    return tuple(dict.fromkeys(a + b)) if a and b else ()


def _merge_relation_types(model: HygmModel, op: MergeRelationTypes) -> HygmModel:
    gone, survivor = _relation(model, op.label), _relation(model, op.into)
    if op.label == op.into:
        raise ModelError("invalid_operation", f"merging {op.label!r} into itself")
    merged = replace(
        survivor,
        start_labels=_union(survivor.start_labels, gone.start_labels),
        end_labels=_union(survivor.end_labels, gone.end_labels),
    )
    model = replace(model, relation_types=tuple(r for r in model.relation_types if r.label != op.label))
    return _relation_relabeled(_with(model, merged), op.label, op.into)


def _add_property(model: HygmModel, op: AddProperty) -> HygmModel:
    owner = _owner(model, op.kind, op.label)
    if any(p.name == op.property.name for p in owner.properties):
        raise ModelError("duplicate_property", f"{op.label!r} already declares property {op.property.name!r}")
    return _with(model, replace(owner, properties=(*owner.properties, op.property)))


def _remove_property(model: HygmModel, op: RemoveProperty) -> HygmModel:
    owner = _owner(model, op.kind, op.label)
    _declared(owner, op.name)
    return _with(model, replace(owner, properties=tuple(p for p in owner.properties if p.name != op.name)))


def _rename_property(model: HygmModel, op: RenameProperty) -> HygmModel:
    owner = _owner(model, op.kind, op.label)
    _declared(owner, op.name)
    if op.to == op.name:
        raise ModelError("invalid_operation", f"renaming property {op.name!r} to itself")
    if any(p.name == op.to for p in owner.properties):
        raise ModelError("duplicate_property", f"{op.label!r} already declares property {op.to!r}")
    if isinstance(owner, RelationType):
        return _with(model, _renamed_property(owner, op.name, op.to, declared=True))
    renamed_in = (op.label, *model.descendants(op.label))
    for label in renamed_in:
        node = _node(model, label)
        node = replace(node, key=tuple(op.to if name == op.name else name for name in node.key))
        model = _with(model, _renamed_property(node, op.name, op.to, declared=label == op.label))
    individuals = tuple(
        replace(i, properties={op.to if k == op.name else k: v for k, v in i.properties.items()})
        if i.type in renamed_in and op.name in i.properties
        else i
        for i in model.individuals
    )
    return replace(model, individuals=individuals)


def _renamed_property(owner: Owner, name: str, to: str, *, declared: bool) -> Owner:
    """`owner` with property `name` renamed `to`.

    The declaration gains `name` as an alias. A redeclaration (`declared`
    False) gains it only if it states aliases of its own; one that doesn't
    inherits the declaration's.
    """

    def renamed(prop: Property) -> Property:
        aliases = _with_alias(prop.aliases, name, to) if declared or prop.aliases else ()
        return replace(prop, name=to, aliases=aliases)

    return replace(owner, properties=tuple(renamed(p) if p.name == name else p for p in owner.properties))


def _set_property(model: HygmModel, op: SetProperty) -> HygmModel:
    owner = _owner(model, op.kind, op.label)
    _declared(owner, op.property.name)
    properties = tuple(op.property if p.name == op.property.name else p for p in owner.properties)
    return _with(model, replace(owner, properties=properties))


def _set_description(model: HygmModel, op: SetDescription) -> HygmModel:
    return _with(model, replace(_owner(model, op.kind, op.label), description=op.description))


def _set_iri(model: HygmModel, op: SetIri) -> HygmModel:
    return _with(model, replace(_owner(model, op.kind, op.label), iri=op.iri))


def _set_parents(model: HygmModel, op: SetParents) -> HygmModel:
    return _with(model, replace(_node(model, op.label), parents=op.parents))


def _set_key(model: HygmModel, op: SetKey) -> HygmModel:
    return _with(model, replace(_node(model, op.label), key=op.key))


def _set_endpoints(model: HygmModel, op: SetEndpoints) -> HygmModel:
    relation = _relation(model, op.label)
    return _with(model, replace(relation, start_labels=op.start_labels, end_labels=op.end_labels))


def _profiles_with(profiles: Mapping[str, Mapping[str, Any]], name: str, settings: Any) -> dict[str, Any]:
    updated = {key: dict(value) for key, value in profiles.items() if key != name}
    if settings is not None:
        updated[name] = dict(settings)
    return updated


def _set_profile(model: HygmModel, op: SetProfile) -> HygmModel:
    if op.kind == "model":
        return replace(model, profiles=_profiles_with(model.profiles, op.profile, op.settings))
    if op.label is None:  # unreachable: SetProfile refuses a type-level profile without a label
        raise ModelError("invalid_format", "set_profile needs a label")
    owner = _owner(model, op.kind, op.label)
    if op.property_name is not None:
        prop = _declared(owner, op.property_name)
        prop = replace(prop, profiles=_profiles_with(prop.profiles, op.profile, op.settings))
        return _with(
            model, replace(owner, properties=tuple(prop if p.name == prop.name else p for p in owner.properties))
        )
    return _with(model, replace(owner, profiles=_profiles_with(owner.profiles, op.profile, op.settings)))


def _set_ontology(model: HygmModel, op: SetOntology) -> HygmModel:
    return replace(model, ontology=op.ontology)


def _set_imports(model: HygmModel, op: SetImports) -> HygmModel:
    return replace(model, imports=op.imports)


def _set_abstract(model: HygmModel, op: SetAbstract) -> HygmModel:
    return _with(model, replace(_node(model, op.label), abstract=op.abstract))


def _set_disjoint_with(model: HygmModel, op: SetDisjointWith) -> HygmModel:
    return _with(model, replace(_node(model, op.label), disjoint_with=op.disjoint_with))


def _set_synonyms(model: HygmModel, op: SetSynonyms) -> HygmModel:
    return _with(model, replace(_owner(model, op.kind, op.label), synonyms=op.synonyms))


def _set_aliases(model: HygmModel, op: SetAliases) -> HygmModel:
    return _with(model, replace(_owner(model, op.kind, op.label), aliases=op.aliases))


def _set_provenance(model: HygmModel, op: SetProvenance) -> HygmModel:
    return _with(model, replace(_owner(model, op.kind, op.label), provenance=op.provenance))


def _set_names(model: HygmModel, op: SetNames) -> HygmModel:
    return _with(model, replace(_owner(model, op.kind, op.label), names=op.names))


def _set_relation_restrictions(model: HygmModel, op: SetRelationRestrictions) -> HygmModel:
    return _with(model, replace(_node(model, op.label), relation_restrictions=op.relation_restrictions))


def _set_relation_counts(model: HygmModel, op: SetRelationCounts) -> HygmModel:
    return _with(model, replace(_relation(model, op.label), min_count=op.min_count, max_count=op.max_count))


def _set_inverse(model: HygmModel, op: SetInverse) -> HygmModel:
    return _with(model, replace(_relation(model, op.label), inverse_of=op.inverse_of))


def _set_symmetric(model: HygmModel, op: SetSymmetric) -> HygmModel:
    return _with(model, replace(_relation(model, op.label), symmetric=op.symmetric))


def _individual(model: HygmModel, id: str) -> Individual:
    individual = model.individual(id)
    if individual is None:
        raise ModelError("unknown_individual", f"no individual {id!r}")
    return individual


def _add_individual(model: HygmModel, op: AddIndividual) -> HygmModel:
    if model.individual(op.individual.id) is not None:
        raise ModelError("duplicate_individual", f"individual {op.individual.id!r} already exists")
    return replace(model, individuals=(*model.individuals, op.individual))


def _remove_individual(model: HygmModel, op: RemoveIndividual) -> HygmModel:
    _individual(model, op.id)
    return replace(model, individuals=tuple(i for i in model.individuals if i.id != op.id))


def _set_individual(model: HygmModel, op: SetIndividual) -> HygmModel:
    _individual(model, op.individual.id)
    individuals = tuple(op.individual if i.id == op.individual.id else i for i in model.individuals)
    return replace(model, individuals=individuals)


def _ordered(current: tuple[str, ...], wanted: tuple[str, ...], what: str) -> None:
    if sorted(current) != sorted(wanted):
        raise ModelError("invalid_operation", f"{what} order must name each of {list(current)} once")


def _order_node_types(model: HygmModel, op: OrderNodeTypes) -> HygmModel:
    _ordered(model.node_labels(), op.labels, "node type")
    nodes = {t.label: t for t in model.node_types}
    return replace(model, node_types=tuple(nodes[label] for label in op.labels))


def _order_relation_types(model: HygmModel, op: OrderRelationTypes) -> HygmModel:
    _ordered(model.relation_labels(), op.labels, "relation type")
    relations = {r.label: r for r in model.relation_types}
    return replace(model, relation_types=tuple(relations[label] for label in op.labels))


def _order_properties(model: HygmModel, op: OrderProperties) -> HygmModel:
    owner = _owner(model, op.kind, op.label)
    _ordered(tuple(p.name for p in owner.properties), op.names, f"{op.label!r} property")
    properties = {p.name: p for p in owner.properties}
    return _with(model, replace(owner, properties=tuple(properties[name] for name in op.names)))


def _order_individuals(model: HygmModel, op: OrderIndividuals) -> HygmModel:
    _ordered(tuple(i.id for i in model.individuals), op.ids, "individual")
    individuals = {i.id: i for i in model.individuals}
    return replace(model, individuals=tuple(individuals[id] for id in op.ids))


_APPLY: dict[type, Callable[[HygmModel, Any], HygmModel]] = {
    AddNodeType: _add_node_type,
    RemoveNodeType: _remove_node_type,
    RenameNodeType: _rename_node_type,
    MergeNodeTypes: _merge_node_types,
    AddRelationType: _add_relation_type,
    RemoveRelationType: _remove_relation_type,
    RenameRelationType: _rename_relation_type,
    MergeRelationTypes: _merge_relation_types,
    AddProperty: _add_property,
    RemoveProperty: _remove_property,
    RenameProperty: _rename_property,
    SetProperty: _set_property,
    SetDescription: _set_description,
    SetIri: _set_iri,
    SetParents: _set_parents,
    SetKey: _set_key,
    SetEndpoints: _set_endpoints,
    SetProfile: _set_profile,
    OrderNodeTypes: _order_node_types,
    OrderRelationTypes: _order_relation_types,
    OrderProperties: _order_properties,
    SetOntology: _set_ontology,
    SetImports: _set_imports,
    SetAbstract: _set_abstract,
    SetDisjointWith: _set_disjoint_with,
    SetSynonyms: _set_synonyms,
    SetAliases: _set_aliases,
    SetProvenance: _set_provenance,
    SetNames: _set_names,
    SetRelationRestrictions: _set_relation_restrictions,
    SetRelationCounts: _set_relation_counts,
    SetInverse: _set_inverse,
    SetSymmetric: _set_symmetric,
    AddIndividual: _add_individual,
    RemoveIndividual: _remove_individual,
    SetIndividual: _set_individual,
    OrderIndividuals: _order_individuals,
}
