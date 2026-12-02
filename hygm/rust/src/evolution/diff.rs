//! The operations between two models (docs/contract.md, section 11). A port of hygm's `evolution/diff.py`.

use crate::evolution::operations::{Kind, Operation, ProfileKind};
use crate::types::{Model, NodeType, Profiles, Property, RelationType};

/// The operations that turn `a` into `b`: `apply(a, diff(a, b)) == b`.
///
/// A rename can't be told from a removal and an addition with the same
/// definition, so diff never emits one: a renamed type, property or
/// individual comes out as remove plus add.
///
/// The list is meant to be applied whole, validating only the result: it
/// removes what `b` lacks first, then adds and changes types and
/// individuals, then fixes the order, and a step in between may name
/// something a later step adds.
pub fn diff(a: &Model, b: &Model) -> Vec<Operation> {
    let mut ops = Vec::new();
    for t in a.node_types.iter().filter(|t| b.node_type(&t.label).is_none()) {
        ops.push(Operation::RemoveNodeType { label: t.label.clone() });
    }
    for r in a.relation_types.iter().filter(|r| b.relation_type(&r.label).is_none()) {
        ops.push(Operation::RemoveRelationType { label: r.label.clone() });
    }
    for i in a.individuals.iter().filter(|i| !b.individuals.iter().any(|j| j.id == i.id)) {
        ops.push(Operation::RemoveIndividual { id: i.id.clone() });
    }
    // A mapping by label keeps the last declaration of each; a valid model has one.
    let last_node = |m: &Model, label: &str| m.node_types.iter().rev().find(|t| t.label == label).cloned();
    let last_relation = |m: &Model, label: &str| m.relation_types.iter().rev().find(|r| r.label == label).cloned();
    for node in &b.node_types {
        match last_node(a, &node.label) {
            Some(before) => ops.extend(node_changes(&before, node)),
            None => ops.push(Operation::AddNodeType { node_type: node.clone() }),
        }
    }
    for relation in &b.relation_types {
        match last_relation(a, &relation.label) {
            Some(before) => ops.extend(relation_changes(&before, relation)),
            None => ops.push(Operation::AddRelationType { relation_type: relation.clone() }),
        }
    }
    ops.extend(profile_changes(&a.profiles, &b.profiles, ProfileKind::Model, None));
    if a.ontology != b.ontology {
        ops.push(Operation::SetOntology { ontology: b.ontology.clone() });
    }
    if a.imports != b.imports {
        ops.push(Operation::SetImports { imports: b.imports.clone() });
    }
    for individual in &b.individuals {
        match a.individuals.iter().rev().find(|i| i.id == individual.id) {
            None => ops.push(Operation::AddIndividual { individual: individual.clone() }),
            Some(before) if before != individual => {
                ops.push(Operation::SetIndividual { individual: individual.clone() })
            }
            Some(_) => {}
        }
    }
    let labels = |m: &Model| m.node_types.iter().map(|t| t.label.clone()).collect::<Vec<_>>();
    if kept_order(&labels(a), &labels(b)) != labels(b) {
        ops.push(Operation::OrderNodeTypes { labels: labels(b) });
    }
    let relation_labels = |m: &Model| m.relation_types.iter().map(|r| r.label.clone()).collect::<Vec<_>>();
    if kept_order(&relation_labels(a), &relation_labels(b)) != relation_labels(b) {
        ops.push(Operation::OrderRelationTypes { labels: relation_labels(b) });
    }
    let ids = |m: &Model| unique(m.individuals.iter().map(|i| i.id.clone()));
    if kept_order(&ids(a), &ids(b)) != ids(b) {
        ops.push(Operation::OrderIndividuals { ids: ids(b) });
    }
    ops
}

/// Each name once, where it first appears, as a mapping's keys keep them.
fn unique(names: impl Iterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in names {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// The order removals and appended additions leave, before any reordering.
fn kept_order(before: &[String], after: &[String]) -> Vec<String> {
    before.iter().filter(|l| after.contains(l)).chain(after.iter().filter(|l| !before.contains(l))).cloned().collect()
}

fn node_changes(a: &NodeType, b: &NodeType) -> Vec<Operation> {
    let label = || b.label.clone();
    let mut ops = Vec::new();
    if a.description != b.description {
        ops.push(Operation::SetDescription { kind: Kind::Node, label: label(), description: b.description.clone() });
    }
    if a.iri != b.iri {
        ops.push(Operation::SetIri { kind: Kind::Node, label: label(), iri: b.iri.clone() });
    }
    if a.parents != b.parents {
        ops.push(Operation::SetParents { label: label(), parents: b.parents.clone() });
    }
    if a.key != b.key {
        ops.push(Operation::SetKey { label: label(), key: b.key.clone() });
    }
    if a.r#abstract != b.r#abstract {
        ops.push(Operation::SetAbstract { label: label(), r#abstract: b.r#abstract });
    }
    if a.disjoint_with != b.disjoint_with {
        ops.push(Operation::SetDisjointWith { label: label(), disjoint_with: b.disjoint_with.clone() });
    }
    if a.relation_restrictions != b.relation_restrictions {
        ops.push(Operation::SetRelationRestrictions {
            label: label(),
            relation_restrictions: b.relation_restrictions.clone(),
        });
    }
    ops.extend(name_changes(Kind::Node, &b.label, (&a.synonyms, &a.names), (&b.synonyms, &b.names)));
    ops.extend(profile_changes(&a.profiles, &b.profiles, ProfileKind::Node, Some(&b.label)));
    ops.extend(property_changes(Kind::Node, &b.label, &a.properties, &b.properties));
    ops
}

fn relation_changes(a: &RelationType, b: &RelationType) -> Vec<Operation> {
    let label = || b.label.clone();
    let mut ops = Vec::new();
    if a.description != b.description {
        ops.push(Operation::SetDescription {
            kind: Kind::Relation,
            label: label(),
            description: b.description.clone(),
        });
    }
    if a.iri != b.iri {
        ops.push(Operation::SetIri { kind: Kind::Relation, label: label(), iri: b.iri.clone() });
    }
    if (&a.start_labels, &a.end_labels) != (&b.start_labels, &b.end_labels) {
        ops.push(Operation::SetEndpoints {
            label: label(),
            start_labels: b.start_labels.clone(),
            end_labels: b.end_labels.clone(),
        });
    }
    if (a.min_count, a.max_count) != (b.min_count, b.max_count) {
        ops.push(Operation::SetRelationCounts { label: label(), min_count: b.min_count, max_count: b.max_count });
    }
    if a.inverse_of != b.inverse_of {
        ops.push(Operation::SetInverse { label: label(), inverse_of: b.inverse_of.clone() });
    }
    if a.symmetric != b.symmetric {
        ops.push(Operation::SetSymmetric { label: label(), symmetric: b.symmetric });
    }
    ops.extend(name_changes(Kind::Relation, &b.label, (&a.synonyms, &a.names), (&b.synonyms, &b.names)));
    ops.extend(profile_changes(&a.profiles, &b.profiles, ProfileKind::Relation, Some(&b.label)));
    ops.extend(property_changes(Kind::Relation, &b.label, &a.properties, &b.properties));
    ops
}

type Named<'t> = (&'t Vec<String>, &'t crate::types::Names);

fn name_changes(kind: Kind, label: &str, a: Named<'_>, b: Named<'_>) -> Vec<Operation> {
    let mut ops = Vec::new();
    if a.0 != b.0 {
        ops.push(Operation::SetSynonyms { kind, label: label.to_string(), synonyms: b.0.clone() });
    }
    if a.1 != b.1 {
        ops.push(Operation::SetNames { kind, label: label.to_string(), names: b.1.clone() });
    }
    ops
}

/// A `set_profile` for each profile that differs, `a`'s names first; a property's profiles change with it.
fn profile_changes(a: &Profiles, b: &Profiles, kind: ProfileKind, label: Option<&str>) -> Vec<Operation> {
    a.keys()
        .chain(b.keys().filter(|name| !a.contains_key(*name)))
        .filter(|name| a.get(*name) != b.get(*name))
        .map(|name| Operation::SetProfile {
            profile: name.clone(),
            settings: b.get(name).cloned(),
            kind,
            label: label.map(str::to_string),
            property_name: None,
        })
        .collect()
}

fn property_changes(kind: Kind, label: &str, a: &[Property], b: &[Property]) -> Vec<Operation> {
    let before = |name: &str| a.iter().rev().find(|p| p.name == name);
    let mut ops: Vec<Operation> = a
        .iter()
        .filter(|p| !b.iter().any(|q| q.name == p.name))
        .map(|p| Operation::RemoveProperty { kind, label: label.to_string(), name: p.name.clone() })
        .collect();
    for prop in b {
        match before(&prop.name) {
            None => ops.push(Operation::AddProperty { kind, label: label.to_string(), property: prop.clone() }),
            Some(old) if old != prop => {
                ops.push(Operation::SetProperty { kind, label: label.to_string(), property: prop.clone() })
            }
            Some(_) => {}
        }
    }
    let names: Vec<String> = b.iter().map(|p| p.name.clone()).collect();
    let old: Vec<String> = a.iter().map(|p| p.name.clone()).collect();
    if kept_order(&old, &names) != names {
        ops.push(Operation::OrderProperties { kind, label: label.to_string(), names });
    }
    ops
}
