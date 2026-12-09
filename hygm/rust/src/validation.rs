//! The model's hard gate (docs/contract.md, section 9): every problem it finds, each with its code.
//!
//! A port of hygm's `validate_model`. Identifier syntax, `values` and one
//! property's own facets are checked when the model is read, and again here
//! for a model edited since; profile rules are their owners' to check (5.6).

use std::collections::{HashMap, HashSet};

use indexmap::{IndexMap, IndexSet};

use crate::error::{ErrorCode, ModelError};
use crate::facets::{merge, narrowing_problem, value_problem};
use crate::json::py_eq;
use crate::types::{Individual, Model, NodeType, Property, RelationRestriction, RelationType};

/// One problem a model has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    /// The contract's code for it.
    pub code: ErrorCode,
    /// A message for people.
    pub message: String,
}

/// Every problem `model` has; empty when it passes the gate.
pub fn validate_model(model: &Model) -> Vec<Issue> {
    let mut issues = Issues::default();
    check_construction(model, &mut issues);
    let declared: Vec<&str> = model.node_labels();
    let relation_labels: Vec<&str> = model.relation_types.iter().map(|r| r.label.as_str()).collect();
    for (kind, labels) in [("node label", &declared), ("relation type", &relation_labels)] {
        for label in repeated(labels.iter().copied()) {
            issues.add(ErrorCode::DuplicateLabel, format!("Duplicate {kind} {label:?}"));
        }
    }
    let owners = model
        .node_types
        .iter()
        .map(|n| (&n.label, &n.properties))
        .chain(model.relation_types.iter().map(|r| (&r.label, &r.properties)));
    for (label, properties) in owners {
        for name in repeated(properties.iter().map(|p| p.name.as_str())) {
            issues.add(ErrorCode::DuplicateProperty, format!("Type {label:?} declares property {name:?} twice"));
        }
    }

    check_parents(model, &mut issues);
    check_disjoint_declared(model, &mut issues);
    check_inverses(model, &mut issues);
    let structural = [ErrorCode::UnknownParent, ErrorCode::ParentCycle, ErrorCode::UnknownType];
    if !issues.0.iter().any(|i| structural.contains(&i.code)) {
        check_inheritance(model, &mut issues);
        check_disjointness(model, &mut issues);
        check_restrictions(model, &mut issues);
        check_individuals(model, &mut issues);
    }
    check_synonyms(model, &mut issues);

    for relation in &model.relation_types {
        for (side, labels) in [("start_labels", &relation.start_labels), ("end_labels", &relation.end_labels)] {
            for label in labels.iter().filter(|l| !declared.contains(&l.as_str())) {
                issues.add(
                    ErrorCode::UndeclaredEndpoint,
                    format!("Relation type {:?}: {side} names undeclared node type {label:?}", relation.label),
                );
            }
        }
    }
    issues.0
}

#[derive(Default)]
struct Issues(Vec<Issue>);

/// What reading a model refuses, checked again: a model's fields are public, so an edit can break them.
fn check_construction(model: &Model, issues: &mut Issues) {
    let mut checks: Vec<Result<(), ModelError>> = Vec::new();
    for node in &model.node_types {
        checks.push(node.clone().checked().map(drop));
        checks.extend(node.properties.iter().map(|p| p.clone().checked().map(drop)));
        checks.extend(node.relation_restrictions.iter().map(|r| r.clone().checked().map(drop)));
    }
    for relation in &model.relation_types {
        checks.push(relation.clone().checked().map(drop));
        checks.extend(relation.properties.iter().map(|p| p.clone().checked().map(drop)));
    }
    checks.extend(model.individuals.iter().map(|i| i.clone().checked().map(drop)));
    if let Some(conventions) = model.ontology.as_ref().and_then(|o| o.conventions.clone()) {
        checks.push(conventions.checked().map(drop));
    }
    for error in checks.into_iter().filter_map(Result::err) {
        for code in error.codes() {
            issues.add(*code, error.message().to_string());
        }
    }
}

impl Issues {
    fn add(&mut self, code: ErrorCode, message: String) {
        self.0.push(Issue { code, message });
    }
}

/// The names that occur more than once, sorted.
fn repeated<'a>(names: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    let mut twice: Vec<&str> = names.filter(|n| !seen.insert(*n)).collect();
    twice.sort_unstable();
    twice.dedup();
    twice
}

fn check_parents(model: &Model, issues: &mut Issues) {
    let declared: HashSet<&str> = model.node_labels().into_iter().collect();
    for node in &model.node_types {
        for parent in node.parents.iter().filter(|p| !declared.contains(p.as_str())) {
            issues.add(
                ErrorCode::UnknownParent,
                format!("Node type {:?}: parents names undeclared node type {parent:?}", node.label),
            );
        }
    }
    let mut in_cycle: Vec<&str> =
        model.node_types.iter().filter(|n| reaches(model, &n.label, &n.label)).map(|n| n.label.as_str()).collect();
    in_cycle.sort_unstable();
    if !in_cycle.is_empty() {
        issues.add(
            ErrorCode::ParentCycle,
            format!("Node types {in_cycle:?} are their own ancestors: parents must not form a cycle"),
        );
    }
}

fn reaches(model: &Model, start: &str, target: &str) -> bool {
    let parents = |label: &str| model.node_type(label).map(|n| n.parents.clone()).unwrap_or_default();
    let mut seen = HashSet::new();
    let mut frontier = parents(start);
    while let Some(label) = frontier.pop() {
        if label == target {
            return true;
        }
        if seen.insert(label.clone()) {
            frontier.extend(parents(&label));
        }
    }
    false
}

fn check_disjoint_declared(model: &Model, issues: &mut Issues) {
    let declared: HashSet<&str> = model.node_labels().into_iter().collect();
    for node in &model.node_types {
        for other in node.disjoint_with.iter().filter(|o| !declared.contains(o.as_str())) {
            issues.add(
                ErrorCode::UnknownType,
                format!("Node type {:?}: disjoint_with names undeclared node type {other:?}", node.label),
            );
        }
    }
}

fn same_set(a: &[String], b: &[String]) -> bool {
    a.iter().collect::<HashSet<_>>() == b.iter().collect::<HashSet<_>>()
}

/// Inverse relations swap their endpoints and pair up one to one; a symmetric relation's are equal (4.16).
fn check_inverses(model: &Model, issues: &mut Issues) {
    let mut claimed: IndexMap<&str, Vec<&str>> = IndexMap::new();
    for relation in &model.relation_types {
        if relation.symmetric && !same_set(&relation.start_labels, &relation.end_labels) {
            issues.add(
                ErrorCode::InverseConflict,
                format!("Relation type {:?} is symmetric, so its start and end labels must be equal", relation.label),
            );
        }
        let Some(inverse) = &relation.inverse_of else { continue };
        let Some(other) = model.relation_type(inverse) else {
            issues.add(
                ErrorCode::UnknownType,
                format!("Relation type {:?}: inverse_of names undeclared relation type {inverse:?}", relation.label),
            );
            continue;
        };
        claimed.entry(&other.label).or_default().push(&relation.label);
        if !same_set(&relation.start_labels, &other.end_labels) || !same_set(&relation.end_labels, &other.start_labels)
        {
            issues.add(
                ErrorCode::InverseConflict,
                format!(
                    "Relation types {:?} and {:?} are inverses, so one's start labels must be the other's end labels",
                    relation.label, other.label
                ),
            );
        }
        if other.inverse_of.as_ref().is_some_and(|i| *i != relation.label) {
            issues.add(
                ErrorCode::InverseConflict,
                format!(
                    "Relation type {:?} is {:?}'s inverse, which names another inverse",
                    relation.label, other.label
                ),
            );
        }
    }
    for (label, claims) in claimed {
        if claims.len() > 1 {
            let mut claims: Vec<&str> = claims.into_iter().collect::<IndexSet<_>>().into_iter().collect();
            claims.sort_unstable();
            issues.add(
                ErrorCode::InverseConflict,
                format!("Relation type {label:?} has more than one inverse: {claims:?}"),
            );
        }
    }
}

/// A type's relation restrictions only narrow what its instances inherit (4.16).
fn check_restrictions(model: &Model, issues: &mut Issues) {
    let declared: HashSet<&str> = model.node_labels().into_iter().collect();
    for node in &model.node_types {
        for name in repeated(node.relation_restrictions.iter().map(|r| r.relation.as_str())) {
            issues.add(
                ErrorCode::RelationConflict,
                format!("Node type {:?} restricts relation type {name:?} more than once", node.label),
            );
        }
        for restriction in &node.relation_restrictions {
            let at = format!("Node type {:?}: the restriction of {:?}", node.label, restriction.relation);
            let Some(relation) = model.relation_type(&restriction.relation) else {
                issues.add(ErrorCode::UnknownType, format!("{at} names an undeclared relation type"));
                continue;
            };
            if !model.may_start(&node.label, relation) {
                issues.add(ErrorCode::RelationConflict, format!("{at} narrows a relation its instances can't start"));
                continue;
            }
            let undeclared: Vec<&String> =
                restriction.end_labels.iter().flatten().filter(|l| !declared.contains(l.as_str())).collect();
            for label in &undeclared {
                issues.add(ErrorCode::UndeclaredEndpoint, format!("{at} names undeclared node type {label:?}"));
            }
            if !undeclared.is_empty() {
                continue;
            }
            if let Some(problem) = restriction_problem(model, node, relation, restriction) {
                issues.add(ErrorCode::RelationConflict, format!("{at} {problem}: a restriction may only narrow"));
            }
        }
    }
    for node in &model.node_types {
        for relation in &model.relation_types {
            if let Some(problem) = parents_disagree(model, node, relation) {
                issues.add(
                    ErrorCode::RelationConflict,
                    format!("Node type {:?} inherits restrictions of {:?} {problem}", node.label, relation.label),
                );
            }
        }
    }
}

fn inherited_relation(model: &Model, node: &NodeType, relation: &RelationType) -> RelationType {
    let mut inherited = relation.clone();
    for parent in &node.parents {
        if let Some(from_parent) = model.relation_for(parent, &relation.label) {
            inherited = model.narrowed(
                &inherited,
                Some(&from_parent.end_labels),
                Some(from_parent.min_count),
                from_parent.max_count,
            );
        }
    }
    inherited
}

fn lowest(limits: impl Iterator<Item = Option<u64>>) -> Option<u64> {
    limits.flatten().min()
}

fn restriction_problem(
    model: &Model,
    node: &NodeType,
    relation: &RelationType,
    restriction: &RelationRestriction,
) -> Option<String> {
    let inherited = inherited_relation(model, node, relation);
    if let Some(ends) = &restriction.end_labels {
        if !inherited.end_labels.is_empty() {
            let wider: Vec<&String> =
                ends.iter().filter(|e| !inherited.end_labels.iter().any(|x| model.is_a(e, x))).collect();
            if !wider.is_empty() {
                return Some(format!("ends at {wider:?}, beyond the inherited {:?}", inherited.end_labels));
            }
        }
        if ends.is_empty() {
            return Some("has an empty end_labels, which reads as any label".to_string());
        }
    }
    if restriction.min_count.is_some_and(|least| least < inherited.min_count) {
        return Some(format!("lowers min_count below {}", inherited.min_count));
    }
    if let (Some(most), Some(inherited_most)) = (restriction.max_count, inherited.max_count) {
        if most > inherited_most {
            return Some(format!("raises max_count above {inherited_most}"));
        }
    }
    let least = inherited.min_count.max(restriction.min_count.unwrap_or(0));
    match lowest([inherited.max_count, restriction.max_count].into_iter()) {
        Some(most) if least > most => Some(format!("leaves no count: at least {least} and at most {most}")),
        _ => None,
    }
}

/// Why the restrictions `node` inherits from its parents leave no end label or count, or None.
fn parents_disagree(model: &Model, node: &NodeType, relation: &RelationType) -> Option<String> {
    let narrowed: Vec<RelationType> = node
        .parents
        .iter()
        .filter_map(|parent| model.relation_for(parent, &relation.label))
        .filter(|r| r != relation)
        .collect();
    if narrowed.len() < 2 {
        return None;
    }
    for (i, a) in narrowed.iter().enumerate() {
        for b in &narrowed[i + 1..] {
            let overlap =
                a.end_labels.iter().any(|x| b.end_labels.iter().any(|y| model.is_a(x, y) || model.is_a(y, x)));
            if !a.end_labels.is_empty() && !b.end_labels.is_empty() && !overlap {
                return Some(format!(
                    "from several parents with no end label in common ({:?}, {:?})",
                    a.end_labels, b.end_labels
                ));
            }
        }
    }
    let least = narrowed.iter().map(|r| r.min_count).max().unwrap_or(0);
    match lowest(narrowed.iter().map(|r| r.max_count)) {
        Some(most) if least > most => {
            Some(format!("from several parents with no count in common: at least {least} and at most {most}"))
        }
        _ => None,
    }
}

/// Disjoint types share no instance, so neither may be the other's ancestor nor share a descendant.
fn check_disjointness(model: &Model, issues: &mut Issues) {
    for node in &model.node_types {
        for other in &node.disjoint_with {
            if model.is_a(&node.label, other) || model.is_a(other, &node.label) {
                issues.add(
                    ErrorCode::DisjointConflict,
                    format!(
                        "Node type {:?} is disjoint with {other:?}, its own ancestor, descendant or self",
                        node.label
                    ),
                );
                continue;
            }
            if let Some(shared) =
                model.node_types.iter().find(|t| model.is_a(&t.label, &node.label) && model.is_a(&t.label, other))
            {
                issues.add(
                    ErrorCode::DisjointConflict,
                    format!(
                        "Node types {:?} and {other:?} are disjoint but share the descendant {:?}",
                        node.label, shared.label
                    ),
                );
            }
        }
    }
}

/// One concept, one name: a synonym or alias can't name another type, or another property of the same type.
fn check_synonyms(model: &Model, issues: &mut Issues) {
    let names = |label: &String, synonyms: &Vec<String>, aliases: &Vec<String>| {
        (label.clone(), synonyms.iter().chain(aliases).cloned().collect::<Vec<_>>())
    };
    check_names_among("node type", model.node_types.iter().map(|n| names(&n.label, &n.synonyms, &n.aliases)), issues);
    check_names_among(
        "relation type",
        model.relation_types.iter().map(|r| names(&r.label, &r.synonyms, &r.aliases)),
        issues,
    );
    for owner in &model.node_types {
        let properties = distinct(model.properties_of(&owner.label));
        check_names_among(
            &format!("property of {:?}", owner.label),
            properties.iter().map(|p| names(&p.name, &p.synonyms, &p.aliases)),
            issues,
        );
    }
    for relation in &model.relation_types {
        let properties = distinct(relation.properties.clone());
        check_names_among(
            &format!("property of {:?}", relation.label),
            properties.iter().map(|p| names(&p.name, &p.synonyms, &p.aliases)),
            issues,
        );
    }
}

fn distinct(properties: Vec<Property>) -> Vec<Property> {
    let mut by_name: IndexMap<String, Property> = IndexMap::new();
    for prop in properties {
        by_name.insert(prop.name.clone(), prop);
    }
    by_name.into_values().collect()
}

/// Python's `str.casefold`: Unicode full case folding, so `ſ` matches `s` and `ß` matches `ss`.
fn casefold(name: &str) -> String {
    caseless::default_case_fold_str(name)
}

fn check_names_among(kind: &str, named: impl Iterator<Item = (String, Vec<String>)>, issues: &mut Issues) {
    // Two labels differing only in case are not this rule's: it is about synonyms, and older models may have them.
    let mut owners: IndexMap<String, IndexMap<String, bool>> = IndexMap::new();
    for (identifier, synonyms) in named {
        owners.entry(casefold(&identifier)).or_default().entry(identifier.clone()).or_insert(false);
        for synonym in synonyms {
            owners.entry(casefold(&synonym)).or_default().insert(identifier.clone(), true);
        }
    }
    for (name, holders) in owners {
        if holders.len() > 1 && holders.values().any(|by_synonym| *by_synonym) {
            let mut holders: Vec<&String> = holders.keys().collect();
            holders.sort_unstable();
            issues.add(
                ErrorCode::DuplicateName,
                format!("The name {name:?} is the label, a synonym or an alias of more than one {kind}: {holders:?}"),
            );
        }
    }
}

/// Property agreement and keys; only meaningful once the parent graph is a DAG of declared types.
fn check_inheritance(model: &Model, issues: &mut Issues) {
    for node in &model.node_types {
        check_property_agreement(model, node, issues);
        let effective: HashMap<String, Property> =
            model.properties_of(&node.label).into_iter().map(|p| (p.name.clone(), p)).collect();
        for name in &node.key {
            match effective.get(name) {
                None => issues.add(
                    ErrorCode::UnknownKeyProperty,
                    format!("Node type {:?}: key names {name:?}, which it neither declares nor inherits", node.label),
                ),
                Some(prop) if !prop.required => issues.add(
                    ErrorCode::KeyNotRequired,
                    format!("Node type {:?}: key property {name:?} must be required", node.label),
                ),
                Some(prop) if prop.max_count != Some(1) => issues.add(
                    ErrorCode::CountConflict,
                    format!("Node type {:?}: key property {name:?} must be single-valued (max_count 1)", node.label),
                ),
                Some(_) => {}
            }
        }
        if key_holders(model, &node.label) > 1 && node.parents.iter().all(|p| key_holders(model, p) <= 1) {
            issues.add(
                ErrorCode::TwoKeys,
                format!("Node type {:?} has more than one key, counting its own and its ancestors'", node.label),
            );
        }
    }
}

fn key_holders(model: &Model, label: &str) -> usize {
    std::iter::once(label.to_string())
        .chain(model.ancestors(label))
        .filter(|owner| model.node_type(owner).is_some_and(|n| !n.key.is_empty()))
        .count()
}

/// Facets inherited from several parents must leave some value, and a redeclaration only narrows (4.15).
fn check_property_agreement(model: &Model, node: &NodeType, issues: &mut Issues) {
    let mut inherited: IndexMap<String, (String, Property)> = IndexMap::new();
    for parent in &node.parents {
        for prop in model.properties_of(parent) {
            let Some((from, seen)) = inherited.get(&prop.name) else {
                inherited.insert(prop.name.clone(), (parent.clone(), prop));
                continue;
            };
            if *seen == prop {
                continue;
            }
            match merge(seen, &prop) {
                Ok(both) => {
                    let from = from.clone();
                    inherited.insert(prop.name.clone(), (from, both));
                }
                Err(problem) => issues.add(
                    ErrorCode::PropertyConflict,
                    format!(
                        "Node type {:?} inherits property {:?} from {from:?} and {parent:?}, and no value satisfies \
                         both: {problem}",
                        node.label, prop.name
                    ),
                ),
            }
        }
    }
    for prop in &node.properties {
        let Some((from, seen)) = inherited.get(&prop.name) else { continue };
        if let Some(problem) = narrowing_problem(seen, prop) {
            issues.add(
                ErrorCode::PropertyConflict,
                format!(
                    "Node type {:?} redeclares property {:?}, inherited from {from:?}, and {problem}: a \
                     redeclaration may only narrow it",
                    node.label, prop.name
                ),
            );
        }
    }
}

/// Individuals are instances of their types: their values and relationships obey the model (4.17).
fn check_individuals(model: &Model, issues: &mut Issues) {
    for duplicate in repeated(model.individuals.iter().map(|i| i.id.as_str())) {
        issues.add(ErrorCode::DuplicateIndividual, format!("Two individuals have the id {duplicate:?}"));
    }
    let mut typed: HashMap<&str, &str> = HashMap::new();
    for individual in &model.individuals {
        let Some(node) = model.node_type(&individual.r#type) else {
            issues.add(
                ErrorCode::UnknownType,
                format!("Individual {:?} is of undeclared node type {:?}", individual.id, individual.r#type),
            );
            continue;
        };
        if node.r#abstract {
            issues.add(
                ErrorCode::AbstractInstance,
                format!(
                    "Individual {:?} is of abstract type {:?}, which has no direct instances",
                    individual.id, individual.r#type
                ),
            );
        }
        typed.entry(&individual.id).or_insert(&individual.r#type);
        check_values(model, individual, issues);
    }
    let edges = edges(model, &typed, issues);
    for individual in model.individuals.iter().filter(|i| typed.contains_key(i.id.as_str())) {
        check_counts(model, individual, &edges, issues);
    }
}

fn check_values(model: &Model, individual: &Individual, issues: &mut Issues) {
    let at = format!("Individual {:?}", individual.id);
    let declared: IndexMap<String, Property> =
        model.properties_of(&individual.r#type).into_iter().map(|p| (p.name.clone(), p)).collect();
    for (name, value) in &individual.properties {
        let Some(prop) = declared.get(name) else {
            issues.add(
                ErrorCode::UndeclaredProperty,
                format!("{at} sets {name:?}, which {:?} neither declares nor inherits", individual.r#type),
            );
            continue;
        };
        if prop.max_count == Some(0) {
            issues.add(
                ErrorCode::CountConflict,
                format!("{at} sets {name:?}, which {:?} forbids (max_count 0)", individual.r#type),
            );
        } else if value.is_null() {
            issues.add(
                ErrorCode::InvalidValue,
                format!("{at}: {name} is null; leave a property out rather than set it to null"),
            );
        } else if let Some((code, problem)) = value_problem(prop, value) {
            issues.add(code, format!("{at}: {name} {problem}"));
        } else if prop.value.as_ref().is_some_and(|fixed| !py_eq(value, fixed)) {
            issues.add(
                ErrorCode::InvalidValue,
                format!("{at}: {name} must be the value every {} has", individual.r#type),
            );
        }
    }
    for prop in declared.values() {
        let filled = prop.value.is_some() || prop.default.is_some();
        if prop.least_count() >= 1 && !individual.properties.contains_key(&prop.name) && !filled {
            issues.add(
                ErrorCode::MissingValue,
                format!("{at} lacks {:?}, which {:?} requires", prop.name, individual.r#type),
            );
        }
    }
}

type Edges = HashMap<(String, String), HashSet<String>>;

/// Each (individual, relation)'s targets, stated or implied by an inverse or a symmetric relation.
fn edges(model: &Model, typed: &HashMap<&str, &str>, issues: &mut Issues) -> Edges {
    let mut edges = Edges::new();
    for individual in model.individuals.iter().filter(|i| typed.contains_key(i.id.as_str())) {
        for (name, targets) in &individual.relations {
            let at = format!("Individual {:?}: {name}", individual.id);
            if model.relation_type(name).is_none() {
                issues.add(ErrorCode::UnknownType, format!("{at} names an undeclared relation type"));
                continue;
            }
            let Some(effective) = model.relation_for(&individual.r#type, name) else {
                issues.add(
                    ErrorCode::EndpointNotAdmitted,
                    format!("{at} starts at a {}, which {name:?} doesn't admit", individual.r#type),
                );
                continue;
            };
            for target in targets {
                let Some(target_type) = typed.get(target.as_str()) else {
                    issues.add(
                        ErrorCode::UnknownIndividual,
                        format!("{at} names {target:?}, which isn't a declared individual"),
                    );
                    continue;
                };
                if !effective.end_labels.is_empty() && !effective.end_labels.iter().any(|e| model.is_a(target_type, e))
                {
                    issues.add(
                        ErrorCode::EndpointNotAdmitted,
                        format!(
                            "{at} ends at {target:?}, a {target_type}, where a {}'s {name:?} may only end at {:?}",
                            individual.r#type, effective.end_labels
                        ),
                    );
                }
                edges.entry((individual.id.clone(), name.clone())).or_default().insert(target.clone());
                if let Some(inverse) = model.inverse(name) {
                    edges.entry((target.clone(), inverse)).or_default().insert(individual.id.clone());
                }
            }
        }
    }
    edges
}

fn check_counts(model: &Model, individual: &Individual, edges: &Edges, issues: &mut Issues) {
    for relation in &model.relation_types {
        let Some(effective) = model.relation_for(&individual.r#type, &relation.label) else { continue };
        let count = edges.get(&(individual.id.clone(), relation.label.clone())).map_or(0, HashSet::len) as u64;
        if count < effective.min_count || effective.max_count.is_some_and(|most| count > most) {
            let most = effective.max_count.map_or_else(|| "any number".to_string(), |m| m.to_string());
            issues.add(
                ErrorCode::CountConflict,
                format!(
                    "Individual {:?} has {count} {:?} relationship(s), stated or implied, where a {} has {} to {most}",
                    individual.id, relation.label, individual.r#type, effective.min_count
                ),
            );
        }
    }
}
