//! Applying operations: each a pure function from a model to a model (docs/contract.md, section 11).
//!
//! A port of hygm's `evolution/apply.py`; each operation checks what it
//! meets in the same order, so both report the same code.

use indexmap::IndexMap;

use crate::error::{ErrorCode, ModelError};
use crate::evolution::operations::{Kind, Operation, ProfileKind};
use crate::profiles::{label_settings, Level};
use crate::types::{Model, NodeType, Profiles, Property, RelationType, Settings};
use crate::validation::validate_model;
use crate::writer::{check_import_order, check_imports};

/// `model` with `operations` applied in order; `model` itself is never changed.
///
/// Only the result is validated, so a list may pass through invalid models
/// on the way: removing a type leaves what names it for a later operation
/// to change. Renames and merges carry through to everything naming what
/// they rename.
///
/// # Errors
/// `unknown_type`, `undeclared_property`, `duplicate_label`,
/// `duplicate_property`, `unknown_individual`, `duplicate_individual` or
/// `invalid_operation` when an operation doesn't apply to the model it
/// meets, naming which one; what [`Operation::check`] refuses; the codes of
/// [`validate_model`] when the result fails it; `duplicate_label` or
/// `duplicate_individual` when the result lacks or changes a type or
/// individual one of its imports declares, or two imports declare one
/// differently; or `invalid_operation` when the result puts an imported
/// declaration in an order a model file can't keep.
pub fn apply(model: &Model, operations: &[Operation]) -> Result<Model, ModelError> {
    let result = apply_unvalidated(model, operations)?;
    let issues = validate_model(&result);
    if !issues.is_empty() {
        let problems: Vec<&str> = issues.iter().map(|i| i.message.as_str()).collect();
        return Err(ModelError::with_codes(
            issues.iter().map(|i| i.code).collect(),
            format!("The operations leave an invalid model: {}", problems.join("; ")),
        ));
    }
    check_imports(&result)?;
    check_import_order(&result)?;
    Ok(result)
}

/// As [`apply`] without validating the result, for a caller that applies a list in parts.
///
/// # Errors
/// As [`apply`], apart from the result's own problems.
pub fn apply_unvalidated(model: &Model, operations: &[Operation]) -> Result<Model, ModelError> {
    let mut model = model.clone();
    for (index, operation) in operations.iter().enumerate() {
        operation
            .check()
            .and_then(|()| apply_one(&mut model, operation))
            .map_err(|e| e.prefixed(&format!("Operation {index} ({}):", operation.op())))?;
    }
    Ok(model)
}

fn apply_one(model: &mut Model, operation: &Operation) -> Result<(), ModelError> {
    match operation {
        Operation::AddNodeType { node_type } => {
            free(model, Kind::Node, &node_type.label)?;
            model.node_types.push(node_type.clone());
        }
        Operation::RemoveNodeType { label } => {
            node(model, label)?;
            model.node_types.retain(|t| t.label != *label);
        }
        Operation::RenameNodeType { label, to } => {
            node(model, label)?;
            if to == label {
                return Err(invalid(format!("renaming {label:?} to itself")));
            }
            free(model, Kind::Node, to)?;
            for t in model.node_types.iter_mut().filter(|t| t.label == *label) {
                t.label.clone_from(to);
                t.aliases = with_alias(&t.aliases, label, to);
            }
            relabel_everywhere(model, label, to);
        }
        Operation::MergeNodeTypes { label, into } => {
            node(model, label)?;
            node(model, into)?;
            if label == into {
                return Err(invalid(format!("merging {label:?} into itself")));
            }
            model.node_types.retain(|t| t.label != *label);
            relabel_everywhere(model, label, into);
        }
        Operation::AddRelationType { relation_type } => {
            free(model, Kind::Relation, &relation_type.label)?;
            model.relation_types.push(relation_type.clone());
        }
        Operation::RemoveRelationType { label } => {
            relation(model, label)?;
            model.relation_types.retain(|r| r.label != *label);
        }
        Operation::RenameRelationType { label, to } => {
            relation(model, label)?;
            if to == label {
                return Err(invalid(format!("renaming {label:?} to itself")));
            }
            free(model, Kind::Relation, to)?;
            for r in model.relation_types.iter_mut().filter(|r| r.label == *label) {
                r.label.clone_from(to);
                r.aliases = with_alias(&r.aliases, label, to);
            }
            relation_relabeled(model, label, to);
        }
        Operation::MergeRelationTypes { label, into } => {
            let gone = relation(model, label)?.clone();
            let survivor = relation(model, into)?;
            if label == into {
                return Err(invalid(format!("merging {label:?} into itself")));
            }
            let merged = RelationType {
                start_labels: union(&survivor.start_labels, &gone.start_labels),
                end_labels: union(&survivor.end_labels, &gone.end_labels),
                ..survivor.clone()
            };
            model.relation_types.retain(|r| r.label != *label);
            replace_relation(model, merged);
            relation_relabeled(model, label, into);
        }
        Operation::AddProperty { kind, label, property } => {
            let mut owner = owner(model, *kind, label)?;
            if owner.properties().iter().any(|p| p.name == property.name) {
                return Err(ModelError::new(
                    ErrorCode::DuplicateProperty,
                    format!("{label:?} already declares property {:?}", property.name),
                ));
            }
            owner.properties_mut().push(property.clone());
            owner.put(model);
        }
        Operation::RemoveProperty { kind, label, name } => {
            let mut owner = owner(model, *kind, label)?;
            declared(&owner, name)?;
            owner.properties_mut().retain(|p| p.name != *name);
            owner.put(model);
        }
        Operation::RenameProperty { kind, label, name, to } => rename_property(model, *kind, label, name, to)?,
        Operation::SetProperty { kind, label, property } => {
            let mut owner = owner(model, *kind, label)?;
            declared(&owner, &property.name)?;
            for p in owner.properties_mut().iter_mut().filter(|p| p.name == property.name) {
                p.clone_from(property);
            }
            owner.put(model);
        }
        Operation::SetDescription { kind, label, description } => {
            let mut owner = owner(model, *kind, label)?;
            match &mut owner {
                Owner::Node(t) => t.description.clone_from(description),
                Owner::Relation(r) => r.description.clone_from(description),
            }
            owner.put(model);
        }
        Operation::SetIri { kind, label, iri } => {
            let mut owner = owner(model, *kind, label)?;
            match &mut owner {
                Owner::Node(t) => t.iri.clone_from(iri),
                Owner::Relation(r) => r.iri.clone_from(iri),
            }
            owner.put(model);
        }
        Operation::SetParents { label, parents } => set_node(model, label, |t| t.parents.clone_from(parents))?,
        Operation::SetKey { label, key } => set_node(model, label, |t| t.key.clone_from(key))?,
        Operation::SetEndpoints { label, start_labels, end_labels } => set_relation(model, label, |r| {
            r.start_labels.clone_from(start_labels);
            r.end_labels.clone_from(end_labels);
        })?,
        Operation::SetProfile { profile, settings, kind, label, property_name } => {
            set_profile(model, profile, settings.as_ref(), *kind, label.as_deref(), property_name.as_deref())?
        }
        Operation::OrderNodeTypes { labels } => {
            let current: Vec<String> = model.node_types.iter().map(|t| t.label.clone()).collect();
            model.node_types = ordered(&model.node_types, &current, labels, "node type", |t| &t.label)?;
        }
        Operation::OrderRelationTypes { labels } => {
            let current: Vec<String> = model.relation_types.iter().map(|r| r.label.clone()).collect();
            model.relation_types = ordered(&model.relation_types, &current, labels, "relation type", |r| &r.label)?;
        }
        Operation::OrderProperties { kind, label, names } => {
            let mut owner = owner(model, *kind, label)?;
            let current: Vec<String> = owner.properties().iter().map(|p| p.name.clone()).collect();
            let what = format!("{label:?} property");
            *owner.properties_mut() = ordered(owner.properties(), &current, names, &what, |p| &p.name)?;
            owner.put(model);
        }
        Operation::SetOntology { ontology } => model.ontology.clone_from(ontology),
        Operation::SetImports { imports } => model.imports.clone_from(imports),
        Operation::SetAbstract { label, r#abstract } => set_node(model, label, |t| t.r#abstract = *r#abstract)?,
        Operation::SetDisjointWith { label, disjoint_with } => {
            set_node(model, label, |t| t.disjoint_with.clone_from(disjoint_with))?
        }
        Operation::SetSynonyms { kind, label, synonyms } => {
            let mut owner = owner(model, *kind, label)?;
            match &mut owner {
                Owner::Node(t) => t.synonyms.clone_from(synonyms),
                Owner::Relation(r) => r.synonyms.clone_from(synonyms),
            }
            owner.put(model);
        }
        Operation::SetAliases { kind, label, aliases } => {
            let mut owner = owner(model, *kind, label)?;
            match &mut owner {
                Owner::Node(t) => t.aliases.clone_from(aliases),
                Owner::Relation(r) => r.aliases.clone_from(aliases),
            }
            owner.put(model);
        }
        Operation::SetProvenance { kind, label, provenance } => {
            let mut owner = owner(model, *kind, label)?;
            match &mut owner {
                Owner::Node(t) => t.provenance.clone_from(provenance),
                Owner::Relation(r) => r.provenance.clone_from(provenance),
            }
            owner.put(model);
        }
        Operation::SetNames { kind, label, names } => {
            let mut owner = owner(model, *kind, label)?;
            match &mut owner {
                Owner::Node(t) => t.names.clone_from(names),
                Owner::Relation(r) => r.names.clone_from(names),
            }
            owner.put(model);
        }
        Operation::SetRelationRestrictions { label, relation_restrictions } => {
            set_node(model, label, |t| t.relation_restrictions.clone_from(relation_restrictions))?
        }
        Operation::SetRelationCounts { label, min_count, max_count } => set_relation(model, label, |r| {
            r.min_count = *min_count;
            r.max_count = *max_count;
        })?,
        Operation::SetInverse { label, inverse_of } => {
            set_relation(model, label, |r| r.inverse_of.clone_from(inverse_of))?
        }
        Operation::SetSymmetric { label, symmetric } => set_relation(model, label, |r| r.symmetric = *symmetric)?,
        Operation::AddIndividual { individual } => {
            if model.individuals.iter().any(|i| i.id == individual.id) {
                return Err(ModelError::new(
                    ErrorCode::DuplicateIndividual,
                    format!("individual {:?} already exists", individual.id),
                ));
            }
            model.individuals.push(individual.clone());
        }
        Operation::RemoveIndividual { id } => {
            known_individual(model, id)?;
            model.individuals.retain(|i| i.id != *id);
        }
        Operation::SetIndividual { individual } => {
            known_individual(model, &individual.id)?;
            for i in model.individuals.iter_mut().filter(|i| i.id == individual.id) {
                i.clone_from(individual);
            }
        }
        Operation::OrderIndividuals { ids } => {
            let current: Vec<String> = model.individuals.iter().map(|i| i.id.clone()).collect();
            model.individuals = ordered(&model.individuals, &current, ids, "individual", |i| &i.id)?;
        }
    }
    Ok(())
}

fn invalid(message: String) -> ModelError {
    ModelError::new(ErrorCode::InvalidOperation, message)
}

fn node<'m>(model: &'m Model, label: &str) -> Result<&'m NodeType, ModelError> {
    model.node_type(label).ok_or_else(|| ModelError::new(ErrorCode::UnknownType, format!("no node type {label:?}")))
}

fn relation<'m>(model: &'m Model, label: &str) -> Result<&'m RelationType, ModelError> {
    model
        .relation_type(label)
        .ok_or_else(|| ModelError::new(ErrorCode::UnknownType, format!("no relation type {label:?}")))
}

fn known_individual(model: &Model, id: &str) -> Result<(), ModelError> {
    if model.individuals.iter().any(|i| i.id == id) {
        return Ok(());
    }
    Err(ModelError::new(ErrorCode::UnknownIndividual, format!("no individual {id:?}")))
}

/// A copy of the type an operation changes, put back over every type of its kind and label.
enum Owner {
    Node(NodeType),
    Relation(RelationType),
}

impl Owner {
    fn label(&self) -> &str {
        match self {
            Owner::Node(t) => &t.label,
            Owner::Relation(r) => &r.label,
        }
    }

    fn properties(&self) -> &Vec<Property> {
        match self {
            Owner::Node(t) => &t.properties,
            Owner::Relation(r) => &r.properties,
        }
    }

    fn properties_mut(&mut self) -> &mut Vec<Property> {
        match self {
            Owner::Node(t) => &mut t.properties,
            Owner::Relation(r) => &mut r.properties,
        }
    }

    fn profiles_mut(&mut self) -> &mut Profiles {
        match self {
            Owner::Node(t) => &mut t.profiles,
            Owner::Relation(r) => &mut r.profiles,
        }
    }

    fn put(self, model: &mut Model) {
        match self {
            Owner::Node(t) => replace_node(model, t),
            Owner::Relation(r) => replace_relation(model, r),
        }
    }
}

fn owner(model: &Model, kind: Kind, label: &str) -> Result<Owner, ModelError> {
    Ok(match kind {
        Kind::Node => Owner::Node(node(model, label)?.clone()),
        Kind::Relation => Owner::Relation(relation(model, label)?.clone()),
    })
}

fn replace_node(model: &mut Model, changed: NodeType) {
    for t in model.node_types.iter_mut().filter(|t| t.label == changed.label) {
        t.clone_from(&changed);
    }
}

fn replace_relation(model: &mut Model, changed: RelationType) {
    for r in model.relation_types.iter_mut().filter(|r| r.label == changed.label) {
        r.clone_from(&changed);
    }
}

fn set_node(model: &mut Model, label: &str, change: impl FnOnce(&mut NodeType)) -> Result<(), ModelError> {
    let mut changed = node(model, label)?.clone();
    change(&mut changed);
    replace_node(model, changed);
    Ok(())
}

fn set_relation(model: &mut Model, label: &str, change: impl FnOnce(&mut RelationType)) -> Result<(), ModelError> {
    let mut changed = relation(model, label)?.clone();
    change(&mut changed);
    replace_relation(model, changed);
    Ok(())
}

fn declared<'o>(owner: &'o Owner, name: &str) -> Result<&'o Property, ModelError> {
    owner.properties().iter().find(|p| p.name == name).ok_or_else(|| {
        ModelError::new(ErrorCode::UndeclaredProperty, format!("{:?} declares no property {name:?}", owner.label()))
    })
}

fn free(model: &Model, kind: Kind, label: &str) -> Result<(), ModelError> {
    let taken = match kind {
        Kind::Node => model.node_type(label).is_some(),
        Kind::Relation => model.relation_type(label).is_some(),
    };
    if !taken {
        return Ok(());
    }
    Err(ModelError::new(ErrorCode::DuplicateLabel, format!("{} type {label:?} already exists", kind.as_str())))
}

/// `labels` with `source` renamed `target`, repeats and `drop` left out.
fn relabel(labels: &[String], source: &str, target: &str, drop: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for label in labels.iter().map(|l| if l == source { target } else { l.as_str() }) {
        if Some(label) != drop && !out.iter().any(|seen| seen == label) {
            out.push(label.to_string());
        }
    }
    out
}

/// Every parent, endpoint, disjoint type, label-valued profile setting and individual naming node type `source` names `target`.
fn relabel_everywhere(model: &mut Model, source: &str, target: &str) {
    for t in &mut model.node_types {
        t.parents = relabel(&t.parents, source, target, Some(&t.label));
        t.disjoint_with = relabel(&t.disjoint_with, source, target, Some(&t.label));
        for r in &mut t.relation_restrictions {
            if let Some(ends) = r.end_labels.as_mut().filter(|ends| !ends.is_empty()) {
                *ends = relabel(ends, source, target, None);
            }
        }
    }
    for r in &mut model.relation_types {
        r.start_labels = relabel(&r.start_labels, source, target, None);
        r.end_labels = relabel(&r.end_labels, source, target, None);
    }
    for (name, settings) in &mut model.profiles {
        for key in label_settings(name, Level::Model) {
            if let Some(value) = settings.get_mut(key).filter(|v| v.as_str() == Some(source)) {
                value.0 = target.into();
            }
        }
    }
    for i in model.individuals.iter_mut().filter(|i| i.r#type == source) {
        i.r#type = target.to_string();
    }
}

/// Every `inverse_of`, relation restriction and individual's relationship naming relation type `source` names `target`.
fn relation_relabeled(model: &mut Model, source: &str, target: &str) {
    for r in model.relation_types.iter_mut().filter(|r| r.inverse_of.as_deref() == Some(source)) {
        r.inverse_of = Some(target.to_string());
    }
    for t in &mut model.node_types {
        for r in t.relation_restrictions.iter_mut().filter(|r| r.relation == source) {
            r.relation = target.to_string();
        }
    }
    for i in model.individuals.iter_mut().filter(|i| i.relations.contains_key(source)) {
        i.relations = renamed_keys(&i.relations, source, target);
    }
}

/// `map` with key `source` renamed `target`, in place; a mapping built in order keeps the last value of a key.
fn renamed_keys<V: Clone>(map: &IndexMap<String, V>, source: &str, target: &str) -> IndexMap<String, V> {
    let mut out = IndexMap::new();
    for (key, value) in map {
        out.insert(if key == source { target.to_string() } else { key.clone() }, value.clone());
    }
    out
}

/// `aliases` after renaming `old` to `new`: `old` last, and `new`, a current name again, no longer one (4.19).
fn with_alias(aliases: &[String], old: &str, new: &str) -> Vec<String> {
    aliases.iter().filter(|a| *a != old && *a != new).cloned().chain(std::iter::once(old.to_string())).collect()
}

/// Both sides' labels without repeats; an empty side means "any label", so a union with one stays unconstrained.
fn union(a: &[String], b: &[String]) -> Vec<String> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    for label in a.iter().chain(b) {
        if !out.contains(label) {
            out.push(label.clone());
        }
    }
    out
}

fn rename_property(model: &mut Model, kind: Kind, label: &str, name: &str, to: &str) -> Result<(), ModelError> {
    let owner = owner(model, kind, label)?;
    declared(&owner, name)?;
    if to == name {
        return Err(invalid(format!("renaming property {name:?} to itself")));
    }
    if owner.properties().iter().any(|p| p.name == to) {
        return Err(ModelError::new(
            ErrorCode::DuplicateProperty,
            format!("{label:?} already declares property {to:?}"),
        ));
    }
    // The declaration gains `name` as an alias; a redeclaration only if it states aliases of its own,
    // since one that doesn't inherits the declaration's.
    let rename = |properties: &mut Vec<Property>, declaration: bool| {
        for p in properties.iter_mut().filter(|p| p.name == name) {
            p.name = to.to_string();
            if declaration || !p.aliases.is_empty() {
                p.aliases = with_alias(&p.aliases, name, to);
            }
        }
    };
    if let Owner::Relation(mut relation) = owner {
        rename(&mut relation.properties, true);
        replace_relation(model, relation);
        return Ok(());
    }
    let renamed_in: Vec<String> = std::iter::once(label.to_string()).chain(model.descendants(label)).collect();
    for each in &renamed_in {
        set_node(model, each, |t| {
            for key in t.key.iter_mut().filter(|k| *k == name) {
                *key = to.to_string();
            }
            rename(&mut t.properties, each == label);
        })?;
    }
    for i in model.individuals.iter_mut().filter(|i| renamed_in.contains(&i.r#type) && i.properties.contains_key(name))
    {
        i.properties = renamed_keys(&i.properties, name, to);
    }
    Ok(())
}

/// `profiles` with `name` removed, then, unless `settings` is None, added back last.
fn profiles_with(profiles: &Profiles, name: &str, settings: Option<&Settings>) -> Profiles {
    let mut updated: Profiles =
        profiles.iter().filter(|(key, _)| *key != name).map(|(k, v)| (k.clone(), v.clone())).collect();
    if let Some(settings) = settings {
        updated.insert(name.to_string(), settings.clone());
    }
    updated
}

fn set_profile(
    model: &mut Model,
    profile: &str,
    settings: Option<&Settings>,
    kind: ProfileKind,
    label: Option<&str>,
    property_name: Option<&str>,
) -> Result<(), ModelError> {
    let (kind, label) = match (kind, label) {
        (ProfileKind::Model, _) => {
            model.profiles = profiles_with(&model.profiles, profile, settings);
            return Ok(());
        }
        (_, None) => return Err(ModelError::new(ErrorCode::InvalidFormat, "set_profile needs a label")),
        (ProfileKind::Node, Some(label)) => (Kind::Node, label),
        (ProfileKind::Relation, Some(label)) => (Kind::Relation, label),
    };
    let mut owner = owner(model, kind, label)?;
    match property_name {
        Some(name) => {
            let mut prop = declared(&owner, name)?.clone();
            prop.profiles = profiles_with(&prop.profiles, profile, settings);
            for p in owner.properties_mut().iter_mut().filter(|p| p.name == prop.name) {
                p.clone_from(&prop);
            }
        }
        None => {
            let profiles = owner.profiles_mut();
            *profiles = profiles_with(profiles, profile, settings);
        }
    }
    owner.put(model);
    Ok(())
}

/// `items` in `wanted` order, refused unless `wanted` names each of `current` once.
fn ordered<T: Clone>(
    items: &[T],
    current: &[String],
    wanted: &[String],
    what: &str,
    name: impl Fn(&T) -> &String,
) -> Result<Vec<T>, ModelError> {
    let (mut have, mut want) = (current.to_vec(), wanted.to_vec());
    have.sort();
    want.sort();
    if have != want {
        return Err(invalid(format!("{what} order must name each of {current:?} once")));
    }
    // As a mapping built from the list, the last item of a name stands for it.
    let by_name: IndexMap<&String, &T> = items.iter().map(|item| (name(item), item)).collect();
    Ok(wanted.iter().map(|n| by_name[n].clone()).collect())
}
