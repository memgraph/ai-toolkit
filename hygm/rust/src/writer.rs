//! Writing a model back: the mapping hygm's `model_to_mapping` writes (docs/contract.md, section 4).
//!
//! Version 1, exactly as before the contract, whenever the model uses nothing
//! version 1 lacks and its profiles are what a version-1 file implies;
//! otherwise version 2 with every default left out. Key order is fixed, so
//! [`model_to_json`] writes the same bytes as `hygm convert <model> <out>.json`.

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::error::{ErrorCode, ModelError};
use crate::json::{to_python_json, Json};
use crate::resolve::{individual, names, naming, ontology_value, profiles, provenance_value, strings, Naming};
use crate::types::{
    Import, Individual, Model, NodeType, Ontology, Profiles, Property, PropertyType, Provenance, RelationRestriction,
    RelationType,
};

/// `model` as the value [`crate::model_from_value`] reads back into the same model.
///
/// A model with imports is written as the importing file: its `imports`
/// paths and its own types, never the imported ones inline. A version-1
/// model implies no profiles beyond its node-level `identity`, as the reader
/// assumes.
///
/// # Errors
/// `duplicate_label` or `duplicate_individual` when the model changes or
/// drops a type or individual one of its imports declares, which the
/// importing file can't express, or two imports declare one differently (4.12).
pub fn model_to_value(model: &Model) -> Result<Value, ModelError> {
    if needs_version_2(model) {
        v2(model)
    } else {
        Ok(v1(model))
    }
}

/// `model` as the text `hygm convert <model> <out>.json` writes: two-space indented JSON with a final newline.
///
/// # Errors
/// As [`model_to_value`].
pub fn model_to_json(model: &Model) -> Result<String, ModelError> {
    Ok(to_python_json(&model_to_value(model)?) + "\n")
}

/// Refuse `model` unless every type and individual its imports declare is in it, unchanged (4.12).
///
/// # Errors
/// `duplicate_label` or `duplicate_individual`, naming what changed or is
/// missing, or what two imports declare differently.
pub fn check_imports(model: &Model) -> Result<(), ModelError> {
    own_declarations(model).map(|_| ())
}

/// Whether `model` uses anything format version 1 can't express.
fn needs_version_2(model: &Model) -> bool {
    uses_version_2_keys(model)
        || !has_version_1_profiles(model)
        || model.node_types.iter().any(|t| !t.parents.is_empty() || !t.properties.is_empty() || !t.key.is_empty())
        || model.node_types.iter().any(|t| t.iri.as_deref().is_some_and(|i| !i.is_empty()))
        || model.relation_types.iter().any(|r| {
            !r.properties.is_empty() || r.iri.as_deref().is_some_and(|i| !i.is_empty()) || !r.profiles.is_empty()
        })
}

/// Whether `model` uses a key beyond labels, descriptions, endpoints and profiles.
fn uses_version_2_keys(model: &Model) -> bool {
    let named = |n: Naming<'_>| {
        !n.synonyms.is_empty() || !n.names.is_empty() || !n.aliases.is_empty() || n.provenance.is_some()
    };
    let named_or_translated = model
        .node_types
        .iter()
        .map(|t| (naming(t), &t.properties))
        .chain(model.relation_types.iter().map(|r| (naming(r), &r.properties)))
        .any(|(own, properties)| named(own) || properties.iter().any(|p| named(naming(p))));
    model.ontology.is_some()
        || !model.imports.is_empty()
        || !model.individuals.is_empty()
        || named_or_translated
        || model
            .node_types
            .iter()
            .any(|t| t.r#abstract || !t.relation_restrictions.is_empty() || !t.disjoint_with.is_empty())
        || model.relation_types.iter().any(|r| {
            r.min_count != 0
                || r.max_count.is_some()
                || r.inverse_of.as_deref().is_some_and(|i| !i.is_empty())
                || r.symmetric
        })
}

/// Whether the profiles are what a version-1 file implies: none, apart from a node type's `extraction.identity`.
fn has_version_1_profiles(model: &Model) -> bool {
    let only_identity = |profiles: &Profiles| {
        profiles
            .iter()
            .filter(|(_, settings)| !settings.is_empty())
            .all(|(name, settings)| name == "extraction" && settings.keys().all(|key| key == "identity"))
    };
    model.profiles.values().all(|settings| settings.is_empty())
        && model.node_types.iter().all(|t| only_identity(&t.profiles))
}

fn v1(model: &Model) -> Value {
    let nodes = model.node_types.iter().map(|t| {
        let identity = t
            .profiles
            .get("extraction")
            .and_then(|settings| settings.get("identity"))
            .map_or_else(|| Value::from("chunk"), |identity| identity.0.clone());
        let mut out = Map::new();
        out.insert("label".into(), t.label.as_str().into());
        out.insert("description".into(), t.description.as_str().into());
        out.insert("identity".into(), identity);
        Value::Object(out)
    });
    let relations = model.relation_types.iter().map(|r| {
        let mut out = Map::new();
        out.insert("label".into(), r.label.as_str().into());
        out.insert("description".into(), r.description.as_str().into());
        out.insert("start_labels".into(), strings(&r.start_labels));
        out.insert("end_labels".into(), strings(&r.end_labels));
        Value::Object(out)
    });
    let mut out = Map::new();
    out.insert("entity_types".into(), nodes.collect());
    out.insert("relation_types".into(), relations.collect());
    Value::Object(out)
}

fn v2(model: &Model) -> Result<Value, ModelError> {
    let (nodes, relations, individuals) = own_declarations(model)?;
    let mut out = Map::new();
    out.insert("version".into(), 2.into());
    if let Some(ontology) = &model.ontology {
        out.insert("ontology".into(), ontology_value(ontology));
    }
    if !model.imports.is_empty() {
        out.insert("imports".into(), imports_to_value(&model.imports));
    }
    out.insert("node_types".into(), nodes.into_iter().map(|t| node(t, Some(model))).collect());
    if !relations.is_empty() {
        out.insert("relation_types".into(), relations.into_iter().map(relation_type_to_value).collect());
    }
    if !model.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&model.profiles));
    }
    if !individuals.is_empty() {
        out.insert("individuals".into(), individuals.into_iter().map(individual).collect());
    }
    Ok(Value::Object(out))
}

type Declarations<'m> = (Vec<&'m NodeType>, Vec<&'m RelationType>, Vec<&'m Individual>);

/// What the importing file itself declares; refuses a model that changed or dropped something imported.
fn own_declarations(model: &Model) -> Result<Declarations<'_>, ModelError> {
    Ok((
        own(model, |m| &m.node_types, |t| &t.label, "node type", ErrorCode::DuplicateLabel)?,
        own(model, |m| &m.relation_types, |r| &r.label, "relation type", ErrorCode::DuplicateLabel)?,
        own(model, |m| &m.individuals, |i| &i.id, "individual", ErrorCode::DuplicateIndividual)?,
    ))
}

fn own<'m, T: PartialEq>(
    model: &'m Model,
    items: impl Fn(&Model) -> &Vec<T>,
    name: impl Fn(&T) -> &String,
    noun: &str,
    code: ErrorCode,
) -> Result<Vec<&'m T>, ModelError> {
    if model.imports.is_empty() {
        return Ok(items(model).iter().collect());
    }
    let mut imported: IndexMap<&String, &T> = IndexMap::new();
    for declared in model.imports.iter().flat_map(|i| items(&i.model)) {
        if *imported.entry(name(declared)).or_insert(declared) != declared {
            return Err(ModelError::new(
                code,
                format!("The model: {noun} {:?} is declared differently by two imports", name(declared)),
            ));
        }
    }
    // The last declaration of a name, as a mapping built from the list keeps it.
    let declared = |wanted: &String| items(model).iter().rev().find(|d| name(d) == wanted);
    if let Some((label, _)) = imported.iter().find(|(label, original)| declared(label) != Some(**original)) {
        return Err(ModelError::new(
            code,
            format!(
                "The model changes or drops the imported {noun} {label:?}; an importing model can't change what it \
                 imports, only subtype it"
            ),
        ));
    }
    Ok(items(model).iter().filter(|d| !imported.contains_key(name(d))).collect())
}

/// Refuses `model` unless what its imports declare comes first, in import order, as a model file reads it (4.12).
///
/// Run after [`check_imports`], so every imported declaration is in `model`.
///
/// # Errors
/// `invalid_operation`, naming the order a model file would give.
pub(crate) fn check_import_order(model: &Model) -> Result<(), ModelError> {
    imported_first(model, |m| &m.node_types, |t| &t.label, "node type")?;
    imported_first(model, |m| &m.relation_types, |r| &r.label, "relation type")?;
    imported_first(model, |m| &m.individuals, |i| &i.id, "individual")
}

fn imported_first<T>(
    model: &Model,
    items: impl Fn(&Model) -> &Vec<T>,
    name: impl Fn(&T) -> &String,
    noun: &str,
) -> Result<(), ModelError> {
    let mut imported: Vec<&String> = Vec::new();
    for declared in model.imports.iter().flat_map(|i| items(&i.model)) {
        if !imported.contains(&name(declared)) {
            imported.push(name(declared));
        }
    }
    let names: Vec<&String> = items(model).iter().map(&name).collect();
    if names.get(..imported.len()) == Some(imported.as_slice()) {
        return Ok(());
    }
    Err(ModelError::new(
        ErrorCode::InvalidOperation,
        format!(
            "A model file lists imported {noun}s first, in import order {imported:?}, so it can't keep the order \
             {names:?}"
        ),
    ))
}

/// An `imports` list: each import's path, as the importing file names it.
pub(crate) fn imports_to_value(imports: &[Import]) -> Value {
    imports
        .iter()
        .map(|i| Value::Object(Map::from_iter([("path".to_string(), Value::from(i.path.as_str()))])))
        .collect()
}

/// One node type as a version-2 `node_types` entry, defaults left out.
pub fn node_type_to_value(node_type: &NodeType) -> Value {
    node(node_type, None)
}

/// `node_type` as an entry; within `model`, a redeclared property leaves out what it inherits unchanged.
fn node(node_type: &NodeType, model: Option<&Model>) -> Value {
    let mut out = Map::new();
    out.insert("label".into(), node_type.label.as_str().into());
    out.insert("description".into(), node_type.description.as_str().into());
    if !node_type.parents.is_empty() {
        out.insert("parents".into(), strings(&node_type.parents));
    }
    if !node_type.properties.is_empty() {
        let written = node_type.properties.iter().map(|p| {
            let inherited = model.and_then(|m| m.inherited(&node_type.label, &p.name));
            property(p, inherited.as_ref())
        });
        out.insert("properties".into(), written.collect());
    }
    if !node_type.key.is_empty() {
        out.insert("key".into(), strings(&node_type.key));
    }
    iri(&mut out, node_type.iri.as_deref());
    if !node_type.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&node_type.profiles));
    }
    if node_type.r#abstract {
        out.insert("abstract".into(), true.into());
    }
    if !node_type.disjoint_with.is_empty() {
        out.insert("disjoint_with".into(), strings(&node_type.disjoint_with));
    }
    if !node_type.relation_restrictions.is_empty() {
        out.insert(
            "relation_restrictions".into(),
            node_type.relation_restrictions.iter().map(restriction_to_value).collect(),
        );
    }
    names(&mut out, naming(node_type));
    Value::Object(out)
}

/// One `relation_restrictions` entry, unset keys left out.
pub fn restriction_to_value(restriction: &RelationRestriction) -> Value {
    let mut out = Map::new();
    out.insert("relation".into(), restriction.relation.as_str().into());
    if let Some(ends) = &restriction.end_labels {
        out.insert("end_labels".into(), strings(ends));
    }
    for (key, count) in [("min_count", restriction.min_count), ("max_count", restriction.max_count)] {
        if let Some(count) = count {
            out.insert(key.into(), count.into());
        }
    }
    Value::Object(out)
}

/// One relation type as a version-2 `relation_types` entry, defaults left out.
pub fn relation_type_to_value(relation: &RelationType) -> Value {
    let mut out = Map::new();
    out.insert("label".into(), relation.label.as_str().into());
    out.insert("description".into(), relation.description.as_str().into());
    if !relation.start_labels.is_empty() {
        out.insert("start_labels".into(), strings(&relation.start_labels));
    }
    if !relation.end_labels.is_empty() {
        out.insert("end_labels".into(), strings(&relation.end_labels));
    }
    if !relation.properties.is_empty() {
        out.insert("properties".into(), relation.properties.iter().map(property_to_value).collect());
    }
    iri(&mut out, relation.iri.as_deref());
    if !relation.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&relation.profiles));
    }
    if relation.min_count != 0 {
        out.insert("min_count".into(), relation.min_count.into());
    }
    if let Some(most) = relation.max_count {
        out.insert("max_count".into(), most.into());
    }
    if let Some(inverse) = &relation.inverse_of {
        out.insert("inverse_of".into(), inverse.as_str().into());
    }
    if relation.symmetric {
        out.insert("symmetric".into(), true.into());
    }
    names(&mut out, naming(relation));
    Value::Object(out)
}

/// One property as a version-2 `properties` entry, defaults left out.
pub fn property_to_value(prop: &Property) -> Value {
    property(prop, None)
}

/// `prop` as an entry; a redeclaration of `inherited` also leaves out a `type` and `max_count` equal to its.
fn property(prop: &Property, inherited: Option<&Property>) -> Value {
    let mut out = Map::new();
    out.insert("name".into(), prop.name.as_str().into());
    if prop.r#type != inherited.map_or(PropertyType::String, |i| i.r#type) {
        out.insert("type".into(), prop.r#type.as_str().into());
    }
    if !prop.description.is_empty() {
        out.insert("description".into(), prop.description.as_str().into());
    }
    if let Some(least) = prop.min_count {
        out.insert("min_count".into(), least.into());
    } else if prop.required {
        out.insert("required".into(), true.into());
    }
    if prop.max_count != inherited.map_or(Some(1), |i| i.max_count) {
        out.insert("max_count".into(), prop.max_count.map_or(Value::Null, Value::from));
    }
    if let Some(values) = &prop.values {
        out.insert("values".into(), strings(values));
    }
    let facets: [(&str, Option<&Json>); 4] = [
        ("default", prop.default.as_ref()),
        ("value", prop.value.as_ref()),
        ("minimum", prop.minimum.as_ref()),
        ("maximum", prop.maximum.as_ref()),
    ];
    for (key, value) in facets {
        if let Some(value) = value {
            out.insert(key.into(), value.0.clone());
        }
    }
    if let Some(unit) = &prop.unit {
        out.insert("unit".into(), unit.as_str().into());
    }
    iri(&mut out, prop.iri.as_deref());
    if !prop.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&prop.profiles));
    }
    names(&mut out, naming(prop));
    Value::Object(out)
}

/// One `provenance` entry (4.19), unset keys and `reviewed: false` left out.
pub fn provenance_to_value(provenance: &Provenance) -> Value {
    provenance_value(provenance)
}

/// One `individuals` entry, empty keys left out.
pub fn individual_to_value(entry: &Individual) -> Value {
    individual(entry)
}

/// The `ontology` block, empty keys left out.
pub fn ontology_to_value(ontology: &Ontology) -> Value {
    ontology_value(ontology)
}

fn iri(out: &mut Map<String, Value>, iri: Option<&str>) {
    if let Some(iri) = iri.filter(|i| !i.is_empty()) {
        out.insert("iri".into(), iri.into());
    }
}
