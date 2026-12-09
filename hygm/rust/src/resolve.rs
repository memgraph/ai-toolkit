//! The resolved form: a validated model with nothing left to work out (docs/contract.md, 4.18).
//!
//! Imports inlined, ancestors, effective properties, keys and relation
//! restrictions, and endpoints expanded to descendants. Key and list order
//! are fixed, so [`resolved_to_json`] writes the same bytes as `hygm resolve`.

use serde_json::{Map, Value};

use crate::error::ModelError;
use crate::json::{to_python_json, Json};
use crate::types::{
    Individual, Model, Names, NodeType, Ontology, Profiles, Property, Provenance, RelationRestriction, RelationType,
    Side,
};
use crate::validation::validate_model;

/// The `format` every resolved file names.
pub const RESOLVED_FORMAT: &str = "hygm-resolved";

/// The resolved form's own version.
pub const RESOLVED_VERSION: u64 = 1;

/// The model format version whose meaning the resolved form carries.
pub const RESOLVED_MODEL_VERSION: u64 = 2;

/// `model` in the resolved form, as a JSON value.
///
/// # Errors
/// A [`ModelError`] with every problem's code when `model` fails
/// [`validate_model`]: nothing is resolved from an invalid model.
pub fn resolve_model(model: &Model) -> Result<Value, ModelError> {
    let issues = validate_model(model);
    if !issues.is_empty() {
        let problems: Vec<&str> = issues.iter().map(|i| i.message.as_str()).collect();
        return Err(ModelError::with_codes(
            issues.iter().map(|i| i.code).collect(),
            format!("Can't resolve an invalid model: {}", problems.join("; ")),
        ));
    }
    let mut out = Map::new();
    out.insert("format".into(), RESOLVED_FORMAT.into());
    out.insert("version".into(), RESOLVED_VERSION.into());
    out.insert("model_version".into(), RESOLVED_MODEL_VERSION.into());
    if let Some(ontology) = &model.ontology {
        out.insert("ontology".into(), ontology_value(ontology));
    }
    out.insert("node_types".into(), model.node_types.iter().map(|n| node(model, n)).collect());
    out.insert("relation_types".into(), model.relation_types.iter().map(|r| relation(model, r)).collect());
    if !model.individuals.is_empty() {
        out.insert("individuals".into(), model.individuals.iter().map(individual).collect());
    }
    if !model.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&model.profiles));
    }
    Ok(Value::Object(out))
}

/// `model` resolved, as the text `hygm resolve` writes: two-space indented JSON with a final newline.
///
/// # Errors
/// As [`resolve_model`].
pub fn resolved_to_json(model: &Model) -> Result<String, ModelError> {
    Ok(to_python_json(&resolve_model(model)?) + "\n")
}

pub(crate) fn strings(items: &[String]) -> Value {
    items.iter().map(|s| Value::from(s.as_str())).collect()
}

/// What names a type or property beyond its label: `synonyms`, `names`, `aliases` and `provenance`, empty ones left out.
pub(crate) struct Naming<'a> {
    pub synonyms: &'a [String],
    pub names: &'a Names,
    pub aliases: &'a [String],
    pub provenance: Option<&'a Provenance>,
}

/// The [`Naming`] of a node type, relation type or property.
pub(crate) fn naming<T: Named>(item: &T) -> Naming<'_> {
    item.naming()
}

pub(crate) trait Named {
    fn naming(&self) -> Naming<'_>;
}

macro_rules! named {
    ($($kind:ty),*) => {$(
        impl Named for $kind {
            fn naming(&self) -> Naming<'_> {
                Naming {
                    synonyms: &self.synonyms,
                    names: &self.names,
                    aliases: &self.aliases,
                    provenance: self.provenance.as_ref(),
                }
            }
        }
    )*};
}

named!(NodeType, RelationType, Property);

pub(crate) fn names(out: &mut Map<String, Value>, naming: Naming<'_>) {
    if !naming.synonyms.is_empty() {
        out.insert("synonyms".into(), strings(naming.synonyms));
    }
    if !naming.names.is_empty() {
        out.insert("names".into(), naming.names.iter().map(|(k, v)| (k.clone(), Value::from(v.as_str()))).collect());
    }
    if !naming.aliases.is_empty() {
        out.insert("aliases".into(), strings(naming.aliases));
    }
    if let Some(provenance) = naming.provenance {
        out.insert("provenance".into(), provenance_value(provenance));
    }
}

/// A `provenance` entry (4.19), unset keys and `reviewed: false` left out.
pub(crate) fn provenance_value(provenance: &Provenance) -> Value {
    let mut out = Map::new();
    out.insert("source".into(), provenance.source.as_str().into());
    if let Some(by) = &provenance.by {
        out.insert("by".into(), by.as_str().into());
    }
    if let Some(confidence) = provenance.confidence.and_then(serde_json::Number::from_f64) {
        out.insert("confidence".into(), Value::Number(confidence));
    }
    if let Some(version) = provenance.version {
        out.insert("version".into(), version.into());
    }
    if provenance.reviewed {
        out.insert("reviewed".into(), true.into());
    }
    Value::Object(out)
}

pub(crate) fn profiles(profiles: &Profiles) -> Value {
    profiles
        .iter()
        .map(|(name, settings)| {
            (name.clone(), Value::Object(settings.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect()))
        })
        .collect()
}

pub(crate) fn ontology_value(ontology: &Ontology) -> Value {
    let mut out = Map::new();
    for (key, value) in [
        ("name", &ontology.name),
        ("description", &ontology.description),
        ("iri", &ontology.iri),
        ("version_info", &ontology.version_info),
    ] {
        if let Some(value) = value {
            out.insert(key.into(), value.as_str().into());
        }
    }
    let mut scope = Map::new();
    for (key, value) in [("includes", &ontology.includes), ("excludes", &ontology.excludes)] {
        if !value.is_empty() {
            scope.insert(key.into(), strings(value));
        }
    }
    if !scope.is_empty() {
        out.insert("scope".into(), Value::Object(scope));
    }
    for (key, value) in
        [("competency_questions", &ontology.competency_questions), ("maintainers", &ontology.maintainers)]
    {
        if !value.is_empty() {
            out.insert(key.into(), strings(value));
        }
    }
    if let Some(conventions) = &ontology.conventions {
        let fields = [
            ("node_case", &conventions.node_case),
            ("property_case", &conventions.property_case),
            ("relation_case", &conventions.relation_case),
            ("number", &conventions.number),
        ];
        out.insert(
            "conventions".into(),
            fields
                .into_iter()
                .filter_map(|(k, v)| v.as_ref().map(|v| (k.to_string(), Value::from(v.as_str()))))
                .collect(),
        );
    }
    Value::Object(out)
}

pub(crate) fn individual(individual: &Individual) -> Value {
    let mut out = Map::new();
    out.insert("id".into(), individual.id.as_str().into());
    out.insert("type".into(), individual.r#type.as_str().into());
    if let Some(iri) = individual.iri.as_deref().filter(|i| !i.is_empty()) {
        out.insert("iri".into(), iri.into());
    }
    if !individual.properties.is_empty() {
        out.insert("properties".into(), individual.properties.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect());
    }
    if !individual.relations.is_empty() {
        out.insert("relations".into(), individual.relations.iter().map(|(k, v)| (k.clone(), strings(v))).collect());
    }
    Value::Object(out)
}

fn node(model: &Model, node: &NodeType) -> Value {
    let ancestors = model.ancestors(&node.label);
    let mut out = Map::new();
    out.insert("label".into(), node.label.as_str().into());
    out.insert("description".into(), node.description.as_str().into());
    if !node.parents.is_empty() {
        out.insert("parents".into(), strings(&node.parents));
    }
    if !ancestors.is_empty() {
        out.insert("ancestors".into(), strings(&ancestors));
    }
    if node.r#abstract {
        out.insert("abstract".into(), true.into());
    }
    let key = model.key_of(&node.label);
    if !key.is_empty() {
        out.insert("key".into(), strings(&key));
    }
    let properties = model.properties_of(&node.label);
    if !properties.is_empty() {
        out.insert(
            "properties".into(),
            properties.iter().map(|p| property(p, &introduced_by(model, &node.label, &ancestors, &p.name))).collect(),
        );
    }
    if let Some(iri) = node.iri.as_deref().filter(|i| !i.is_empty()) {
        out.insert("iri".into(), iri.into());
    }
    if !node.disjoint_with.is_empty() {
        out.insert("disjoint_with".into(), strings(&node.disjoint_with));
    }
    names(&mut out, naming(node));
    let owners: Vec<&str> = std::iter::once(node.label.as_str()).chain(ancestors.iter().map(String::as_str)).collect();
    let restrictions: Vec<Value> = owners
        .iter()
        .rev()
        .flat_map(|owner| {
            model
                .node_type(owner)
                .map(|n| n.relation_restrictions.as_slice())
                .unwrap_or_default()
                .iter()
                .map(move |r| restriction(model, r, owner))
        })
        .collect();
    if !restrictions.is_empty() {
        out.insert("relation_restrictions".into(), Value::Array(restrictions));
    }
    if !node.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&node.profiles));
    }
    Value::Object(out)
}

/// The type that introduces property `name` to `label`: the farthest declarer among it and its ancestors.
fn introduced_by(model: &Model, label: &str, ancestors: &[String], name: &str) -> String {
    std::iter::once(label)
        .chain(ancestors.iter().map(String::as_str))
        .rev()
        .find(|owner| model.node_type(owner).is_some_and(|n| n.properties.iter().any(|p| p.name == name)))
        .unwrap_or(label)
        .to_string()
}

fn restriction(model: &Model, restriction: &RelationRestriction, declared_by: &str) -> Value {
    let mut out = Map::new();
    out.insert("relation".into(), restriction.relation.as_str().into());
    if let Some(ends) = &restriction.end_labels {
        out.insert("end_labels".into(), strings(ends));
        out.insert("end_types".into(), strings(&model.expanded(ends)));
    }
    for (key, count) in [("min_count", restriction.min_count), ("max_count", restriction.max_count)] {
        if let Some(count) = count {
            out.insert(key.into(), count.into());
        }
    }
    out.insert("declared_by".into(), declared_by.into());
    Value::Object(out)
}

fn relation(model: &Model, relation: &RelationType) -> Value {
    let mut out = Map::new();
    out.insert("label".into(), relation.label.as_str().into());
    out.insert("description".into(), relation.description.as_str().into());
    if !relation.start_labels.is_empty() {
        out.insert("start_labels".into(), strings(&relation.start_labels));
    }
    if !relation.end_labels.is_empty() {
        out.insert("end_labels".into(), strings(&relation.end_labels));
    }
    out.insert("start_types".into(), strings(&model.endpoint_labels(relation, Side::Start)));
    out.insert("end_types".into(), strings(&model.endpoint_labels(relation, Side::End)));
    if !relation.properties.is_empty() {
        out.insert("properties".into(), relation.properties.iter().map(|p| property(p, &relation.label)).collect());
    }
    if let Some(iri) = relation.iri.as_deref().filter(|i| !i.is_empty()) {
        out.insert("iri".into(), iri.into());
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
    if !relation.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&relation.profiles));
    }
    Value::Object(out)
}

/// `prop` with its effective facets: `type` always, `max_count` left out only at its default of 1.
fn property(prop: &Property, declared_by: &str) -> Value {
    let mut out = Map::new();
    out.insert("name".into(), prop.name.as_str().into());
    out.insert("type".into(), prop.r#type.as_str().into());
    if !prop.description.is_empty() {
        out.insert("description".into(), prop.description.as_str().into());
    }
    if prop.required {
        out.insert("required".into(), true.into());
    }
    if let Some(values) = &prop.values {
        out.insert("values".into(), strings(values));
    }
    if let Some(least) = prop.min_count {
        out.insert("min_count".into(), least.into());
    }
    if prop.max_count != Some(1) {
        out.insert("max_count".into(), prop.max_count.map_or(Value::Null, Value::from));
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
    for (key, value) in [("unit", &prop.unit), ("iri", &prop.iri)] {
        if let Some(value) = value {
            out.insert(key.into(), value.as_str().into());
        }
    }
    names(&mut out, naming(prop));
    if !prop.profiles.is_empty() {
        out.insert("profiles".into(), profiles(&prop.profiles));
    }
    out.insert("declared_by".into(), declared_by.into());
    Value::Object(out)
}
