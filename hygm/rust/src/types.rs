//! The model: node and relation types, properties, individuals (docs/contract.md, section 4).
//!
//! Each type's `checked` is the construction check the Python types run in
//! `__post_init__`: identifiers, language tags, counts and a property's own
//! facets. The hierarchy queries on [`Model`] assume a model that passed
//! [`crate::validate_model`]; on a parent cycle they stop rather than loop.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::error::{ErrorCode, ModelError};
use crate::facets::{check_facets, is_multi_valued, merge, refine};
use crate::json::Json;

/// One profile's settings at one level.
pub type Settings = IndexMap<String, Json>;

/// Profile settings by profile name (docs/contract.md, section 5).
pub type Profiles = IndexMap<String, Settings>;

/// Display names and translations by BCP 47 language tag (docs/contract.md, 4.13).
pub type Names = IndexMap<String, String>;

/// The contract's logical property types (docs/contract.md, 4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PropertyType {
    /// `string`
    #[default]
    String,
    /// `integer`
    Integer,
    /// `float`
    Float,
    /// `decimal`
    Decimal,
    /// `boolean`
    Boolean,
    /// `date`, an ISO 8601 date string
    Date,
    /// `datetime`, an ISO 8601 date-time string
    Datetime,
    /// `json`, any JSON value
    Json,
}

impl PropertyType {
    /// Every property type, in the contract's order.
    pub const ALL: [PropertyType; 8] = [
        PropertyType::String,
        PropertyType::Integer,
        PropertyType::Float,
        PropertyType::Decimal,
        PropertyType::Boolean,
        PropertyType::Date,
        PropertyType::Datetime,
        PropertyType::Json,
    ];

    /// The type as a model file spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            PropertyType::String => "string",
            PropertyType::Integer => "integer",
            PropertyType::Float => "float",
            PropertyType::Decimal => "decimal",
            PropertyType::Boolean => "boolean",
            PropertyType::Date => "date",
            PropertyType::Datetime => "datetime",
            PropertyType::Json => "json",
        }
    }

    /// The type a model file spells `name`, if any.
    pub fn parse(name: &str) -> Option<PropertyType> {
        Self::ALL.into_iter().find(|t| t.as_str() == name)
    }

    /// Whether the type takes `minimum` and `maximum`.
    pub fn is_ordered(self) -> bool {
        matches!(
            self,
            PropertyType::Integer
                | PropertyType::Float
                | PropertyType::Decimal
                | PropertyType::Date
                | PropertyType::Datetime
        )
    }
}

/// Whether `value` is a valid Cypher identifier, `^[A-Za-z_][A-Za-z0-9_]*$` (docs/contract.md, 4.10).
pub fn is_valid_identifier(value: &str) -> bool {
    let mut chars = value.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(crate) fn identifier(value: &str, role: &str) -> Result<(), ModelError> {
    if is_valid_identifier(value) {
        return Ok(());
    }
    Err(ModelError::new(
        ErrorCode::InvalidIdentifier,
        format!(
            "Invalid {role} {value:?}: must be a valid identifier (letters, digits, underscore, not starting with \
             a digit) to use directly in a Cypher query"
        ),
    ))
}

/// BCP 47's shape only, `^[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8})*$`: hygm doesn't carry the IANA registry.
fn is_language_tag(tag: &str) -> bool {
    let mut parts = tag.split('-');
    let primary = parts.next().unwrap_or("");
    (2..=8).contains(&primary.len())
        && primary.chars().all(|c| c.is_ascii_alphabetic())
        && parts.all(|p| (1..=8).contains(&p.len()) && p.chars().all(|c| c.is_ascii_alphanumeric()))
}

pub(crate) fn check_names(names: &Names, what: &str) -> Result<(), ModelError> {
    match names.iter().find(|(tag, _)| !is_language_tag(tag)) {
        None => Ok(()),
        Some((tag, name)) => Err(ModelError::new(
            ErrorCode::InvalidFormat,
            format!("{what}: names must map BCP 47 language tags to strings, got {tag:?}: {name:?}"),
        )),
    }
}

/// `aliases` as former names, each a valid identifier, and `provenance` within its own rules (docs/contract.md, 4.19).
pub(crate) fn check_aliases(aliases: &[String], provenance: Option<&Provenance>, what: &str) -> Result<(), ModelError> {
    aliases.iter().try_for_each(|alias| identifier(alias, &format!("alias in {what}")))?;
    provenance.map_or(Ok(()), |p| p.clone().checked().map(drop))
}

fn check_counts(min_count: Option<u64>, max_count: Option<u64>, what: &str) -> Result<(), ModelError> {
    match (min_count, max_count) {
        (Some(least), Some(most)) if least > most => Err(ModelError::new(
            ErrorCode::CountConflict,
            format!("{what}: min_count {least} is above max_count {most}"),
        )),
        _ => Ok(()),
    }
}

/// Where a fact in a model came from (docs/contract.md, 4.19).
pub const PROVENANCE_SOURCES: [&str; 5] = ["modeler", "owl", "catalog", "llm", "export"];

/// Where a type or property came from, so a reader can tell a guess from a reviewed fact (docs/contract.md, 4.19).
///
/// A type or property without one was written by a Modeler.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Provenance {
    /// What produced it, one of [`PROVENANCE_SOURCES`].
    pub source: String,
    /// The tool or person that produced it.
    pub by: Option<String>,
    /// How sure the producer was, from 0 to 1.
    pub confidence: Option<f64>,
    /// The version of the model it came in, as its store numbers versions.
    pub version: Option<u64>,
    /// A Modeler confirmed it.
    pub reviewed: bool,
}

impl Provenance {
    /// Refused when the source isn't one of [`PROVENANCE_SOURCES`] or the confidence is outside 0 to 1.
    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        if !PROVENANCE_SOURCES.contains(&self.source.as_str()) {
            return Err(ModelError::new(
                ErrorCode::InvalidFormat,
                format!("provenance source must be one of {PROVENANCE_SOURCES:?}, got {:?}", self.source),
            ));
        }
        if let Some(confidence) = self.confidence.filter(|c| !(0.0..=1.0).contains(c)) {
            return Err(ModelError::new(
                ErrorCode::InvalidFormat,
                format!("provenance confidence must be from 0 to 1, got {confidence}"),
            ));
        }
        Ok(self)
    }
}

/// The naming styles [`Conventions`] may ask for (docs/contract.md, 4.11).
pub const CASES: [&str; 4] = ["upper_camel", "lower_camel", "snake", "upper_snake"];

/// The grammatical numbers [`Conventions::number`] may ask for.
pub const NUMBERS: [&str; 2] = ["singular", "plural"];

/// The naming conventions a model follows, which lint checks (docs/contract.md, 4.11).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Conventions {
    /// The case of node labels, one of [`CASES`].
    pub node_case: Option<String>,
    /// The case of property names.
    pub property_case: Option<String>,
    /// The case of relation types.
    pub relation_case: Option<String>,
    /// `singular` or `plural`.
    pub number: Option<String>,
}

impl Conventions {
    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        for (name, value) in [
            ("node_case", &self.node_case),
            ("property_case", &self.property_case),
            ("relation_case", &self.relation_case),
        ] {
            if let Some(value) = value.as_deref().filter(|v| !CASES.contains(v)) {
                return Err(ModelError::new(
                    ErrorCode::InvalidFormat,
                    format!("conventions {name} must be one of {CASES:?}, got {value:?}"),
                ));
            }
        }
        if let Some(number) = self.number.as_deref().filter(|n| !NUMBERS.contains(n)) {
            return Err(ModelError::new(
                ErrorCode::InvalidFormat,
                format!("conventions number must be one of {NUMBERS:?}, got {number:?}"),
            ));
        }
        Ok(self)
    }
}

/// What a model is for: its scope, the questions it answers, who keeps it (docs/contract.md, 4.11).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ontology {
    /// A short name.
    pub name: Option<String>,
    /// The domain the ontology covers.
    pub description: Option<String>,
    /// The ontology's IRI.
    pub iri: Option<String>,
    /// A free-form release name, not the format version.
    pub version_info: Option<String>,
    /// What is deliberately in scope.
    pub includes: Vec<String>,
    /// What is deliberately out of scope.
    pub excludes: Vec<String>,
    /// The questions the ontology must answer.
    pub competency_questions: Vec<String>,
    /// Who maintains it.
    pub maintainers: Vec<String>,
    /// The naming conventions, when stated.
    pub conventions: Option<Conventions>,
}

/// A property a node or relation type declares, with its facets (docs/contract.md, 4.5, 4.14).
///
/// `required` is shorthand for `min_count: 1`, kept in step: `min_count` is
/// stored only above 1, so each fact has one spelling. A property is
/// multi-valued, a list, when `max_count` is None or above 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    /// The property key, a valid identifier.
    pub name: String,
    /// The logical type.
    pub r#type: PropertyType,
    /// What the property holds.
    pub description: String,
    /// Every instance has a non-null value.
    pub required: bool,
    /// The allowed values; only on a string property.
    pub values: Option<Vec<String>>,
    /// The property's IRI.
    pub iri: Option<String>,
    /// Profile settings for this property.
    pub profiles: Profiles,
    /// Other names for the same property.
    pub synonyms: Vec<String>,
    /// Display names by language tag.
    pub names: Names,
    /// The fewest values an instance has, when above 1; see [`Property::least_count`].
    pub min_count: Option<u64>,
    /// The most values an instance has; None for no limit, 0 to forbid the property on a subtype.
    pub max_count: Option<u64>,
    /// Filled in when an instance is created without a value.
    pub default: Option<Json>,
    /// The one value every instance has.
    pub value: Option<Json>,
    /// The inclusive lower bound, on an ordered type.
    pub minimum: Option<Json>,
    /// The inclusive upper bound, on an ordered type.
    pub maximum: Option<Json>,
    /// The unit of a numeric value; documentation.
    pub unit: Option<String>,
    /// Former names, oldest first, that queries may still use (4.19).
    pub aliases: Vec<String>,
    /// Where the property came from; None when a Modeler wrote it (4.19).
    pub provenance: Option<Provenance>,
}

impl Property {
    /// A single-valued, optional `string` property with nothing else set.
    pub fn named(name: impl Into<String>) -> Self {
        Property {
            name: name.into(),
            r#type: PropertyType::String,
            description: String::new(),
            required: false,
            values: None,
            iri: None,
            profiles: Profiles::new(),
            synonyms: Vec::new(),
            names: Names::new(),
            min_count: None,
            max_count: Some(1),
            default: None,
            value: None,
            minimum: None,
            maximum: None,
            unit: None,
            aliases: Vec::new(),
            provenance: None,
        }
    }

    /// The fewest values an instance has: `min_count`, else 1 if required, else 0.
    pub fn least_count(&self) -> u64 {
        self.min_count.unwrap_or(u64::from(self.required))
    }

    /// Whether a value is a list: `max_count` is None or above 1.
    pub fn multi_valued(&self) -> bool {
        is_multi_valued(self.max_count)
    }

    /// The property with its counts normalized, refused when its own facets contradict each other.
    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        let r#type = self.r#type;
        self.checked_as(Ok(r#type))
    }

    /// As [`Property::checked`], with the type as read: `Err` holds a value that names no type,
    /// refused at the point hygm's construction check refuses it.
    pub(crate) fn checked_as(mut self, r#type: Result<PropertyType, String>) -> Result<Self, ModelError> {
        identifier(&self.name, "property name")?;
        check_names(&self.names, &format!("Property {:?}", self.name))?;
        check_aliases(&self.aliases, self.provenance.as_ref(), &format!("Property {:?}", self.name))?;
        if let Some(least) = self.min_count {
            if self.required && least == 0 {
                return Err(ModelError::new(
                    ErrorCode::CountConflict,
                    format!("Property {:?}: required, but min_count is 0", self.name),
                ));
            }
            self.required = least >= 1;
            self.min_count = (least > 1).then_some(least);
        }
        self.r#type = r#type.map_err(|got| {
            ModelError::new(
                ErrorCode::UnknownPropertyType,
                format!(
                    "Property {:?}: type must be one of {:?}, got {got}",
                    self.name,
                    PropertyType::ALL.map(PropertyType::as_str)
                ),
            )
        })?;
        if self.values.is_some() && self.r#type != PropertyType::String {
            return Err(ModelError::new(
                ErrorCode::ValuesNotString,
                format!(
                    "Property {:?}: values are only allowed on a string property, not {:?}",
                    self.name,
                    self.r#type.as_str()
                ),
            ));
        }
        check_facets(&self)?;
        Ok(self)
    }
}

/// How a node type narrows a relation for its own instances (docs/contract.md, 4.16).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RelationRestriction {
    /// The relation type narrowed.
    pub relation: String,
    /// Where the relation may end from this type's instances; None keeps the inherited ones.
    pub end_labels: Option<Vec<String>>,
    /// The fewest such relationships an instance starts; None keeps the inherited count.
    pub min_count: Option<u64>,
    /// The most; None keeps the inherited count.
    pub max_count: Option<u64>,
}

impl RelationRestriction {
    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        identifier(&self.relation, "relation type")?;
        check_counts(self.min_count, self.max_count, &format!("Restriction of {:?}", self.relation))?;
        Ok(self)
    }
}

/// A node label the model declares (docs/contract.md, 4.3).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NodeType {
    /// The label, a valid identifier.
    pub label: String,
    /// What the type covers.
    pub description: String,
    /// Supertypes: every instance of this type is also one of each.
    pub parents: Vec<String>,
    /// Properties declared here; inherited ones are not repeated.
    pub properties: Vec<Property>,
    /// Property names whose values identify one entity across sources.
    pub key: Vec<String>,
    /// The type's IRI.
    pub iri: Option<String>,
    /// Profile settings for this type.
    pub profiles: Profiles,
    /// The type has no direct instances.
    pub r#abstract: bool,
    /// Types no instance of this one also belongs to; declared on one side.
    pub disjoint_with: Vec<String>,
    /// Other names for the same concept.
    pub synonyms: Vec<String>,
    /// Display names by language tag.
    pub names: Names,
    /// Relations narrowed for this type's instances.
    pub relation_restrictions: Vec<RelationRestriction>,
    /// Former labels, oldest first, that queries may still use (4.19).
    pub aliases: Vec<String>,
    /// Where the type came from; None when a Modeler wrote it (4.19).
    pub provenance: Option<Provenance>,
}

impl NodeType {
    /// A node type with only a label.
    pub fn labeled(label: impl Into<String>) -> Self {
        NodeType { label: label.into(), ..NodeType::default() }
    }

    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        identifier(&self.label, "node label")?;
        check_names(&self.names, &format!("Node type {:?}", self.label))?;
        check_aliases(&self.aliases, self.provenance.as_ref(), &format!("Node type {:?}", self.label))?;
        Ok(self)
    }

    /// This type's own restriction of `relation`, if it declares one.
    pub fn restriction(&self, relation: &str) -> Option<&RelationRestriction> {
        self.relation_restrictions.iter().find(|r| r.relation == relation)
    }
}

/// A relationship type and the node labels it may connect (docs/contract.md, 4.4, 4.16).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RelationType {
    /// The relationship type, a valid identifier.
    pub label: String,
    /// What the relationship means.
    pub description: String,
    /// Labels it may start at, each admitting its descendants; empty is any declared label.
    pub start_labels: Vec<String>,
    /// Labels it may end at, likewise.
    pub end_labels: Vec<String>,
    /// Properties a relationship of this type carries.
    pub properties: Vec<Property>,
    /// The type's IRI.
    pub iri: Option<String>,
    /// Profile settings for this type.
    pub profiles: Profiles,
    /// Other names for the same relationship.
    pub synonyms: Vec<String>,
    /// Display names by language tag.
    pub names: Names,
    /// The fewest relationships of this type a start node has.
    pub min_count: u64,
    /// The most; None for no limit.
    pub max_count: Option<u64>,
    /// The relation type every one of these implies backwards.
    pub inverse_of: Option<String>,
    /// `(a)-[:R]->(b)` implies `(b)-[:R]->(a)`.
    pub symmetric: bool,
    /// Former labels, oldest first, that queries may still use (4.19).
    pub aliases: Vec<String>,
    /// Where the type came from; None when a Modeler wrote it (4.19).
    pub provenance: Option<Provenance>,
}

impl RelationType {
    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        identifier(&self.label, "relation type")?;
        let what = format!("Relation type {:?}", self.label);
        check_names(&self.names, &what)?;
        check_aliases(&self.aliases, self.provenance.as_ref(), &what)?;
        check_counts(Some(self.min_count), self.max_count, &what)?;
        if let Some(inverse) = &self.inverse_of {
            identifier(inverse, "relation type")?;
        }
        Ok(self)
    }
}

/// An instance the ontology carries (docs/contract.md, 4.17).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Individual {
    /// Stands for the individual in other individuals' `relations`.
    pub id: String,
    /// The node type it is an instance of.
    pub r#type: String,
    /// Its IRI, if it has one.
    pub iri: Option<String>,
    /// Values by property name, as JSON values.
    pub properties: IndexMap<String, Json>,
    /// Target individual ids by relation type.
    pub relations: IndexMap<String, Vec<String>>,
}

impl Individual {
    pub(crate) fn checked(self) -> Result<Self, ModelError> {
        identifier(&self.id, "individual id")?;
        identifier(&self.r#type, "node label")?;
        for name in self.properties.keys() {
            identifier(name, "property name")?;
        }
        for name in self.relations.keys() {
            identifier(name, "relation type")?;
        }
        Ok(self)
    }
}

/// One model another builds on (docs/contract.md, 4.12).
#[derive(Debug, Clone, PartialEq)]
pub struct Import {
    /// The imported file, relative to the importing file.
    pub path: String,
    /// The imported model, its own imports resolved.
    pub model: Arc<Model>,
}

/// Which end of a relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// `start_labels`
    Start,
    /// `end_labels`
    End,
}

/// A graph model: node types and the relation types between them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Model {
    /// Every node type, imported ones first.
    pub node_types: Vec<NodeType>,
    /// Every relation type, imported ones first.
    pub relation_types: Vec<RelationType>,
    /// Model-wide profile settings.
    pub profiles: Profiles,
    /// What the model is for, if stated.
    pub ontology: Option<Ontology>,
    /// The models this one builds on; their types are in `node_types` and `relation_types` too.
    pub imports: Vec<Import>,
    /// The instances the ontology carries, imported ones first.
    pub individuals: Vec<Individual>,
}

impl Model {
    /// The first node type labelled `label`.
    pub fn node_type(&self, label: &str) -> Option<&NodeType> {
        self.node_types.iter().find(|t| t.label == label)
    }

    /// The first relation type labelled `label`.
    pub fn relation_type(&self, label: &str) -> Option<&RelationType> {
        self.relation_types.iter().find(|r| r.label == label)
    }

    /// Every node label, in declaration order.
    pub fn node_labels(&self) -> Vec<&str> {
        self.node_types.iter().map(|t| t.label.as_str()).collect()
    }

    /// Every supertype of `label`, nearest first. Parents that aren't declared are skipped.
    pub fn ancestors(&self, label: &str) -> Vec<String> {
        let mut found: Vec<String> = Vec::new();
        let mut frontier = std::collections::VecDeque::from([label.to_string()]);
        while let Some(current) = frontier.pop_front() {
            for parent in self.node_type(&current).map(|n| n.parents.as_slice()).unwrap_or_default() {
                if !found.contains(parent) && parent != label && self.node_type(parent).is_some() {
                    found.push(parent.clone());
                    frontier.push_back(parent.clone());
                }
            }
        }
        found
    }

    /// Every subtype of `label`, in declaration order.
    pub fn descendants(&self, label: &str) -> Vec<String> {
        self.node_types
            .iter()
            .filter(|t| t.label != label && self.ancestors(&t.label).iter().any(|a| a == label))
            .map(|t| t.label.clone())
            .collect()
    }

    /// Whether every `label` instance is an `other` instance: the same type or a descendant.
    pub fn is_a(&self, label: &str, other: &str) -> bool {
        label == other || self.ancestors(label).iter().any(|a| a == other)
    }

    /// The key identifying a `label` instance: its own, else its nearest ancestor's; empty if none.
    pub fn key_of(&self, label: &str) -> Vec<String> {
        std::iter::once(label.to_string())
            .chain(self.ancestors(label))
            .filter_map(|owner| self.node_type(&owner).filter(|n| !n.key.is_empty()).map(|n| n.key.clone()))
            .next()
            .unwrap_or_default()
    }

    /// The labels `relation` may connect at `side`: each named label and its descendants, or every declared label.
    pub fn endpoint_labels(&self, relation: &RelationType, side: Side) -> Vec<String> {
        let labels = match side {
            Side::Start => &relation.start_labels,
            Side::End => &relation.end_labels,
        };
        if labels.is_empty() {
            return self.node_types.iter().map(|t| t.label.clone()).collect();
        }
        self.expanded(labels)
    }

    /// `labels` and each one's descendants, without repeats.
    pub fn expanded(&self, labels: &[String]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for label in labels.iter().cloned().chain(labels.iter().flat_map(|l| self.descendants(l))) {
            if !out.contains(&label) {
                out.push(label);
            }
        }
        out
    }

    /// The properties a `label` instance has, with their effective facets; inherited ones first (4.15).
    ///
    /// A redeclaration that contradicts what it inherits is as declared, and
    /// one inherited from parents that allow no common value is the first
    /// parent's, both for [`crate::validate_model`] to report.
    pub fn properties_of(&self, label: &str) -> Vec<Property> {
        self.effective(label, &HashSet::new()).into_values().collect()
    }

    /// Property `name` as `label`'s parents give it, before `label`'s own redeclaration.
    pub fn inherited(&self, label: &str, name: &str) -> Option<Property> {
        self.parents_give(label, &HashSet::new()).swap_remove(name)
    }

    fn effective(&self, label: &str, visiting: &HashSet<String>) -> IndexMap<String, Property> {
        let mut effective = self.parents_give(label, visiting);
        for prop in self.node_type(label).map(|n| n.properties.as_slice()).unwrap_or_default() {
            let refined = match effective.get(&prop.name) {
                Some(inherited) => refine(inherited, prop).unwrap_or_else(|_| prop.clone()),
                None => prop.clone(),
            };
            effective.insert(prop.name.clone(), refined);
        }
        effective
    }

    fn parents_give(&self, label: &str, visiting: &HashSet<String>) -> IndexMap<String, Property> {
        let mut merged: IndexMap<String, Property> = IndexMap::new();
        let Some(node) = self.node_type(label) else { return merged };
        let mut deeper = visiting.clone();
        deeper.insert(label.to_string());
        for parent in &node.parents {
            if visiting.contains(parent) || parent == label || self.node_type(parent).is_none() {
                continue;
            }
            for prop in self.effective(parent, &deeper).into_values() {
                match merged.get(&prop.name) {
                    None => {
                        merged.insert(prop.name.clone(), prop);
                    }
                    Some(seen) if *seen == prop => {}
                    Some(seen) => {
                        // With no facets both allow, the first parent's stand, for validation to report.
                        if let Ok(both) = merge(seen, &prop) {
                            merged.insert(prop.name.clone(), both);
                        }
                    }
                }
            }
        }
        merged
    }

    /// Whether a `label` instance may start `relation`: it is one of its start labels, or a descendant.
    pub fn may_start(&self, label: &str, relation: &RelationType) -> bool {
        relation.start_labels.is_empty() || relation.start_labels.iter().any(|start| self.is_a(label, start))
    }

    /// The relation type `label` implies backwards: its `inverse_of`, else the
    /// one declaring itself `label`'s inverse, else `label` when symmetric.
    pub fn inverse(&self, label: &str) -> Option<String> {
        let relation = self.relation_type(label)?;
        if let Some(inverse) = &relation.inverse_of {
            return Some(inverse.clone());
        }
        self.relation_types
            .iter()
            .find(|r| r.inverse_of.as_deref() == Some(label))
            .map(|r| r.label.clone())
            .or_else(|| relation.symmetric.then(|| label.to_string()))
    }

    /// `relation` as instances of node type `label` have it, narrowed by every restriction they inherit (4.16).
    ///
    /// None if `relation` isn't declared or `label`'s instances can't start it.
    pub fn relation_for(&self, label: &str, relation: &str) -> Option<RelationType> {
        let declared = self.relation_type(relation)?;
        if self.node_type(label).is_none() || !self.may_start(label, declared) {
            return None;
        }
        Some(self.restricted(label, declared, &HashSet::new()))
    }

    fn restricted(&self, label: &str, relation: &RelationType, visiting: &HashSet<String>) -> RelationType {
        let node = self.node_type(label);
        let mut deeper = visiting.clone();
        deeper.insert(label.to_string());
        let mut effective = relation.clone();
        for parent in node.map(|n| n.parents.as_slice()).unwrap_or_default() {
            if visiting.contains(parent) || parent == label || self.node_type(parent).is_none() {
                continue;
            }
            let one = self.restricted(parent, relation, &deeper);
            effective = self.narrowed(&effective, Some(&one.end_labels), Some(one.min_count), one.max_count);
        }
        if let Some(own) = node.and_then(|n| n.restriction(&relation.label)) {
            effective = self.narrowed(&effective, own.end_labels.as_deref(), own.min_count, own.max_count);
        }
        effective
    }

    /// `relation` narrowed to what it and the given end labels and counts both allow.
    ///
    /// End labels narrow to the labels one side names that the other admits;
    /// where nothing both allow, the given ones stand. Counts take the higher
    /// minimum and lower maximum, which may cross; validation reports both.
    pub fn narrowed(
        &self,
        relation: &RelationType,
        end_labels: Option<&[String]>,
        min_count: Option<u64>,
        max_count: Option<u64>,
    ) -> RelationType {
        let mut ends = relation.end_labels.clone();
        if let Some(given) = end_labels.filter(|given| *given != relation.end_labels.as_slice()) {
            if relation.end_labels.is_empty() {
                ends = given.to_vec();
            } else {
                let mut both: Vec<String> = Vec::new();
                let candidates = given
                    .iter()
                    .filter(|e| relation.end_labels.iter().any(|x| self.is_a(e, x)))
                    .chain(relation.end_labels.iter().filter(|x| given.iter().any(|e| self.is_a(x, e))));
                for label in candidates {
                    if !both.contains(label) {
                        both.push(label.clone());
                    }
                }
                // Empty would read as "any label", so with nothing both allow, the narrower side stands.
                ends = if both.is_empty() { given.to_vec() } else { both };
            }
        }
        let most = match (relation.max_count, max_count) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        RelationType {
            end_labels: ends,
            min_count: relation.min_count.max(min_count.unwrap_or(0)),
            max_count: most,
            ..relation.clone()
        }
    }
}
