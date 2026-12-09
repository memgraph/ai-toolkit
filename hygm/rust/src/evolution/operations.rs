//! The operations a model changes by, and their JSON form (docs/contract.md, section 11).
//!
//! A port of hygm's `evolution/operations.py`. The JSON form is a mapping
//! with an `op` key and one key per field, in the Python dataclass's field
//! order, embedded types written as version-2 model entries. Reading is as
//! strict as reading a model file: an unknown `op` or key is refused. The
//! order fields are read and checked in follows Python's, so both report the
//! same code for a broken operation.

use serde_json::{Map, Value};

use crate::error::{ErrorCode, ModelError};
use crate::json::Json;
use crate::profiles::Level;
use crate::reader::{
    check_profile, imports_from_value, individual_from_value, node_type_from_value, ontology_from_value,
    property_from_value, provenance_from_value, relation_type_from_value, restriction_from_value, ImportResolver,
};
use crate::resolve::strings;
use crate::types::{
    check_names, identifier, Import, Individual, Names, NodeType, Ontology, Property, Provenance, RelationRestriction,
    RelationType, Settings,
};
use crate::writer::{
    imports_to_value, individual_to_value, node_type_to_value, ontology_to_value, property_to_value,
    provenance_to_value, relation_type_to_value, restriction_to_value,
};

/// Which kind of type an operation changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A node type, `"node"`.
    Node,
    /// A relation type, `"relation"`.
    Relation,
}

impl Kind {
    /// The kind as the JSON form spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Node => "node",
            Kind::Relation => "relation",
        }
    }

    fn parse(kind: &str) -> Result<Kind, ModelError> {
        match kind {
            "node" => Ok(Kind::Node),
            "relation" => Ok(Kind::Relation),
            _ => Err(ModelError::new(
                ErrorCode::InvalidFormat,
                format!("kind must be one of ('node', 'relation'), got {kind:?}"),
            )),
        }
    }

    fn role(self) -> &'static str {
        match self {
            Kind::Node => "node label",
            Kind::Relation => "relation label",
        }
    }
}

/// Where a [`Operation::SetProfile`] sets a profile: the model, or a type (or one of its properties).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileKind {
    /// The model's top level, `"model"`.
    Model,
    /// A node type, `"node"`.
    Node,
    /// A relation type, `"relation"`.
    Relation,
}

impl ProfileKind {
    /// The kind as the JSON form spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            ProfileKind::Model => "model",
            ProfileKind::Node => "node",
            ProfileKind::Relation => "relation",
        }
    }

    fn parse(kind: &str) -> Result<ProfileKind, ModelError> {
        match kind {
            "model" => Ok(ProfileKind::Model),
            "node" => Ok(ProfileKind::Node),
            "relation" => Ok(ProfileKind::Relation),
            _ => Err(ModelError::new(
                ErrorCode::InvalidFormat,
                format!("kind must be one of ('model', 'node', 'relation'), got {kind:?}"),
            )),
        }
    }
}

impl From<Kind> for ProfileKind {
    fn from(kind: Kind) -> ProfileKind {
        match kind {
            Kind::Node => ProfileKind::Node,
            Kind::Relation => ProfileKind::Relation,
        }
    }
}

/// One change to a model. [`crate::apply`] gives each its meaning.
#[derive(Debug, Clone, PartialEq)]
pub enum Operation {
    /// Declare `node_type`. Refused if its label is taken.
    AddNodeType {
        /// The type to declare.
        node_type: NodeType,
    },
    /// Drop the node type `label`. References to it are left for later operations, or validation, to settle.
    RemoveNodeType {
        /// The type to drop.
        label: String,
    },
    /// Rename node type `label` to `to`, and every parent, endpoint and profile setting naming it.
    RenameNodeType {
        /// The type to rename.
        label: String,
        /// Its new label.
        to: String,
    },
    /// Fold node type `label` into `into`: `label` is dropped and everything naming it names `into`.
    MergeNodeTypes {
        /// The type dropped.
        label: String,
        /// The type that survives, keeping its own definition.
        into: String,
    },
    /// Declare `relation_type`. Refused if its label is taken.
    AddRelationType {
        /// The type to declare.
        relation_type: RelationType,
    },
    /// Drop the relation type `label`.
    RemoveRelationType {
        /// The type to drop.
        label: String,
    },
    /// Rename relation type `label` to `to`.
    RenameRelationType {
        /// The type to rename.
        label: String,
        /// Its new label.
        to: String,
    },
    /// Fold relation type `label` into `into`, whose endpoints become the union of both.
    MergeRelationTypes {
        /// The type dropped.
        label: String,
        /// The type that survives.
        into: String,
    },
    /// Declare `property` on the `kind` type `label`. Refused if the type already declares its name.
    AddProperty {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The property to declare.
        property: Property,
    },
    /// Drop property `name` from the `kind` type `label`. A key naming it is left for validation.
    RemoveProperty {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The property to drop.
        name: String,
    },
    /// Rename property `name` of the `kind` type `label` to `to`; on a node type, in its descendants too.
    RenameProperty {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The property to rename.
        name: String,
        /// Its new name.
        to: String,
    },
    /// Replace the declaration of `property.name` on the `kind` type `label`, in place.
    SetProperty {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The whole new declaration.
        property: Property,
    },
    /// Set the description of the `kind` type `label`.
    SetDescription {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The new description.
        description: String,
    },
    /// Set, or with None clear, the IRI of the `kind` type `label`.
    SetIri {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The new IRI.
        iri: Option<String>,
    },
    /// Set the supertypes of node type `label`.
    SetParents {
        /// The node type.
        label: String,
        /// Its new parents.
        parents: Vec<String>,
    },
    /// Set the key of node type `label`; empty clears it.
    SetKey {
        /// The node type.
        label: String,
        /// Its new key.
        key: Vec<String>,
    },
    /// Set the labels relation type `label` may start and end at; empty means any declared label.
    SetEndpoints {
        /// The relation type.
        label: String,
        /// Where it may start.
        start_labels: Vec<String>,
        /// Where it may end.
        end_labels: Vec<String>,
    },
    /// Set one profile's settings, or with `settings` None remove the profile, at one place in the model.
    ///
    /// `kind` Model is the top level; Node or Relation is the type `label`,
    /// or with `property_name` that type's property.
    SetProfile {
        /// The profile's name.
        profile: String,
        /// Its settings; None removes it.
        settings: Option<Settings>,
        /// The model, or the kind of type.
        kind: ProfileKind,
        /// The type, unless `kind` is Model.
        label: Option<String>,
        /// The type's property, to set the profile there.
        property_name: Option<String>,
    },
    /// Put the node types in `labels` order; `labels` must name each declared type once.
    OrderNodeTypes {
        /// The new order.
        labels: Vec<String>,
    },
    /// Put the relation types in `labels` order; `labels` must name each declared type once.
    OrderRelationTypes {
        /// The new order.
        labels: Vec<String>,
    },
    /// Put the properties the `kind` type `label` declares in `names` order; each must be named once.
    OrderProperties {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// The new order.
        names: Vec<String>,
    },
    /// Set, or with None clear, the model's `ontology` block (4.11).
    SetOntology {
        /// The new block.
        ontology: Option<Ontology>,
    },
    /// Set the models this one builds on (4.12). Only the record changes; see [`crate::apply`].
    SetImports {
        /// The new imports, each with its model.
        imports: Vec<Import>,
    },
    /// Set whether node type `label` is abstract (4.13).
    SetAbstract {
        /// The node type.
        label: String,
        /// Whether it is abstract.
        r#abstract: bool,
    },
    /// Set the types node type `label` is declared disjoint with (4.13).
    SetDisjointWith {
        /// The node type.
        label: String,
        /// The types it is disjoint with.
        disjoint_with: Vec<String>,
    },
    /// Set the synonyms of the `kind` type `label` (4.13).
    SetSynonyms {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// Its new synonyms.
        synonyms: Vec<String>,
    },
    /// Set the former labels of the `kind` type `label` (4.19); removing one frees the name for reuse.
    SetAliases {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// Its former labels, oldest first.
        aliases: Vec<String>,
    },
    /// Set, or with None clear, where the `kind` type `label` came from (4.19).
    ///
    /// A consumer that knows a person confirmed or changed the type sets
    /// `reviewed`; operations don't know who applies them.
    SetProvenance {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// Where it came from; None for a Modeler.
        provenance: Option<Provenance>,
    },
    /// Set the display names, by language tag, of the `kind` type `label` (4.13).
    SetNames {
        /// Node or relation type.
        kind: Kind,
        /// The type.
        label: String,
        /// Its new names.
        names: Names,
    },
    /// Set how node type `label` narrows the relations it starts (4.16).
    SetRelationRestrictions {
        /// The node type.
        label: String,
        /// Its new restrictions.
        relation_restrictions: Vec<RelationRestriction>,
    },
    /// Set how many relationships of type `label` a start node has (4.16); `max_count` None is no limit.
    SetRelationCounts {
        /// The relation type.
        label: String,
        /// The fewest.
        min_count: u64,
        /// The most.
        max_count: Option<u64>,
    },
    /// Set, or with None clear, the relation type `label` is the inverse of (4.16).
    SetInverse {
        /// The relation type.
        label: String,
        /// Its inverse.
        inverse_of: Option<String>,
    },
    /// Set whether relation type `label` is symmetric (4.16).
    SetSymmetric {
        /// The relation type.
        label: String,
        /// Whether it is symmetric.
        symmetric: bool,
    },
    /// Add `individual` (4.17). Refused if its id is taken.
    AddIndividual {
        /// The individual to add.
        individual: Individual,
    },
    /// Drop the individual `id`. Relations naming it are left for validation.
    RemoveIndividual {
        /// The individual to drop.
        id: String,
    },
    /// Replace the individual with `individual.id`, in place.
    SetIndividual {
        /// The whole new individual.
        individual: Individual,
    },
    /// Put the individuals in `ids` order; `ids` must name each individual once.
    OrderIndividuals {
        /// The new order.
        ids: Vec<String>,
    },
}

/// An operation's name: the JSON form's `op`, parsed once, so every lookup by name is an exhaustive match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpName {
    AddNodeType,
    RemoveNodeType,
    RenameNodeType,
    MergeNodeTypes,
    AddRelationType,
    RemoveRelationType,
    RenameRelationType,
    MergeRelationTypes,
    AddProperty,
    RemoveProperty,
    RenameProperty,
    SetProperty,
    SetDescription,
    SetIri,
    SetParents,
    SetKey,
    SetEndpoints,
    SetProfile,
    OrderNodeTypes,
    OrderRelationTypes,
    OrderProperties,
    SetOntology,
    SetImports,
    SetAbstract,
    SetDisjointWith,
    SetSynonyms,
    SetAliases,
    SetProvenance,
    SetNames,
    SetRelationRestrictions,
    SetRelationCounts,
    SetInverse,
    SetSymmetric,
    AddIndividual,
    RemoveIndividual,
    SetIndividual,
    OrderIndividuals,
}

impl OpName {
    /// Every operation, in the contract's order.
    pub const ALL: [OpName; 37] = [
        OpName::AddNodeType,
        OpName::RemoveNodeType,
        OpName::RenameNodeType,
        OpName::MergeNodeTypes,
        OpName::AddRelationType,
        OpName::RemoveRelationType,
        OpName::RenameRelationType,
        OpName::MergeRelationTypes,
        OpName::AddProperty,
        OpName::RemoveProperty,
        OpName::RenameProperty,
        OpName::SetProperty,
        OpName::SetDescription,
        OpName::SetIri,
        OpName::SetParents,
        OpName::SetKey,
        OpName::SetEndpoints,
        OpName::SetProfile,
        OpName::OrderNodeTypes,
        OpName::OrderRelationTypes,
        OpName::OrderProperties,
        OpName::SetOntology,
        OpName::SetImports,
        OpName::SetAbstract,
        OpName::SetDisjointWith,
        OpName::SetSynonyms,
        OpName::SetAliases,
        OpName::SetProvenance,
        OpName::SetNames,
        OpName::SetRelationRestrictions,
        OpName::SetRelationCounts,
        OpName::SetInverse,
        OpName::SetSymmetric,
        OpName::AddIndividual,
        OpName::RemoveIndividual,
        OpName::SetIndividual,
        OpName::OrderIndividuals,
    ];

    /// The name as the JSON form's `op` gives it.
    pub const fn as_str(self) -> &'static str {
        match self {
            OpName::AddNodeType => "add_node_type",
            OpName::RemoveNodeType => "remove_node_type",
            OpName::RenameNodeType => "rename_node_type",
            OpName::MergeNodeTypes => "merge_node_types",
            OpName::AddRelationType => "add_relation_type",
            OpName::RemoveRelationType => "remove_relation_type",
            OpName::RenameRelationType => "rename_relation_type",
            OpName::MergeRelationTypes => "merge_relation_types",
            OpName::AddProperty => "add_property",
            OpName::RemoveProperty => "remove_property",
            OpName::RenameProperty => "rename_property",
            OpName::SetProperty => "set_property",
            OpName::SetDescription => "set_description",
            OpName::SetIri => "set_iri",
            OpName::SetParents => "set_parents",
            OpName::SetKey => "set_key",
            OpName::SetEndpoints => "set_endpoints",
            OpName::SetProfile => "set_profile",
            OpName::OrderNodeTypes => "order_node_types",
            OpName::OrderRelationTypes => "order_relation_types",
            OpName::OrderProperties => "order_properties",
            OpName::SetOntology => "set_ontology",
            OpName::SetImports => "set_imports",
            OpName::SetAbstract => "set_abstract",
            OpName::SetDisjointWith => "set_disjoint_with",
            OpName::SetSynonyms => "set_synonyms",
            OpName::SetAliases => "set_aliases",
            OpName::SetProvenance => "set_provenance",
            OpName::SetNames => "set_names",
            OpName::SetRelationRestrictions => "set_relation_restrictions",
            OpName::SetRelationCounts => "set_relation_counts",
            OpName::SetInverse => "set_inverse",
            OpName::SetSymmetric => "set_symmetric",
            OpName::AddIndividual => "add_individual",
            OpName::RemoveIndividual => "remove_individual",
            OpName::SetIndividual => "set_individual",
            OpName::OrderIndividuals => "order_individuals",
        }
    }

    /// The operation an `op` names, or None for one hygm doesn't define.
    pub fn parse(op: &str) -> Option<OpName> {
        Self::ALL.into_iter().find(|name| name.as_str() == op)
    }

    /// The operation's fields in the JSON form, in order; a field after `|` has a default and may be left out.
    fn fields(self) -> &'static [&'static str] {
        match self {
            OpName::AddNodeType => &["node_type"],
            OpName::RemoveNodeType | OpName::RemoveRelationType => &["label"],
            OpName::RenameNodeType | OpName::RenameRelationType => &["label", "to"],
            OpName::MergeNodeTypes | OpName::MergeRelationTypes => &["label", "into"],
            OpName::AddRelationType => &["relation_type"],
            OpName::AddProperty | OpName::SetProperty => &["kind", "label", "property"],
            OpName::RemoveProperty => &["kind", "label", "name"],
            OpName::RenameProperty => &["kind", "label", "name", "to"],
            OpName::SetDescription => &["kind", "label", "description"],
            OpName::SetIri => &["kind", "label", "iri"],
            OpName::SetParents => &["label", "parents"],
            OpName::SetKey => &["label", "key"],
            OpName::SetEndpoints => &["label", "start_labels", "end_labels"],
            OpName::SetProfile => &["profile", "settings", "|kind", "|label", "|property_name"],
            OpName::OrderNodeTypes | OpName::OrderRelationTypes => &["labels"],
            OpName::OrderProperties => &["kind", "label", "names"],
            OpName::SetOntology => &["ontology"],
            OpName::SetImports => &["imports"],
            OpName::SetAbstract => &["label", "abstract"],
            OpName::SetDisjointWith => &["label", "disjoint_with"],
            OpName::SetSynonyms => &["kind", "label", "synonyms"],
            OpName::SetAliases => &["kind", "label", "aliases"],
            OpName::SetProvenance => &["kind", "label", "provenance"],
            OpName::SetNames => &["kind", "label", "names"],
            OpName::SetRelationRestrictions => &["label", "relation_restrictions"],
            OpName::SetRelationCounts => &["label", "min_count", "max_count"],
            OpName::SetInverse => &["label", "inverse_of"],
            OpName::SetSymmetric => &["label", "symmetric"],
            OpName::AddIndividual | OpName::SetIndividual => &["individual"],
            OpName::RemoveIndividual => &["id"],
            OpName::OrderIndividuals => &["ids"],
        }
    }
}

impl Operation {
    /// The operation's name.
    pub fn name(&self) -> OpName {
        match self {
            Operation::AddNodeType { .. } => OpName::AddNodeType,
            Operation::RemoveNodeType { .. } => OpName::RemoveNodeType,
            Operation::RenameNodeType { .. } => OpName::RenameNodeType,
            Operation::MergeNodeTypes { .. } => OpName::MergeNodeTypes,
            Operation::AddRelationType { .. } => OpName::AddRelationType,
            Operation::RemoveRelationType { .. } => OpName::RemoveRelationType,
            Operation::RenameRelationType { .. } => OpName::RenameRelationType,
            Operation::MergeRelationTypes { .. } => OpName::MergeRelationTypes,
            Operation::AddProperty { .. } => OpName::AddProperty,
            Operation::RemoveProperty { .. } => OpName::RemoveProperty,
            Operation::RenameProperty { .. } => OpName::RenameProperty,
            Operation::SetProperty { .. } => OpName::SetProperty,
            Operation::SetDescription { .. } => OpName::SetDescription,
            Operation::SetIri { .. } => OpName::SetIri,
            Operation::SetParents { .. } => OpName::SetParents,
            Operation::SetKey { .. } => OpName::SetKey,
            Operation::SetEndpoints { .. } => OpName::SetEndpoints,
            Operation::SetProfile { .. } => OpName::SetProfile,
            Operation::OrderNodeTypes { .. } => OpName::OrderNodeTypes,
            Operation::OrderRelationTypes { .. } => OpName::OrderRelationTypes,
            Operation::OrderProperties { .. } => OpName::OrderProperties,
            Operation::SetOntology { .. } => OpName::SetOntology,
            Operation::SetImports { .. } => OpName::SetImports,
            Operation::SetAbstract { .. } => OpName::SetAbstract,
            Operation::SetDisjointWith { .. } => OpName::SetDisjointWith,
            Operation::SetSynonyms { .. } => OpName::SetSynonyms,
            Operation::SetAliases { .. } => OpName::SetAliases,
            Operation::SetProvenance { .. } => OpName::SetProvenance,
            Operation::SetNames { .. } => OpName::SetNames,
            Operation::SetRelationRestrictions { .. } => OpName::SetRelationRestrictions,
            Operation::SetRelationCounts { .. } => OpName::SetRelationCounts,
            Operation::SetInverse { .. } => OpName::SetInverse,
            Operation::SetSymmetric { .. } => OpName::SetSymmetric,
            Operation::AddIndividual { .. } => OpName::AddIndividual,
            Operation::RemoveIndividual { .. } => OpName::RemoveIndividual,
            Operation::SetIndividual { .. } => OpName::SetIndividual,
            Operation::OrderIndividuals { .. } => OpName::OrderIndividuals,
        }
    }

    /// The operation's `op`, as the JSON form names it.
    pub fn op(&self) -> &'static str {
        self.name().as_str()
    }

    /// The checks hygm's operation types make when built: identifiers, kinds, counts, a profile's settings.
    ///
    /// [`operation_from_value`] and [`crate::apply`] run them, so an operation
    /// built in code gets the same answer as one read from JSON.
    ///
    /// # Errors
    /// `invalid_identifier`, `invalid_format`, `count_conflict`, or a profile's
    /// `unknown_profile`, `unknown_key` or `invalid_profile_value`.
    pub fn check(&self) -> Result<(), ModelError> {
        match self {
            Operation::AddNodeType { .. }
            | Operation::AddRelationType { .. }
            | Operation::OrderNodeTypes { .. }
            | Operation::OrderRelationTypes { .. }
            | Operation::SetOntology { .. }
            | Operation::SetImports { .. }
            | Operation::AddIndividual { .. }
            | Operation::SetIndividual { .. }
            | Operation::OrderIndividuals { .. } => Ok(()),
            Operation::RemoveNodeType { label }
            | Operation::SetParents { label, .. }
            | Operation::SetKey { label, .. }
            | Operation::SetAbstract { label, .. }
            | Operation::SetDisjointWith { label, .. }
            | Operation::SetRelationRestrictions { label, .. } => identifier(label, "node label"),
            Operation::RenameNodeType { label, to: other } | Operation::MergeNodeTypes { label, into: other } => {
                identifier(label, "node label")?;
                identifier(other, "node label")
            }
            Operation::RemoveRelationType { label }
            | Operation::SetEndpoints { label, .. }
            | Operation::SetSymmetric { label, .. } => identifier(label, "relation type"),
            Operation::RenameRelationType { label, to: other }
            | Operation::MergeRelationTypes { label, into: other } => {
                identifier(label, "relation type")?;
                identifier(other, "relation type")
            }
            Operation::AddProperty { kind, label, .. }
            | Operation::SetProperty { kind, label, .. }
            | Operation::SetDescription { kind, label, .. }
            | Operation::SetIri { kind, label, .. }
            | Operation::OrderProperties { kind, label, .. }
            | Operation::SetSynonyms { kind, label, .. }
            | Operation::SetProvenance { kind, label, .. } => identifier(label, kind.role()),
            Operation::SetAliases { kind, label, aliases } => {
                identifier(label, kind.role())?;
                aliases.iter().try_for_each(|alias| identifier(alias, "alias"))
            }
            Operation::RemoveProperty { kind, label, name } => {
                identifier(label, kind.role())?;
                identifier(name, "property name")
            }
            Operation::RenameProperty { kind, label, name, to } => {
                identifier(label, kind.role())?;
                identifier(name, "property name")?;
                identifier(to, "property name")
            }
            Operation::SetNames { kind, label, names } => {
                identifier(label, kind.role())?;
                check_names(names, "Operation set_names")
            }
            Operation::SetProfile { profile, settings, kind, label, property_name } => {
                check_profile_place(*kind, label.as_deref(), property_name.as_deref())?;
                let level = match (kind, property_name) {
                    (_, Some(_)) => Level::Property,
                    (ProfileKind::Model, None) => Level::Model,
                    (ProfileKind::Node, None) => Level::Node,
                    (ProfileKind::Relation, None) => Level::Relation,
                };
                check_profile(profile, settings.as_ref(), level, "Operation set_profile")
            }
            Operation::SetRelationCounts { label, min_count, max_count } => {
                identifier(label, "relation type")?;
                match max_count {
                    Some(most) if min_count > most => Err(ModelError::new(
                        ErrorCode::CountConflict,
                        format!("Operation set_relation_counts: min_count {min_count} is above max_count {most}"),
                    )),
                    _ => Ok(()),
                }
            }
            Operation::SetInverse { label, inverse_of } => {
                identifier(label, "relation type")?;
                inverse_of.as_deref().map_or(Ok(()), |inverse| identifier(inverse, "relation type"))
            }
            Operation::RemoveIndividual { id } => identifier(id, "individual id"),
        }
    }
}

fn check_profile_place(kind: ProfileKind, label: Option<&str>, property_name: Option<&str>) -> Result<(), ModelError> {
    match (kind, label) {
        (ProfileKind::Model, _) if label.is_some() || property_name.is_some() => {
            return Err(ModelError::new(
                ErrorCode::InvalidFormat,
                "set_profile: a model-level profile takes no label or property",
            ))
        }
        (ProfileKind::Model, _) => {}
        (_, None) => {
            return Err(ModelError::new(
                ErrorCode::InvalidFormat,
                format!("set_profile: a {}-level profile needs a label", kind.as_str()),
            ))
        }
        (_, Some(label)) => identifier(label, &format!("{} label", kind.as_str()))?,
    }
    property_name.map_or(Ok(()), |name| identifier(name, "property name"))
}

/// `operation` as the JSON-safe value [`operation_from_value`] reads back.
///
/// Every field is written, in the order hygm's dataclass declares them,
/// except `set_profile`'s `label` and `property_name` when None. Imports are
/// written as their paths, as in a model file.
pub fn operation_to_value(operation: &Operation) -> Value {
    let mut out = Map::new();
    out.insert("op".into(), operation.op().into());
    let mut put = |key: &str, value: Value| {
        out.insert(key.into(), value);
    };
    let text = |s: &str| Value::from(s);
    let optional = |s: &Option<String>| s.as_deref().map_or(Value::Null, Value::from);
    match operation {
        Operation::AddNodeType { node_type } => put("node_type", node_type_to_value(node_type)),
        Operation::RemoveNodeType { label } | Operation::RemoveRelationType { label } => put("label", text(label)),
        Operation::RenameNodeType { label, to } | Operation::RenameRelationType { label, to } => {
            put("label", text(label));
            put("to", text(to));
        }
        Operation::MergeNodeTypes { label, into } | Operation::MergeRelationTypes { label, into } => {
            put("label", text(label));
            put("into", text(into));
        }
        Operation::AddRelationType { relation_type } => put("relation_type", relation_type_to_value(relation_type)),
        Operation::AddProperty { kind, label, property } | Operation::SetProperty { kind, label, property } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("property", property_to_value(property));
        }
        Operation::RemoveProperty { kind, label, name } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("name", text(name));
        }
        Operation::RenameProperty { kind, label, name, to } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("name", text(name));
            put("to", text(to));
        }
        Operation::SetDescription { kind, label, description } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("description", text(description));
        }
        Operation::SetIri { kind, label, iri } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("iri", optional(iri));
        }
        Operation::SetParents { label, parents } => {
            put("label", text(label));
            put("parents", strings(parents));
        }
        Operation::SetKey { label, key } => {
            put("label", text(label));
            put("key", strings(key));
        }
        Operation::SetEndpoints { label, start_labels, end_labels } => {
            put("label", text(label));
            put("start_labels", strings(start_labels));
            put("end_labels", strings(end_labels));
        }
        Operation::SetProfile { profile, settings, kind, label, property_name } => {
            put("profile", text(profile));
            put("settings", settings.as_ref().map_or(Value::Null, settings_value));
            put("kind", text(kind.as_str()));
            if let Some(label) = label {
                put("label", text(label));
            }
            if let Some(name) = property_name {
                put("property_name", text(name));
            }
        }
        Operation::OrderNodeTypes { labels } | Operation::OrderRelationTypes { labels } => {
            put("labels", strings(labels))
        }
        Operation::OrderProperties { kind, label, names } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("names", strings(names));
        }
        Operation::SetOntology { ontology } => {
            put("ontology", ontology.as_ref().map_or(Value::Null, ontology_to_value))
        }
        Operation::SetImports { imports } => put("imports", imports_to_value(imports)),
        Operation::SetAbstract { label, r#abstract } => {
            put("label", text(label));
            put("abstract", Value::Bool(*r#abstract));
        }
        Operation::SetDisjointWith { label, disjoint_with } => {
            put("label", text(label));
            put("disjoint_with", strings(disjoint_with));
        }
        Operation::SetSynonyms { kind, label, synonyms } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("synonyms", strings(synonyms));
        }
        Operation::SetAliases { kind, label, aliases } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("aliases", strings(aliases));
        }
        Operation::SetProvenance { kind, label, provenance } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("provenance", provenance.as_ref().map_or(Value::Null, provenance_to_value));
        }
        Operation::SetNames { kind, label, names } => {
            put("kind", text(kind.as_str()));
            put("label", text(label));
            put("names", names.iter().map(|(tag, name)| (tag.clone(), Value::from(name.as_str()))).collect());
        }
        Operation::SetRelationRestrictions { label, relation_restrictions } => {
            put("label", text(label));
            put("relation_restrictions", relation_restrictions.iter().map(restriction_to_value).collect());
        }
        Operation::SetRelationCounts { label, min_count, max_count } => {
            put("label", text(label));
            put("min_count", Value::from(*min_count));
            put("max_count", max_count.map_or(Value::Null, Value::from));
        }
        Operation::SetInverse { label, inverse_of } => {
            put("label", text(label));
            put("inverse_of", optional(inverse_of));
        }
        Operation::SetSymmetric { label, symmetric } => {
            put("label", text(label));
            put("symmetric", Value::Bool(*symmetric));
        }
        Operation::AddIndividual { individual } | Operation::SetIndividual { individual } => {
            put("individual", individual_to_value(individual))
        }
        Operation::RemoveIndividual { id } => put("id", text(id)),
        Operation::OrderIndividuals { ids } => put("ids", strings(ids)),
    }
    Value::Object(out)
}

fn settings_value(settings: &Settings) -> Value {
    Value::Object(settings.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect())
}

/// An operation from its JSON form.
///
/// `source` names what it was read from, for messages. `resolver` resolves
/// each path of a `set_imports` operation to its model, as a model file
/// reader's does (4.12).
///
/// # Errors
/// `invalid_format` for a missing key or a value of the wrong JSON type,
/// `unknown_operation` for an `op` hygm doesn't define, `unknown_key` for a
/// key the operation doesn't define, `unknown_model` for imports and no
/// resolver, the code of an embedded type, property, restriction,
/// individual, ontology block or profile that breaks the format, or what
/// [`Operation::check`] refuses.
pub fn operation_from_value(
    raw: &Value,
    source: &str,
    resolver: Option<&mut dyn ImportResolver>,
) -> Result<Operation, ModelError> {
    let at = format!("Operation {source}");
    let raw = match raw {
        Value::Object(raw) if raw.get("op").is_some_and(Value::is_string) => raw,
        _ => {
            return Err(ModelError::new(ErrorCode::InvalidFormat, format!("{at} must be a mapping with a string 'op'")))
        }
    };
    let op = raw["op"].as_str().unwrap_or_default();
    let Some(name) = OpName::parse(op) else {
        let known: Vec<&str> = OpName::ALL.iter().map(|n| n.as_str()).collect();
        return Err(ModelError::new(ErrorCode::UnknownOperation, format!("{at}: unknown op {op:?}; known: {known:?}")));
    };
    let known: Vec<&str> = name.fields().iter().map(|f| f.trim_start_matches('|')).collect();
    let mut unknown: Vec<&String> = raw.keys().filter(|k| *k != "op" && !known.contains(&k.as_str())).collect();
    unknown.sort();
    if let Some(key) = unknown.first() {
        return Err(ModelError::new(ErrorCode::UnknownKey, format!("{at}: {op} has unknown key {key:?}")));
    }
    for field in name.fields().iter().filter(|f| !f.starts_with('|')) {
        if !raw.contains_key(*field) {
            return Err(ModelError::new(ErrorCode::InvalidFormat, format!("{at}: {op} needs {field:?}")));
        }
    }
    let read = Fields { raw, at: &at };
    let operation = read_operation(name, &read, resolver).map_err(|e| e.prefixed(&format!("{at}:")))?;
    operation.check().map_err(|e| e.prefixed(&format!("{at}:")))?;
    Ok(operation)
}

/// Each field read as its type, in field order; construction checks come after, as in hygm.
fn read_operation(
    name: OpName,
    read: &Fields<'_>,
    resolver: Option<&mut dyn ImportResolver>,
) -> Result<Operation, ModelError> {
    Ok(match name {
        OpName::AddNodeType => Operation::AddNodeType {
            node_type: node_type_from_value(read.value("node_type"), &read.embedded("node_type"))?,
        },
        OpName::RemoveNodeType => Operation::RemoveNodeType { label: read.string("label")? },
        OpName::RenameNodeType => Operation::RenameNodeType { label: read.string("label")?, to: read.string("to")? },
        OpName::MergeNodeTypes => {
            Operation::MergeNodeTypes { label: read.string("label")?, into: read.string("into")? }
        }
        OpName::AddRelationType => Operation::AddRelationType {
            relation_type: relation_type_from_value(read.value("relation_type"), &read.embedded("relation_type"))?,
        },
        OpName::RemoveRelationType => Operation::RemoveRelationType { label: read.string("label")? },
        OpName::RenameRelationType => {
            Operation::RenameRelationType { label: read.string("label")?, to: read.string("to")? }
        }
        OpName::MergeRelationTypes => {
            Operation::MergeRelationTypes { label: read.string("label")?, into: read.string("into")? }
        }
        OpName::AddProperty | OpName::SetProperty => {
            let (kind, label) = (read.string("kind")?, read.string("label")?);
            let property = property_from_value(read.value("property"), &read.embedded("property"))?;
            let kind = Kind::parse(&kind)?;
            if name == OpName::AddProperty {
                Operation::AddProperty { kind, label, property }
            } else {
                Operation::SetProperty { kind, label, property }
            }
        }
        OpName::RemoveProperty => {
            let (kind, label, name) = (read.string("kind")?, read.string("label")?, read.string("name")?);
            Operation::RemoveProperty { kind: Kind::parse(&kind)?, label, name }
        }
        OpName::RenameProperty => {
            let (kind, label) = (read.string("kind")?, read.string("label")?);
            let (name, to) = (read.string("name")?, read.string("to")?);
            Operation::RenameProperty { kind: Kind::parse(&kind)?, label, name, to }
        }
        OpName::SetDescription => {
            let (kind, label, description) = (read.string("kind")?, read.string("label")?, read.string("description")?);
            Operation::SetDescription { kind: Kind::parse(&kind)?, label, description }
        }
        OpName::SetIri => {
            let (kind, label, iri) = (read.string("kind")?, read.string("label")?, read.optional_string("iri")?);
            Operation::SetIri { kind: Kind::parse(&kind)?, label, iri }
        }
        OpName::SetParents => Operation::SetParents { label: read.string("label")?, parents: read.strings("parents")? },
        OpName::SetKey => Operation::SetKey { label: read.string("label")?, key: read.strings("key")? },
        OpName::SetEndpoints => Operation::SetEndpoints {
            label: read.string("label")?,
            start_labels: read.strings("start_labels")?,
            end_labels: read.strings("end_labels")?,
        },
        OpName::SetProfile => {
            let profile = read.string("profile")?;
            let settings = match read.value("settings") {
                Value::Null => None,
                _ => Some(read.mapping("settings")?.iter().map(|(k, v)| (k.clone(), Json(v.clone()))).collect()),
            };
            let kind = if read.has("kind") { read.string("kind")? } else { "model".to_string() };
            let label = if read.has("label") { read.optional_string("label")? } else { None };
            let property_name = if read.has("property_name") { read.optional_string("property_name")? } else { None };
            Operation::SetProfile { profile, settings, kind: ProfileKind::parse(&kind)?, label, property_name }
        }
        OpName::OrderNodeTypes => Operation::OrderNodeTypes { labels: read.strings("labels")? },
        OpName::OrderRelationTypes => Operation::OrderRelationTypes { labels: read.strings("labels")? },
        OpName::OrderProperties => {
            let (kind, label, names) = (read.string("kind")?, read.string("label")?, read.strings("names")?);
            Operation::OrderProperties { kind: Kind::parse(&kind)?, label, names }
        }
        OpName::SetOntology => Operation::SetOntology {
            ontology: match read.value("ontology") {
                Value::Null => None,
                value => Some(ontology_from_value(value, &read.embedded("ontology"))?),
            },
        },
        OpName::SetImports => {
            Operation::SetImports { imports: imports_from_value(read.value("imports"), read.at, resolver)? }
        }
        OpName::SetAbstract => {
            Operation::SetAbstract { label: read.string("label")?, r#abstract: read.boolean("abstract")? }
        }
        OpName::SetDisjointWith => {
            Operation::SetDisjointWith { label: read.string("label")?, disjoint_with: read.strings("disjoint_with")? }
        }
        OpName::SetSynonyms => {
            let (kind, label, synonyms) = (read.string("kind")?, read.string("label")?, read.strings("synonyms")?);
            Operation::SetSynonyms { kind: Kind::parse(&kind)?, label, synonyms }
        }
        OpName::SetAliases => {
            let (kind, label, aliases) = (read.string("kind")?, read.string("label")?, read.strings("aliases")?);
            Operation::SetAliases { kind: Kind::parse(&kind)?, label, aliases }
        }
        OpName::SetProvenance => {
            let (kind, label) = (read.string("kind")?, read.string("label")?);
            let provenance = match read.value("provenance") {
                Value::Null => None,
                value => Some(provenance_from_value(value, &read.embedded("provenance"))?),
            };
            Operation::SetProvenance { kind: Kind::parse(&kind)?, label, provenance }
        }
        OpName::SetNames => {
            let (kind, label, names) = (read.string("kind")?, read.string("label")?, read.mapping("names")?);
            let kind = Kind::parse(&kind)?;
            // hygm checks the label before the names' shape.
            identifier(&label, kind.role())?;
            let names = names
                .iter()
                .map(|(tag, name)| {
                    name.as_str().map(|n| (tag.clone(), n.to_string())).ok_or_else(|| {
                        ModelError::new(
                            ErrorCode::InvalidFormat,
                            format!("names must map BCP 47 language tags to strings, got {tag:?}: {name}"),
                        )
                    })
                })
                .collect::<Result<Names, _>>()?;
            Operation::SetNames { kind, label, names }
        }
        OpName::SetRelationRestrictions => {
            let label = read.string("label")?;
            let Value::Array(items) = read.value("relation_restrictions") else {
                return Err(read.wrong("relation_restrictions", "a list"));
            };
            let relation_restrictions = items
                .iter()
                .enumerate()
                .map(|(i, item)| restriction_from_value(item, &format!("{} relation_restrictions[{i}]", read.at)))
                .collect::<Result<_, _>>()?;
            Operation::SetRelationRestrictions { label, relation_restrictions }
        }
        OpName::SetRelationCounts => {
            let label = read.string("label")?;
            let (min_count, max_count) = (read.integer("min_count")?, read.optional_integer("max_count")?);
            // hygm checks the label before the counts' signs.
            identifier(&label, "relation type")?;
            Operation::SetRelationCounts {
                label,
                min_count: whole("min_count", min_count)?,
                max_count: max_count.map(|most| whole("max_count", most)).transpose()?,
            }
        }
        OpName::SetInverse => {
            Operation::SetInverse { label: read.string("label")?, inverse_of: read.optional_string("inverse_of")? }
        }
        OpName::SetSymmetric => {
            Operation::SetSymmetric { label: read.string("label")?, symmetric: read.boolean("symmetric")? }
        }
        OpName::AddIndividual => Operation::AddIndividual {
            individual: individual_from_value(read.value("individual"), &read.embedded("individual"))?,
        },
        OpName::RemoveIndividual => Operation::RemoveIndividual { id: read.string("id")? },
        OpName::SetIndividual => Operation::SetIndividual {
            individual: individual_from_value(read.value("individual"), &read.embedded("individual"))?,
        },
        OpName::OrderIndividuals => Operation::OrderIndividuals { ids: read.strings("ids")? },
    })
}

/// A count that must not be negative.
fn whole(key: &str, count: i128) -> Result<u64, ModelError> {
    u64::try_from(count)
        .map_err(|_| ModelError::new(ErrorCode::InvalidFormat, format!("{key} must be a whole number, got {count}")))
}

/// One operation's fields, each read as its JSON type.
struct Fields<'a> {
    raw: &'a Map<String, Value>,
    at: &'a str,
}

impl Fields<'_> {
    fn has(&self, key: &str) -> bool {
        self.raw.contains_key(key)
    }

    fn value(&self, key: &str) -> &Value {
        self.raw.get(key).unwrap_or(&Value::Null)
    }

    fn embedded(&self, key: &str) -> String {
        format!("{} {key}", self.at)
    }

    fn wrong(&self, key: &str, what: &str) -> ModelError {
        ModelError::new(ErrorCode::InvalidFormat, format!("{key} must be {what}"))
    }

    fn string(&self, key: &str) -> Result<String, ModelError> {
        self.value(key).as_str().map(str::to_string).ok_or_else(|| self.wrong(key, "a string"))
    }

    fn optional_string(&self, key: &str) -> Result<Option<String>, ModelError> {
        match self.value(key) {
            Value::Null => Ok(None),
            _ => self.string(key).map(Some),
        }
    }

    fn strings(&self, key: &str) -> Result<Vec<String>, ModelError> {
        self.value(key)
            .as_array()
            .and_then(|items| items.iter().map(|v| v.as_str().map(str::to_string)).collect())
            .ok_or_else(|| self.wrong(key, "a list of strings"))
    }

    fn boolean(&self, key: &str) -> Result<bool, ModelError> {
        self.value(key).as_bool().ok_or_else(|| self.wrong(key, "true or false"))
    }

    fn integer(&self, key: &str) -> Result<i128, ModelError> {
        let Value::Number(n) = self.value(key) else { return Err(self.wrong(key, "a whole number")) };
        n.as_u64()
            .map(i128::from)
            .or_else(|| n.as_i64().map(i128::from))
            .ok_or_else(|| self.wrong(key, "a whole number"))
    }

    fn optional_integer(&self, key: &str) -> Result<Option<i128>, ModelError> {
        match self.value(key) {
            Value::Null => Ok(None),
            _ => self.integer(key).map(Some),
        }
    }

    fn mapping(&self, key: &str) -> Result<&Map<String, Value>, ModelError> {
        self.value(key).as_object().ok_or_else(|| self.wrong(key, "a mapping"))
    }
}
