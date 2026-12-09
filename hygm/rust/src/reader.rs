//! The model file: reading format versions 1 and 2 (docs/contract.md, section 4).
//!
//! Version 1 is every model written before the contract: `entity_types`, a
//! node-level `identity`, no `version` key. A reader refuses any key the
//! version doesn't define, so a typo is an error rather than silently dropped
//! meaning. This is a port of hygm's `format.py` reader; the order it checks
//! things in follows it, so both report the same code for a broken file.

use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::error::{ErrorCode, ModelError};
use crate::json::Json;
use crate::profiles::{self, Level};
use crate::types::{
    Conventions, Import, Individual, Model, Names, NodeType, Ontology, Profiles, Property, PropertyType, Provenance,
    RelationRestriction, RelationType, Settings,
};
use crate::validation::validate_model;

/// The model format versions this reader knows.
pub const VERSIONS: [u64; 2] = [1, 2];

/// Resolves one `imports` path, as the importing file wrote it, to the imported
/// model with its own imports resolved (docs/contract.md, 4.12).
pub trait ImportResolver {
    /// The model `path` names.
    ///
    /// # Errors
    /// `unknown_model` when it can't be read, `import_cycle` for a cycle, or
    /// the imported model's own codes when it is invalid.
    fn resolve(&mut self, path: &str) -> Result<Arc<Model>, ModelError>;
}

impl<F: FnMut(&str) -> Result<Arc<Model>, ModelError>> ImportResolver for F {
    fn resolve(&mut self, path: &str) -> Result<Arc<Model>, ModelError> {
        self(path)
    }
}

/// A model from the value a model file holds, in either format version, validated.
///
/// `source` names where it came from, for messages (`file shop.yaml`).
/// Without a `resolver`, a model with imports is refused (`unknown_model`):
/// given a model as data, there is nothing to resolve its paths against. A
/// version-1 file implies no profiles beyond its node-level `identity`.
///
/// # Errors
/// A [`ModelError`] with the code of the first format problem, or the codes
/// of every problem [`validate_model`] finds.
pub fn model_from_value(
    raw: &Value,
    source: &str,
    resolver: Option<&mut dyn ImportResolver>,
) -> Result<Model, ModelError> {
    let model = read_model(raw, source, resolver)?;
    let issues = validate_model(&model);
    if issues.is_empty() {
        return Ok(model);
    }
    let problems: Vec<&str> = issues.iter().map(|i| i.message.as_str()).collect();
    Err(ModelError::with_codes(
        issues.iter().map(|i| i.code).collect(),
        format!("Ontology {source} is not a valid model: {}", problems.join("; ")),
    ))
}

/// A model from the value a model file holds, checked for format only: no [`validate_model`].
///
/// For a store of types that isn't itself extracted against, whose relations
/// may name types it doesn't hold. Each entry is still checked.
///
/// # Errors
/// A [`ModelError`] with the code of the first format problem.
pub fn read_model(raw: &Value, source: &str, resolver: Option<&mut dyn ImportResolver>) -> Result<Model, ModelError> {
    let mut reader = Reader { where_from: format!("Ontology {source}"), resolver, known_types: None };
    let Value::Object(raw) = raw else {
        return Err(ModelError::new(
            ErrorCode::InvalidFormat,
            format!("{} must be a mapping with an 'entity_types' list", reader.where_from),
        ));
    };
    let version = match raw.get("version") {
        None => 1,
        Some(Value::Number(n)) if n.as_u64().is_some() => n.as_u64().unwrap_or_default(),
        Some(Value::Number(n)) if n.is_i64() => {
            return Err(reader.fail(ErrorCode::UnknownVersion, "", &format!("has unknown format version {n}")))
        }
        Some(_) => return Err(reader.fail(ErrorCode::InvalidFormat, "", "has a version that isn't an integer")),
    };
    match version {
        1 => reader.v1(raw),
        2 => reader.v2(raw),
        other => Err(reader.fail(
            ErrorCode::UnknownVersion,
            "",
            &format!("has unknown format version {other}; known: {VERSIONS:?}"),
        )),
    }
}

type Object = Map<String, Value>;

const V1_TOP: &[&str] = &["version", "entity_types", "relation_types"];
const V1_NODE: &[&str] = &["label", "description", "identity"];
const V1_RELATION: &[&str] = &["label", "description", "start_labels", "end_labels"];
const V2_TOP: &[&str] = &["version", "node_types", "relation_types", "profiles", "ontology", "imports", "individuals"];
const INDIVIDUAL: &[&str] = &["id", "type", "iri", "properties", "relations"];
const ONTOLOGY: &[&str] =
    &["name", "description", "iri", "version_info", "scope", "competency_questions", "maintainers", "conventions"];
const SCOPE: &[&str] = &["includes", "excludes"];
const CONVENTIONS: &[&str] = &["node_case", "property_case", "relation_case", "number"];
const IMPORT: &[&str] = &["path"];
const RESTRICTION: &[&str] = &["relation", "end_labels", "min_count", "max_count"];
const V2_NODE: &[&str] = &[
    "label",
    "description",
    "parents",
    "properties",
    "key",
    "iri",
    "profiles",
    "abstract",
    "disjoint_with",
    "relation_restrictions",
    "synonyms",
    "names",
    "aliases",
    "provenance",
];
const V2_RELATION: &[&str] = &[
    "label",
    "description",
    "start_labels",
    "end_labels",
    "properties",
    "iri",
    "profiles",
    "synonyms",
    "names",
    "aliases",
    "provenance",
    "min_count",
    "max_count",
    "inverse_of",
    "symmetric",
];
const V2_PROPERTY: &[&str] = &[
    "name",
    "type",
    "description",
    "required",
    "values",
    "iri",
    "profiles",
    "synonyms",
    "names",
    "min_count",
    "max_count",
    "default",
    "value",
    "minimum",
    "maximum",
    "unit",
    "aliases",
    "provenance",
];
const PROVENANCE: &[&str] = &["source", "by", "confidence", "version", "reviewed"];

const NO_VALUES: &[Value] = &[];

/// Turns one parsed model value into a [`Model`], naming where each problem is.
struct Reader<'r> {
    where_from: String,
    resolver: Option<&'r mut dyn ImportResolver>,
    /// The node types read so far, imported ones included, while reading a
    /// model file's node types: what a redeclared property inherits from.
    known_types: Option<Vec<NodeType>>,
}

impl Reader<'_> {
    fn fail(&self, code: ErrorCode, at: &str, problem: &str) -> ModelError {
        let message = if at.is_empty() {
            format!("{} {problem}", self.where_from)
        } else {
            format!("{}: {at} {problem}", self.where_from)
        };
        ModelError::new(code, message)
    }

    /// A construction error, prefixed with where it was read from.
    fn built<T>(&self, at: &str, result: Result<T, ModelError>) -> Result<T, ModelError> {
        result.map_err(|e| e.prefixed(&format!("{}: {at}", self.where_from)))
    }

    fn v1(&mut self, raw: &Object) -> Result<Model, ModelError> {
        if !raw.contains_key("node_types") {
            self.listed(raw, "entity_types", true, "")?;
        }
        self.known(raw, V1_TOP, "", "version 2 keys need `version: 2`")?;
        let nodes = self.listed(raw, "entity_types", true, "")?;
        let relations = self.listed(raw, "relation_types", false, "")?;
        let mut node_types = Vec::new();
        for (index, item) in nodes.iter().enumerate() {
            let at = format!("entity_types[{index}]");
            let (item, label, description) = self.labeled(item, &at)?;
            self.known(item, V1_NODE, &at, "")?;
            let identity = item.get("identity").cloned().unwrap_or_else(|| Value::from("chunk"));
            if !identity.as_str().is_some_and(|i| profiles::IDENTITIES.contains(&i)) {
                return Err(self.fail(
                    ErrorCode::InvalidProfileValue,
                    &at,
                    &format!("identity must be one of {:?}, got {identity}", profiles::IDENTITIES),
                ));
            }
            let mut profiles = Profiles::new();
            if identity != "chunk" {
                profiles.insert("extraction".to_string(), IndexMap::from([("identity".to_string(), Json(identity))]));
            }
            let node = NodeType { label, description, profiles, ..NodeType::default() };
            node_types.push(self.built(&at, node.checked())?);
        }
        let relation_types = relations
            .iter()
            .enumerate()
            .map(|(index, item)| self.relation(item, &format!("relation_types[{index}]"), V1_RELATION))
            .collect::<Result<_, _>>()?;
        Ok(Model { node_types, relation_types, ..Model::default() })
    }

    fn v2(&mut self, raw: &Object) -> Result<Model, ModelError> {
        if !raw.contains_key("entity_types") {
            self.listed(raw, "node_types", true, "")?;
        }
        self.known(raw, V2_TOP, "", "version 2 calls entity_types node_types")?;
        let nodes = self.listed(raw, "node_types", true, "")?;
        let relations = self.listed(raw, "relation_types", false, "")?;
        let paths = self.imports(raw)?;
        let imports = self.resolve(paths)?;
        let imported: Vec<NodeType> = first_by_name(&imports, |m| &m.node_types, |t| &t.label);
        let node_types = self.nodes(nodes, imported)?;
        let relation_types = relations
            .iter()
            .enumerate()
            .map(|(index, item)| self.relation(item, &format!("relation_types[{index}]"), V2_RELATION))
            .collect::<Result<Vec<_>, _>>()?;
        let profiles = self.profiles(raw.get("profiles"), "profiles", Level::Model)?;
        let ontology = raw.get("ontology").map(|o| self.ontology(o)).transpose()?;
        let node_types = self.merged(&imports, node_types, |m| &m.node_types, |t| &t.label, Kind::NodeType)?;
        let relation_types =
            self.merged(&imports, relation_types, |m| &m.relation_types, |r| &r.label, Kind::RelationType)?;
        let individuals = self.individuals(raw)?;
        let individuals = self.merged(&imports, individuals, |m| &m.individuals, |i| &i.id, Kind::Individual)?;
        Ok(Model { node_types, relation_types, profiles, ontology, imports, individuals })
    }

    /// Imported declarations, then `own`; a name both declare must be one declaration.
    ///
    /// That allows a diamond of imports. A name `own` declares twice is left
    /// for validation to report.
    fn merged<T: Clone + PartialEq>(
        &self,
        imports: &[Import],
        own: Vec<T>,
        items: impl Fn(&Model) -> &Vec<T>,
        name: impl Fn(&T) -> &String,
        kind: Kind,
    ) -> Result<Vec<T>, ModelError> {
        let mut merged: IndexMap<String, T> = IndexMap::new();
        for declared in imports.iter().flat_map(|i| items(&i.model)) {
            let seen = merged.entry(name(declared).clone()).or_insert_with(|| declared.clone());
            if seen != declared {
                return Err(ModelError::new(
                    kind.duplicate(),
                    format!(
                        "{}: {} {:?} is declared differently by two imports",
                        self.where_from,
                        kind.noun(),
                        name(declared)
                    ),
                ));
            }
        }
        for declared in &own {
            if merged.get(name(declared)).is_some_and(|seen| seen != declared) {
                return Err(ModelError::new(
                    kind.duplicate(),
                    format!(
                        "{}: {} {:?} is declared differently by the model and an import",
                        self.where_from,
                        kind.noun(),
                        name(declared)
                    ),
                ));
            }
        }
        let fresh: Vec<T> = own.into_iter().filter(|t| merged.get(name(t)) != Some(t)).collect();
        Ok(merged.into_values().chain(fresh).collect())
    }

    fn individuals(&self, raw: &Object) -> Result<Vec<Individual>, ModelError> {
        self.listed(raw, "individuals", false, "")?
            .iter()
            .enumerate()
            .map(|(index, item)| self.individual(item, &format!("individuals[{index}]")))
            .collect()
    }

    fn individual(&self, item: &Value, at: &str) -> Result<Individual, ModelError> {
        let item = match item {
            Value::Object(item)
                if item.get("id").is_some_and(Value::is_string) && item.get("type").is_some_and(Value::is_string) =>
            {
                item
            }
            _ => return Err(self.fail(ErrorCode::InvalidFormat, at, "must be a mapping with string 'id' and 'type'")),
        };
        self.known(item, INDIVIDUAL, at, "")?;
        let properties = match item.get("properties") {
            None => IndexMap::new(),
            Some(Value::Object(values)) => values.iter().map(|(k, v)| (k.clone(), Json(v.clone()))).collect(),
            Some(_) => {
                return Err(self.fail(ErrorCode::InvalidFormat, at, "properties must map property names to values"))
            }
        };
        let relations_problem =
            || self.fail(ErrorCode::InvalidFormat, at, "relations must map relation types to lists of individual ids");
        let relations = match item.get("relations") {
            None => IndexMap::new(),
            Some(Value::Object(relations)) => relations
                .iter()
                .map(|(name, targets)| Ok((name.clone(), string_list(targets).ok_or_else(relations_problem)?)))
                .collect::<Result<_, ModelError>>()?,
            Some(_) => return Err(relations_problem()),
        };
        let individual = Individual {
            id: item["id"].as_str().unwrap_or_default().to_string(),
            r#type: item["type"].as_str().unwrap_or_default().to_string(),
            iri: self.optional_string(item, "iri", at)?,
            properties,
            relations,
        };
        self.built(at, individual.checked())
    }

    /// Each import with its model (4.12); with no resolver, a model that imports is `unknown_model`.
    fn resolve(&mut self, paths: Vec<String>) -> Result<Vec<Import>, ModelError> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        let Some(resolver) = self.resolver.as_deref_mut() else {
            return Err(ModelError::new(
                ErrorCode::UnknownModel,
                format!(
                    "{} imports {paths:?}, and nothing resolves them: read it from a file, or pass a resolver",
                    self.where_from
                ),
            ));
        };
        paths.into_iter().map(|path| Ok(Import { model: resolver.resolve(&path)?, path })).collect()
    }

    /// The node types, read parents first so a redeclared property can fill in what it leaves unstated.
    fn nodes(&mut self, items: &[Value], imported: Vec<NodeType>) -> Result<Vec<NodeType>, ModelError> {
        let mut heads = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let at = format!("node_types[{index}]");
            let (item, label, _) = self.labeled(item, &at)?;
            heads.push((label, self.labels(item, "parents", &at, "list of labels")?));
        }
        let mut built: Vec<(usize, NodeType)> = Vec::new();
        for index in parents_first(&heads) {
            self.known_types = Some(imported.iter().cloned().chain(built.iter().map(|(_, n)| n.clone())).collect());
            let node = self.node(&items[index], &format!("node_types[{index}]"));
            self.known_types = None;
            built.push((index, node?));
        }
        built.sort_by_key(|(index, _)| *index);
        Ok(built.into_iter().map(|(_, node)| node).collect())
    }

    fn ontology(&self, raw: &Value) -> Result<Ontology, ModelError> {
        let at = "ontology";
        let Value::Object(raw) = raw else { return Err(self.fail(ErrorCode::InvalidFormat, at, "must be a mapping")) };
        self.known(raw, ONTOLOGY, at, "")?;
        let empty = Object::new();
        let scope = match raw.get("scope") {
            None => &empty,
            Some(Value::Object(scope)) => scope,
            Some(_) => return Err(self.fail(ErrorCode::InvalidFormat, "ontology scope", "must be a mapping")),
        };
        self.known(scope, SCOPE, "ontology scope", "")?;
        let conventions = match raw.get("conventions") {
            None | Some(Value::Null) => None,
            Some(Value::Object(conventions)) if conventions.values().all(Value::is_string) => {
                self.known(conventions, CONVENTIONS, "ontology conventions", "")?;
                let field = |key: &str| conventions.get(key).and_then(Value::as_str).map(str::to_string);
                let conventions = Conventions {
                    node_case: field("node_case"),
                    property_case: field("property_case"),
                    relation_case: field("relation_case"),
                    number: field("number"),
                };
                Some(self.built("ontology conventions", conventions.checked())?)
            }
            Some(_) => {
                return Err(self.fail(
                    ErrorCode::InvalidFormat,
                    "ontology conventions",
                    "must map convention names to strings",
                ))
            }
        };
        Ok(Ontology {
            name: self.optional_string(raw, "name", at)?,
            description: self.optional_string(raw, "description", at)?,
            iri: self.optional_string(raw, "iri", at)?,
            version_info: self.optional_string(raw, "version_info", at)?,
            includes: self.strings(scope, "includes", "ontology scope")?,
            excludes: self.strings(scope, "excludes", "ontology scope")?,
            competency_questions: self.strings(raw, "competency_questions", at)?,
            maintainers: self.strings(raw, "maintainers", at)?,
            conventions,
        })
    }

    fn imports(&self, raw: &Object) -> Result<Vec<String>, ModelError> {
        let mut paths = Vec::new();
        for (index, item) in self.listed(raw, "imports", false, "")?.iter().enumerate() {
            let at = format!("imports[{index}]");
            let item = match item {
                Value::Object(item) if item.get("path").and_then(Value::as_str).is_some_and(|p| !p.is_empty()) => item,
                _ => {
                    return Err(self.fail(
                        ErrorCode::InvalidFormat,
                        &at,
                        "must be a mapping with a non-empty string 'path'",
                    ))
                }
            };
            self.known(item, IMPORT, &at, "")?;
            paths.push(item["path"].as_str().unwrap_or_default().to_string());
        }
        Ok(paths)
    }

    fn boolean(&self, item: &Object, key: &str, at: &str) -> Result<bool, ModelError> {
        match item.get(key) {
            None => Ok(false),
            Some(Value::Bool(b)) => Ok(*b),
            Some(_) => Err(self.fail(ErrorCode::InvalidFormat, at, &format!("{key} must be true or false"))),
        }
    }

    fn names(&self, item: &Object, at: &str) -> Result<Names, ModelError> {
        let problem = || self.fail(ErrorCode::InvalidFormat, at, "names must map language tags to strings");
        match item.get("names") {
            None => Ok(Names::new()),
            Some(Value::Object(names)) => names
                .iter()
                .map(|(tag, name)| name.as_str().map(|n| (tag.clone(), n.to_string())).ok_or_else(problem))
                .collect(),
            Some(_) => Err(problem()),
        }
    }

    fn strings(&self, item: &Object, key: &str, at: &str) -> Result<Vec<String>, ModelError> {
        match item.get(key) {
            None => Ok(Vec::new()),
            Some(value) => string_list(value)
                .ok_or_else(|| self.fail(ErrorCode::InvalidFormat, at, &format!("{key} must be a list of strings"))),
        }
    }

    fn node(&mut self, item: &Value, at: &str) -> Result<NodeType, ModelError> {
        let (item, label, description) = self.labeled(item, at)?;
        self.known(item, V2_NODE, at, "")?;
        let profiles =
            without_default_identity(self.profiles(item.get("profiles"), &format!("{at} profiles"), Level::Node)?);
        let parents = self.labels(item, "parents", at, "list of labels")?;
        let view = self.parents_view(&label, &parents);
        let node = NodeType {
            properties: self.properties(item, at, view.as_ref().map(|model| (label.as_str(), model)))?,
            key: self.labels(item, "key", at, "list of property names")?,
            iri: self.optional_string(item, "iri", at)?,
            profiles,
            r#abstract: self.boolean(item, "abstract", at)?,
            disjoint_with: self.labels(item, "disjoint_with", at, "list of labels")?,
            synonyms: self.strings(item, "synonyms", at)?,
            names: self.names(item, at)?,
            relation_restrictions: self.restrictions(item, at)?,
            aliases: self.labels(item, "aliases", at, "list of names")?,
            provenance: self.provenance(item, at)?,
            label,
            description,
            parents,
        };
        self.built(at, node.checked())
    }

    fn restrictions(&self, item: &Object, at: &str) -> Result<Vec<RelationRestriction>, ModelError> {
        self.listed(item, "relation_restrictions", false, at)?
            .iter()
            .enumerate()
            .map(|(index, raw)| self.restriction(raw, &format!("{at} relation_restrictions[{index}]")))
            .collect()
    }

    fn restriction(&self, raw: &Value, at: &str) -> Result<RelationRestriction, ModelError> {
        let raw = match raw {
            Value::Object(raw) if raw.get("relation").is_some_and(Value::is_string) => raw,
            _ => return Err(self.fail(ErrorCode::InvalidFormat, at, "must be a mapping with a string 'relation'")),
        };
        self.known(raw, RESTRICTION, at, "")?;
        let restriction = RelationRestriction {
            relation: raw["relation"].as_str().unwrap_or_default().to_string(),
            end_labels: if raw.contains_key("end_labels") {
                Some(self.labels(raw, "end_labels", at, "list of labels")?)
            } else {
                None
            },
            min_count: self.count(raw, "min_count", at, false)?,
            max_count: self.count(raw, "max_count", at, false)?,
        };
        self.built(at, restriction.checked())
    }

    fn relation(&self, item: &Value, at: &str, allowed: &[&str]) -> Result<RelationType, ModelError> {
        let (item, label, description) = self.labeled(item, at)?;
        self.known(item, allowed, at, "")?;
        let relation = RelationType {
            start_labels: self.labels(item, "start_labels", at, "list of labels")?,
            end_labels: self.labels(item, "end_labels", at, "list of labels")?,
            properties: self.properties(item, at, None)?,
            iri: self.optional_string(item, "iri", at)?,
            profiles: self.profiles(item.get("profiles"), &format!("{at} profiles"), Level::Relation)?,
            synonyms: self.strings(item, "synonyms", at)?,
            names: self.names(item, at)?,
            min_count: self.count(item, "min_count", at, false)?.unwrap_or(0),
            max_count: self.count(item, "max_count", at, true)?,
            inverse_of: self.optional_string(item, "inverse_of", at)?,
            symmetric: self.boolean(item, "symmetric", at)?,
            aliases: self.labels(item, "aliases", at, "list of names")?,
            provenance: self.provenance(item, at)?,
            label,
            description,
        };
        self.built(at, relation.checked())
    }

    /// The model a node type's redeclared properties inherit from, while reading a model file's node types.
    fn parents_view(&self, label: &str, parents: &[String]) -> Option<Model> {
        let known = self.known_types.as_ref()?;
        // First, so it shadows an imported or duplicate type of the same label.
        let own = NodeType { parents: parents.to_vec(), ..NodeType::labeled(label) }.checked().ok()?;
        Some(Model { node_types: std::iter::once(own).chain(known.iter().cloned()).collect(), ..Model::default() })
    }

    fn properties(&self, item: &Object, at: &str, owner: Option<(&str, &Model)>) -> Result<Vec<Property>, ModelError> {
        self.listed(item, "properties", false, at)?
            .iter()
            .enumerate()
            .map(|(index, prop)| {
                let name = prop.get("name").and_then(Value::as_str);
                let inherited = owner.zip(name).and_then(|((label, model), name)| model.inherited(label, name));
                self.property(prop, &format!("{at} properties[{index}]"), inherited.as_ref())
            })
            .collect()
    }

    /// One property; a redeclaration of `inherited` takes its unstated `type` and `max_count` from it (4.15).
    fn property(&self, prop: &Value, at: &str, inherited: Option<&Property>) -> Result<Property, ModelError> {
        let prop = match prop {
            Value::Object(prop) if prop.get("name").is_some_and(Value::is_string) => prop,
            _ => return Err(self.fail(ErrorCode::InvalidFormat, at, "must be a mapping with a string 'name'")),
        };
        let name = prop["name"].as_str().unwrap_or_default().to_string();
        self.known(prop, V2_PROPERTY, at, "")?;
        let required = match prop.get("required") {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return Err(self.fail(ErrorCode::InvalidFormat, at, "required must be true or false")),
        };
        let values = match prop.get("values") {
            None | Some(Value::Null) => None,
            Some(values) => match string_list(values) {
                Some(values) if !values.is_empty() => Some(values),
                _ => return Err(self.fail(ErrorCode::InvalidFormat, at, "values must be a non-empty list of strings")),
            },
        };
        let min_count = self.count(prop, "min_count", at, false)?;
        let max_count = self.count(prop, "max_count", at, true)?;
        if let (Some(required), Some(least)) = (required, min_count) {
            if required != (least >= 1) {
                return Err(self.fail(
                    ErrorCode::CountConflict,
                    at,
                    &format!("required is {required} but min_count is {least}"),
                ));
            }
        }
        if inherited.is_some_and(|i| i.required) && (required == Some(false) || min_count == Some(0)) {
            return Err(self.fail(
                ErrorCode::PropertyConflict,
                at,
                &format!("makes {name:?} optional, which it inherits as required"),
            ));
        }
        let r#type = match prop.get("type") {
            None => Ok(inherited.map_or(PropertyType::String, |i| i.r#type)),
            Some(value) => value.as_str().and_then(PropertyType::parse).ok_or_else(|| value.to_string()),
        };
        let json = |key: &str| prop.get(key).filter(|v| !v.is_null()).cloned().map(Json);
        let property = Property {
            r#type: PropertyType::String,
            description: self.optional_string(prop, "description", at)?.unwrap_or_default(),
            required: required.unwrap_or(false),
            values,
            iri: self.optional_string(prop, "iri", at)?,
            profiles: self.profiles(prop.get("profiles"), &format!("{at} profiles"), Level::Property)?,
            synonyms: self.strings(prop, "synonyms", at)?,
            names: self.names(prop, at)?,
            min_count,
            max_count: if prop.contains_key("max_count") {
                max_count
            } else {
                inherited.map_or(Some(1), |i| i.max_count)
            },
            default: json("default"),
            value: json("value"),
            minimum: json("minimum"),
            maximum: json("maximum"),
            unit: self.optional_string(prop, "unit", at)?,
            aliases: self.labels(prop, "aliases", at, "list of names")?,
            provenance: self.provenance(prop, at)?,
            name,
        };
        self.built(at, property.checked_as(r#type))
    }

    fn provenance(&self, item: &Object, at: &str) -> Result<Option<Provenance>, ModelError> {
        item.get("provenance").map(|raw| self.provenance_entry(raw, &format!("{at} provenance"))).transpose()
    }

    fn provenance_entry(&self, raw: &Value, at: &str) -> Result<Provenance, ModelError> {
        let raw = match raw {
            Value::Object(raw) if raw.get("source").is_some_and(Value::is_string) => raw,
            _ => return Err(self.fail(ErrorCode::InvalidFormat, at, "must be a mapping with a string 'source'")),
        };
        self.known(raw, PROVENANCE, at, "")?;
        let confidence = match raw.get("confidence") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => n.as_f64(),
            Some(value) => {
                return Err(self.fail(
                    ErrorCode::InvalidFormat,
                    at,
                    &format!("confidence must be a number, got {value}"),
                ))
            }
        };
        let provenance = Provenance {
            source: raw["source"].as_str().unwrap_or_default().to_string(),
            by: self.optional_string(raw, "by", at)?,
            confidence,
            version: self.count(raw, "version", at, false)?,
            reviewed: self.boolean(raw, "reviewed", at)?,
        };
        self.built(at, provenance.checked())
    }

    fn count(&self, item: &Object, key: &str, at: &str, nullable: bool) -> Result<Option<u64>, ModelError> {
        match item.get(key) {
            None => Ok(None),
            Some(Value::Null) if nullable => Ok(None),
            Some(Value::Number(n)) if n.as_u64().is_some() => Ok(n.as_u64()),
            Some(value) => {
                let more = if nullable { " or null" } else { "" };
                Err(self.fail(
                    ErrorCode::InvalidFormat,
                    at,
                    &format!("{key} must be a whole number{more}, got {value}"),
                ))
            }
        }
    }

    fn profiles(&self, value: Option<&Value>, at: &str, level: Level) -> Result<Profiles, ModelError> {
        let shape = || self.fail(ErrorCode::InvalidFormat, at, "must map profile names to mappings of settings");
        let value = match value {
            None => return Ok(Profiles::new()),
            Some(Value::Object(value)) => value,
            Some(_) => return Err(shape()),
        };
        let mut out = Profiles::new();
        for (name, settings) in value {
            let Value::Object(settings) = settings else { return Err(shape()) };
            out.insert(name.clone(), settings.iter().map(|(k, v)| (k.clone(), Json(v.clone()))).collect());
        }
        for (name, settings) in value {
            if name.starts_with("x_") {
                continue;
            }
            if !profiles::REGISTERED.contains(&name.as_str()) {
                return Err(self.fail(
                    ErrorCode::UnknownProfile,
                    at,
                    &format!(
                        "names unknown profile {name:?}; registered: {:?}, or prefix a private one x_",
                        profiles::REGISTERED
                    ),
                ));
            }
            let allowed = profiles::settings(name, level);
            let settings = settings.as_object().expect("checked above");
            let keys: Vec<&str> = allowed.iter().map(|(key, _)| *key).collect();
            self.known(settings, &keys, &format!("{at} {name}"), "")?;
            for (key, kind) in allowed {
                if let Some(value) = settings.get(*key).filter(|v| !kind.accepts(v)) {
                    return Err(self.fail(
                        ErrorCode::InvalidProfileValue,
                        &format!("{at} {name}"),
                        &format!("{key} can't be {value}"),
                    ));
                }
            }
        }
        Ok(out)
    }

    fn known(&self, item: &Object, allowed: &[&str], at: &str, hint: &str) -> Result<(), ModelError> {
        let mut unknown: Vec<&String> = item.keys().filter(|k| !allowed.contains(&k.as_str())).collect();
        unknown.sort();
        match unknown.first() {
            None => Ok(()),
            Some(key) => {
                let extra = if hint.is_empty() { String::new() } else { format!(" ({hint})") };
                Err(self.fail(ErrorCode::UnknownKey, at, &format!("has unknown key {key:?}{extra}")))
            }
        }
    }

    fn listed<'v>(&self, item: &'v Object, key: &str, required: bool, at: &str) -> Result<&'v [Value], ModelError> {
        match item.get(key) {
            Some(Value::Array(items)) => Ok(items),
            None if !required => Ok(NO_VALUES),
            _ if required => {
                Err(self.fail(ErrorCode::InvalidFormat, at, &format!("must be a mapping with an {key:?} list")))
            }
            _ => Err(self.fail(ErrorCode::InvalidFormat, at, &format!("{key:?} must be a list"))),
        }
    }

    fn labeled<'v>(&self, item: &'v Value, at: &str) -> Result<(&'v Object, String, String), ModelError> {
        match item {
            Value::Object(object) => match (object.get("label"), object.get("description")) {
                (Some(Value::String(label)), Some(Value::String(description))) => {
                    Ok((object, label.clone(), description.clone()))
                }
                _ => Err(self.fail(
                    ErrorCode::InvalidFormat,
                    at,
                    "must be a mapping with string 'label' and 'description'",
                )),
            },
            _ => {
                Err(self.fail(ErrorCode::InvalidFormat, at, "must be a mapping with string 'label' and 'description'"))
            }
        }
    }

    fn labels(&self, item: &Object, key: &str, at: &str, what: &str) -> Result<Vec<String>, ModelError> {
        match item.get(key) {
            None => Ok(Vec::new()),
            Some(value) => string_list(value)
                .ok_or_else(|| self.fail(ErrorCode::InvalidFormat, at, &format!("{key} must be a {what}"))),
        }
    }

    fn optional_string(&self, item: &Object, key: &str, at: &str) -> Result<Option<String>, ModelError> {
        match item.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(self.fail(ErrorCode::InvalidFormat, at, &format!("{key} must be a string"))),
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    NodeType,
    RelationType,
    Individual,
}

impl Kind {
    fn noun(self) -> &'static str {
        match self {
            Kind::NodeType => "node type",
            Kind::RelationType => "relation type",
            Kind::Individual => "individual",
        }
    }

    fn duplicate(self) -> ErrorCode {
        match self {
            Kind::Individual => ErrorCode::DuplicateIndividual,
            _ => ErrorCode::DuplicateLabel,
        }
    }
}

/// Each declaration the imports hold, the first one of each name.
fn first_by_name<T: Clone>(
    imports: &[Import],
    items: impl Fn(&Model) -> &Vec<T>,
    name: impl Fn(&T) -> &String,
) -> Vec<T> {
    let mut found: IndexMap<String, T> = IndexMap::new();
    for item in imports.iter().flat_map(|i| items(&i.model)) {
        found.entry(name(item).clone()).or_insert_with(|| item.clone());
    }
    found.into_values().collect()
}

fn string_list(value: &Value) -> Option<Vec<String>> {
    value.as_array()?.iter().map(|v| v.as_str().map(str::to_string)).collect()
}

/// Indexes of (label, parents) entries, each after the entries for its parents; a cycle is cut anywhere.
fn parents_first(heads: &[(String, Vec<String>)]) -> Vec<usize> {
    let mut index_of: IndexMap<&str, usize> = IndexMap::new();
    for (index, (label, _)) in heads.iter().enumerate() {
        index_of.entry(label.as_str()).or_insert(index);
    }
    let mut order = Vec::new();
    let mut done = vec![false; heads.len()];
    let mut path = vec![false; heads.len()];

    fn visit(
        index: usize,
        heads: &[(String, Vec<String>)],
        index_of: &IndexMap<&str, usize>,
        done: &mut [bool],
        path: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        if done[index] || path[index] {
            return;
        }
        path[index] = true;
        for parent in &heads[index].1 {
            if let Some(&parent_index) = index_of.get(parent.as_str()) {
                visit(parent_index, heads, index_of, done, path, order);
            }
        }
        path[index] = false;
        done[index] = true;
        order.push(index);
    }

    for index in 0..heads.len() {
        visit(index, heads, &index_of, &mut done, &mut path, &mut order);
    }
    order
}

/// `profiles` without an `extraction.identity` of `chunk`, the default, so both spellings read as one model.
///
/// What remains of `extraction` moves to the end, where hygm puts it, since
/// the resolved form writes profiles in order.
fn without_default_identity(mut profiles: Profiles) -> Profiles {
    let Some(extraction) = profiles.get("extraction") else { return profiles };
    if extraction.get("identity").is_none_or(|identity| identity.0 != "chunk") {
        return profiles;
    }
    let mut rest = profiles.shift_remove("extraction").unwrap_or_default();
    rest.shift_remove("identity");
    if !rest.is_empty() {
        profiles.insert("extraction".to_string(), rest);
    }
    profiles
}

/// Reads one entry of a model file on its own, as strictly as in a file: what an operation embeds.
fn entry_reader(source: &str) -> Reader<'static> {
    Reader { where_from: source.to_string(), resolver: None, known_types: None }
}

/// A node type from a version-2 `node_types` entry.
pub(crate) fn node_type_from_value(raw: &Value, source: &str) -> Result<NodeType, ModelError> {
    entry_reader(source).node(raw, "")
}

/// A relation type from a version-2 `relation_types` entry.
pub(crate) fn relation_type_from_value(raw: &Value, source: &str) -> Result<RelationType, ModelError> {
    entry_reader(source).relation(raw, "", V2_RELATION)
}

/// A property from a version-2 `properties` entry.
pub(crate) fn property_from_value(raw: &Value, source: &str) -> Result<Property, ModelError> {
    entry_reader(source).property(raw, "", None)
}

/// An `ontology` block.
pub(crate) fn ontology_from_value(raw: &Value, source: &str) -> Result<Ontology, ModelError> {
    entry_reader(source).ontology(raw)
}

/// A `relation_restrictions` entry.
pub(crate) fn restriction_from_value(raw: &Value, source: &str) -> Result<RelationRestriction, ModelError> {
    entry_reader(source).restriction(raw, "")
}

/// A `provenance` entry.
pub(crate) fn provenance_from_value(raw: &Value, source: &str) -> Result<Provenance, ModelError> {
    entry_reader(source).provenance_entry(raw, "provenance")
}

/// An `individuals` entry.
pub(crate) fn individual_from_value(raw: &Value, source: &str) -> Result<Individual, ModelError> {
    entry_reader(source).individual(raw, "")
}

/// An `imports` list, each path resolved by `resolver`; with none, a non-empty list is `unknown_model`.
pub(crate) fn imports_from_value(
    raw: &Value,
    source: &str,
    resolver: Option<&mut dyn ImportResolver>,
) -> Result<Vec<Import>, ModelError> {
    let mut reader = Reader { where_from: source.to_string(), resolver, known_types: None };
    let wrapped = Object::from_iter([("imports".to_string(), raw.clone())]);
    let paths = reader.imports(&wrapped)?;
    reader.resolve(paths)
}

/// Check one profile's settings at `level` as a model file's are; `None` checks only the profile's name.
pub(crate) fn check_profile(
    profile: &str,
    settings: Option<&Settings>,
    level: Level,
    source: &str,
) -> Result<(), ModelError> {
    let settings: Value = match settings {
        Some(settings) => Value::Object(settings.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect()),
        None => Value::Object(Object::new()),
    };
    let wrapped = Value::Object(Object::from_iter([(profile.to_string(), settings)]));
    entry_reader(source).profiles(Some(&wrapped), "profiles", level).map(|_| ())
}
