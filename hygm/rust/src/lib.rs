//! hygm's model layer in Rust: read a model file, validate it, and resolve it.
//!
//! The files are the contract (`hygm/docs/contract.md`); the Python package
//! is one implementation and this crate another. Both run the conformance
//! fixtures in `hygm/conformance/`, so a change to the contract fails
//! whichever side hasn't caught up, in the same pull request.
//!
//! - [`load_model`] reads a model file (version 1 or 2, YAML or JSON) with
//!   its imports and validates it.
//! - [`model_from_value`] does the same for a model given as data.
//! - [`validate_model`] is the hard gate (section 9), every issue with its code.
//! - [`resolve_model`] and [`resolved_to_json`] write the resolved form
//!   (4.18), byte for byte what `hygm resolve` writes.
//! - [`model_to_value`] and [`model_to_json`] write a model back as a model
//!   file, byte for byte what `hygm convert <model> <out>.json` writes.
//! - [`Operation`]s change a model (section 11): [`apply`] runs a list,
//!   [`diff`] finds the list between two models, and
//!   [`operation_from_value`] and [`operation_to_value`] read and write their
//!   JSON form.
//!
//! ```no_run
//! let model = hygm::load_model("shop.model.yaml")?;
//! let resolved = hygm::resolved_to_json(&model)?;
//! # Ok::<(), hygm::ModelError>(())
//! ```

mod error;
mod evolution;
mod facets;
mod json;
mod load;
pub mod profiles;
mod reader;
mod resolve;
mod temporal;
mod types;
mod validation;
mod writer;

pub use error::{ErrorCode, ModelError};
pub use evolution::{
    apply, apply_unvalidated, diff, operation_from_value, operation_to_value, Kind, OpName, Operation, ProfileKind,
};
pub use facets::is_multi_valued;
pub use json::{parse_yaml, py_eq, to_python_json, Json};
pub use load::{load_model, FileImports};
pub use reader::{model_from_value, read_model, ImportResolver, VERSIONS};
pub use resolve::{resolve_model, resolved_to_json, RESOLVED_FORMAT, RESOLVED_MODEL_VERSION, RESOLVED_VERSION};
pub use types::{
    is_valid_identifier, Conventions, Import, Individual, Model, Names, NodeType, Ontology, Profiles, Property,
    PropertyType, Provenance, RelationRestriction, RelationType, Settings, Side, CASES, NUMBERS, PROVENANCE_SOURCES,
};
pub use validation::{validate_model, Issue};
pub use writer::{
    check_imports, individual_to_value, model_to_json, model_to_value, node_type_to_value, ontology_to_value,
    property_to_value, provenance_to_value, relation_type_to_value, restriction_to_value,
};
