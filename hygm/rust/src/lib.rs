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
//!
//! ```no_run
//! let model = hygm::load_model("shop.model.yaml")?;
//! let resolved = hygm::resolved_to_json(&model)?;
//! # Ok::<(), hygm::ModelError>(())
//! ```

mod error;
mod facets;
mod json;
mod load;
pub mod profiles;
mod reader;
mod resolve;
mod temporal;
mod types;
mod validation;

pub use error::{ErrorCode, ModelError};
pub use facets::is_multi_valued;
pub use json::{parse_yaml, py_eq, to_python_json, Json};
pub use load::load_model;
pub use reader::{model_from_value, read_model, ImportResolver, VERSIONS};
pub use resolve::{resolve_model, resolved_to_json, RESOLVED_FORMAT, RESOLVED_MODEL_VERSION, RESOLVED_VERSION};
pub use types::{
    is_valid_identifier, Conventions, Import, Individual, Model, Names, NodeType, Ontology, Profiles, Property,
    PropertyType, RelationRestriction, RelationType, Settings, Side, CASES, NUMBERS,
};
pub use validation::{validate_model, Issue};
