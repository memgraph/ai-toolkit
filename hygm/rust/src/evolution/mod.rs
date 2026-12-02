//! How a model changes (docs/contract.md, section 11): operations with a JSON form, `apply` and `diff`.
//!
//! Operations are pure functions from a model to a model. [`apply`] runs a
//! list of them and validates the result; [`diff`] finds the list between
//! two models. What moving the data takes is each consumer's: hygm says what
//! changed.

mod apply;
mod diff;
mod operations;

pub use apply::{apply, apply_unvalidated};
pub use diff::diff;
pub use operations::{operation_from_value, operation_to_value, Kind, Operation, ProfileKind, OPERATIONS};
