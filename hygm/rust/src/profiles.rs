//! The profile registry: each registered profile's settings at each level (docs/contract.md, 5.2, 5.6).
//!
//! hygm owns the mechanism and the shape of each profile's settings, so any
//! reader checks them without the profile's owner. What a setting means
//! belongs to the owner.

use serde_json::Value;

use crate::types::is_valid_identifier;

/// Where a `profiles` map sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// The model's top level.
    Model,
    /// A node type.
    Node,
    /// A relation type.
    Relation,
    /// A property.
    Property,
}

/// Every registered profile name; any other must start with `x_`.
pub const REGISTERED: [&str; 3] = ["extraction", "conversation", "learning"];

/// `extraction.identity`'s values, the one setting a version-1 file carries.
pub const IDENTITIES: [&str; 3] = ["global", "chunk", "span"];

/// What makes one setting's value valid.
pub type Check = fn(&Value) -> bool;

fn boolean(value: &Value) -> bool {
    value.is_boolean()
}

fn label(value: &Value) -> bool {
    value.as_str().is_some_and(is_valid_identifier)
}

fn identity(value: &Value) -> bool {
    value.as_str().is_some_and(|v| IDENTITIES.contains(&v))
}

/// The settings `profile` takes at `level`, each with its check; none for a level it has no settings at.
pub fn settings(profile: &str, level: Level) -> &'static [(&'static str, Check)] {
    match (profile, level) {
        ("extraction", Level::Node) => &[("identity", identity), ("value", boolean)],
        ("conversation", Level::Model) => &[("speaker", label), ("other_person", label)],
        ("learning", Level::Node) => &[("protected", boolean), ("catch_all", boolean)],
        _ => &[],
    }
}
