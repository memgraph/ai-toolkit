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

/// What a setting's value must be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingKind {
    /// `true` or `false`.
    Boolean,
    /// A node label, a valid identifier; renames and merges of the type carry it.
    Label,
    /// One of [`IDENTITIES`].
    Identity,
}

impl SettingKind {
    /// Whether `value` is a valid value of this kind.
    pub fn accepts(self, value: &Value) -> bool {
        match self {
            SettingKind::Boolean => value.is_boolean(),
            SettingKind::Label => value.as_str().is_some_and(is_valid_identifier),
            SettingKind::Identity => value.as_str().is_some_and(|v| IDENTITIES.contains(&v)),
        }
    }
}

/// The settings `profile` takes at `level`, each with its kind; none for a level it has no settings at.
pub fn settings(profile: &str, level: Level) -> &'static [(&'static str, SettingKind)] {
    match (profile, level) {
        ("extraction", Level::Node) => &[("identity", SettingKind::Identity), ("value", SettingKind::Boolean)],
        ("conversation", Level::Model) => &[("speaker", SettingKind::Label), ("other_person", SettingKind::Label)],
        ("learning", Level::Node) => &[("protected", SettingKind::Boolean), ("catch_all", SettingKind::Boolean)],
        _ => &[],
    }
}

/// The settings of `profile` at `level` whose value names a node type.
pub fn label_settings(profile: &str, level: Level) -> impl Iterator<Item = &'static str> {
    settings(profile, level).iter().filter(|(_, kind)| *kind == SettingKind::Label).map(|(key, _)| *key)
}
