//! The error every reader returns, carrying the contract's error codes (docs/contract.md, section 9).

use std::fmt;

macro_rules! error_codes {
    ($($variant:ident => $code:literal,)+) => {
        /// A contract error code. Readers in every language report codes from
        /// the same table; their messages are their own.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum ErrorCode {
            $(#[doc = concat!("`", $code, "`")] $variant,)+
        }

        impl ErrorCode {
            /// Every code in the contract's table.
            pub const ALL: &'static [ErrorCode] = &[$(ErrorCode::$variant,)+];

            /// The code as the contract spells it, such as `unknown_parent`.
            pub fn as_str(self) -> &'static str {
                match self {
                    $(ErrorCode::$variant => $code,)+
                }
            }

            /// The code the contract spells `code`, if there is one.
            pub fn parse(code: &str) -> Option<ErrorCode> {
                match code {
                    $($code => Some(ErrorCode::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

error_codes! {
    InvalidFormat => "invalid_format",
    UnknownVersion => "unknown_version",
    UnknownKey => "unknown_key",
    InvalidIdentifier => "invalid_identifier",
    DuplicateLabel => "duplicate_label",
    DuplicateProperty => "duplicate_property",
    UnknownParent => "unknown_parent",
    ParentCycle => "parent_cycle",
    UndeclaredEndpoint => "undeclared_endpoint",
    UnknownPropertyType => "unknown_property_type",
    ValuesNotString => "values_not_string",
    PropertyConflict => "property_conflict",
    UnknownKeyProperty => "unknown_key_property",
    KeyNotRequired => "key_not_required",
    TwoKeys => "two_keys",
    UnknownProfile => "unknown_profile",
    InvalidProfileValue => "invalid_profile_value",
    ProfileRule => "profile_rule",
    UnknownType => "unknown_type",
    UnknownSource => "unknown_source",
    DuplicateSource => "duplicate_source",
    BindingKind => "binding_kind",
    UndeclaredProperty => "undeclared_property",
    UnboundKey => "unbound_key",
    EndpointNotAdmitted => "endpoint_not_admitted",
    EndpointColumns => "endpoint_columns",
    UnknownModel => "unknown_model",
    ImportCycle => "import_cycle",
    DisjointConflict => "disjoint_conflict",
    DuplicateName => "duplicate_name",
    CountConflict => "count_conflict",
    InvalidValue => "invalid_value",
    RelationConflict => "relation_conflict",
    InverseConflict => "inverse_conflict",
    DuplicateIndividual => "duplicate_individual",
    AbstractInstance => "abstract_instance",
    MissingValue => "missing_value",
    UnknownIndividual => "unknown_individual",
    UnknownOperation => "unknown_operation",
    InvalidOperation => "invalid_operation",
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A model file, or a model given as data, that breaks the contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError {
    codes: Vec<ErrorCode>,
    message: String,
}

impl ModelError {
    /// An error with one code.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self::with_codes(vec![code], message)
    }

    /// An error with every code found; `codes` must not be empty.
    pub fn with_codes(codes: Vec<ErrorCode>, message: impl Into<String>) -> Self {
        assert!(!codes.is_empty(), "a ModelError carries at least one code");
        Self { codes, message: message.into() }
    }

    /// Every code found, at least one.
    pub fn codes(&self) -> &[ErrorCode] {
        &self.codes
    }

    /// The first code found.
    pub fn code(&self) -> ErrorCode {
        self.codes[0]
    }

    /// The message for people.
    pub fn message(&self) -> &str {
        &self.message
    }

    pub(crate) fn prefixed(self, prefix: &str) -> Self {
        Self { codes: self.codes, message: format!("{prefix} {}", self.message) }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ModelError {}
