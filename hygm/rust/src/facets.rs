//! Property facets: what a value must be, narrowing them in a subtype, and merging two (docs/contract.md, 4.14, 4.15).
//!
//! Values are JSON values: `date` and `datetime` ones are ISO 8601 strings,
//! compared as the dates and times they name. A multi-valued property's value
//! is a list, and `values` and the bounds apply to each element.

use std::cmp::Ordering;

use serde_json::Value;

use crate::error::{ErrorCode, ModelError};
use crate::json::{py_eq, Json, Num};
use crate::temporal::{parse_date, parse_datetime, DateTime};
use crate::types::{Property, PropertyType};

/// Whether a property with this `max_count` holds a list: no limit, or more than one value.
pub fn is_multi_valued(max_count: Option<u64>) -> bool {
    max_count.is_none_or(|most| most > 1)
}

/// A value as something comparable for its property type.
enum Parsed<'v> {
    Text(&'v str),
    Number(Num),
    Boolean(bool),
    Date(i64),
    DateTime(DateTime),
    Any,
}

fn parsed(r#type: PropertyType, value: &Value) -> Result<Parsed<'_>, String> {
    match (r#type, value) {
        (PropertyType::String, Value::String(s)) => Ok(Parsed::Text(s)),
        (PropertyType::String, _) => Err("not a string".to_string()),
        (PropertyType::Integer, Value::Number(n)) if matches!(Num::of(n), Num::Int(_)) => {
            Ok(Parsed::Number(Num::of(n)))
        }
        (PropertyType::Integer, _) => Err("not an integer".to_string()),
        (PropertyType::Float | PropertyType::Decimal, Value::Number(n)) => Ok(Parsed::Number(Num::of(n))),
        (PropertyType::Float | PropertyType::Decimal, _) => Err("not a number".to_string()),
        (PropertyType::Boolean, Value::Bool(b)) => Ok(Parsed::Boolean(*b)),
        (PropertyType::Boolean, _) => Err("not true or false".to_string()),
        (PropertyType::Date, Value::String(s)) => parse_date(s).map(Parsed::Date),
        (PropertyType::Date, _) => Err("not an ISO 8601 date string".to_string()),
        (PropertyType::Datetime, Value::String(s)) => parse_datetime(s).map(Parsed::DateTime),
        (PropertyType::Datetime, _) => Err("not an ISO 8601 date-time string".to_string()),
        (PropertyType::Json, _) => Ok(Parsed::Any),
    }
}

/// Whether `a` < `b`; an error for values that can't be ordered, like naive and zoned times.
fn below(a: &Parsed, b: &Parsed) -> Result<bool, String> {
    let order = match (a, b) {
        (Parsed::Number(x), Parsed::Number(y)) => x.cmp(y),
        (Parsed::Date(x), Parsed::Date(y)) => Some(x.cmp(y)),
        (Parsed::DateTime(x), Parsed::DateTime(y)) => {
            Some(x.cmp(*y).ok_or("can't compare offset-naive and offset-aware datetimes")?)
        }
        (Parsed::Text(x), Parsed::Text(y)) => Some(x.cmp(y)),
        (Parsed::Boolean(x), Parsed::Boolean(y)) => Some(x.cmp(y)),
        _ => return Err("the values can't be compared".to_string()),
    };
    Ok(order == Some(Ordering::Less))
}

fn parsed_below(r#type: PropertyType, a: &Value, b: &Value) -> Result<bool, String> {
    below(&parsed(r#type, a)?, &parsed(r#type, b)?)
}

fn shown(value: &Value) -> String {
    value.to_string()
}

/// Why `value` can't be one value (one element, for a multi-valued property) of `prop`, or None.
pub(crate) fn element_problem(prop: &Property, value: &Value) -> Option<String> {
    let invalid = |e: String| Some(format!("{} is not a valid {} value: {e}", shown(value), prop.r#type.as_str()));
    let parsed_value = match parsed(prop.r#type, value) {
        Ok(p) => p,
        Err(e) => return invalid(e),
    };
    if let (Some(values), Value::String(s)) = (&prop.values, value) {
        if !values.contains(s) {
            return Some(format!("{} is not one of {values:?}", shown(value)));
        }
    }
    if let Some(minimum) = &prop.minimum {
        match parsed(prop.r#type, minimum).and_then(|m| below(&parsed_value, &m)) {
            Err(e) => return invalid(e),
            Ok(true) => return Some(format!("{} is below the minimum {}", shown(value), shown(minimum))),
            Ok(false) => {}
        }
    }
    if let Some(maximum) = &prop.maximum {
        match parsed(prop.r#type, maximum).and_then(|m| below(&m, &parsed_value)) {
            Err(e) => return invalid(e),
            Ok(true) => return Some(format!("{} is above the maximum {}", shown(value), shown(maximum))),
            Ok(false) => {}
        }
    }
    None
}

/// Why `value` can't be a whole value of `prop`, as (code, reason), or None.
///
/// A multi-valued property takes a list whose length is within the counts
/// (`count_conflict` otherwise); a single-valued one takes one value.
pub(crate) fn value_problem(prop: &Property, value: &Value) -> Option<(ErrorCode, String)> {
    if !prop.multi_valued() {
        return element_problem(prop, value).map(|p| (ErrorCode::InvalidValue, p));
    }
    let Value::Array(elements) = value else {
        return Some((
            ErrorCode::InvalidValue,
            format!("{} is not a list, and the property is multi-valued", shown(value)),
        ));
    };
    let length = elements.len() as u64;
    if length < prop.least_count() || prop.max_count.is_some_and(|most| length > most) {
        let most = prop.max_count.map_or_else(|| "any number".to_string(), |m| m.to_string());
        return Some((ErrorCode::CountConflict, format!("{length} values, outside {} to {most}", prop.least_count())));
    }
    elements.iter().find_map(|e| element_problem(prop, e)).map(|p| (ErrorCode::InvalidValue, p))
}

/// Refuse a property whose facets contradict each other.
///
/// # Errors
/// `count_conflict` for `min_count` above `max_count`; `invalid_value` for
/// bounds on a type without an order, bounds the wrong way round, or a
/// `default` or `value` the facets don't allow.
pub(crate) fn check_facets(prop: &Property) -> Result<(), ModelError> {
    let at = format!("Property {:?}", prop.name);
    let fail = |code: ErrorCode, problem: String| Err(ModelError::new(code, format!("{at}: {problem}")));
    if let Some(most) = prop.max_count.filter(|most| prop.least_count() > *most) {
        return fail(ErrorCode::CountConflict, format!("min_count {} is above max_count {most}", prop.least_count()));
    }
    for (key, bound) in [("minimum", &prop.minimum), ("maximum", &prop.maximum)] {
        let Some(bound) = bound else { continue };
        if !prop.r#type.is_ordered() {
            return fail(
                ErrorCode::InvalidValue,
                format!("{key} is only allowed on an ordered type, not {:?}", prop.r#type.as_str()),
            );
        }
        if let Err(e) = parsed(prop.r#type, bound) {
            return fail(
                ErrorCode::InvalidValue,
                format!("{key} {} is not a valid {}: {e}", shown(bound), prop.r#type.as_str()),
            );
        }
    }
    if let (Some(minimum), Some(maximum)) = (&prop.minimum, &prop.maximum) {
        match parsed_below(prop.r#type, maximum, minimum) {
            Err(e) => return fail(ErrorCode::InvalidValue, e),
            Ok(true) => {
                return fail(
                    ErrorCode::InvalidValue,
                    format!("minimum {} is above maximum {}", shown(minimum), shown(maximum)),
                )
            }
            Ok(false) => {}
        }
    }
    for (key, value) in [("default", &prop.default), ("value", &prop.value)] {
        if let Some((_, problem)) = value.as_ref().and_then(|v| value_problem(prop, v)) {
            return fail(ErrorCode::InvalidValue, format!("{key} {problem}"));
        }
    }
    Ok(())
}

fn or_inherited<T: Clone>(declared: &Option<T>, inherited: &Option<T>) -> Option<T> {
    declared.clone().or_else(|| inherited.clone())
}

/// `declared`, redeclaring `inherited` in a subtype, with what it leaves unstated inherited (4.15).
///
/// `values`, the bounds, `value`, `default` and `unit` it leaves unset, a
/// least count of 0, and an empty description, synonyms, names or aliases come
/// from `inherited`. Its type, `max_count`, IRI, profiles and provenance are its own.
///
/// # Errors
/// When the inherited facets contradict the declared ones, such as an
/// inherited `value` outside the declared `values`.
pub(crate) fn refine(inherited: &Property, declared: &Property) -> Result<Property, ModelError> {
    let least = match declared.least_count() {
        0 => inherited.least_count(),
        least => least,
    };
    Property {
        values: or_inherited(&declared.values, &inherited.values),
        required: least >= 1,
        min_count: Some(least),
        minimum: or_inherited(&declared.minimum, &inherited.minimum),
        maximum: or_inherited(&declared.maximum, &inherited.maximum),
        value: or_inherited(&declared.value, &inherited.value),
        default: or_inherited(&declared.default, &inherited.default),
        unit: or_inherited(&declared.unit, &inherited.unit),
        description: if declared.description.is_empty() { &inherited.description } else { &declared.description }
            .clone(),
        synonyms: if declared.synonyms.is_empty() { &inherited.synonyms } else { &declared.synonyms }.clone(),
        names: if declared.names.is_empty() { &inherited.names } else { &declared.names }.clone(),
        aliases: if declared.aliases.is_empty() { &inherited.aliases } else { &declared.aliases }.clone(),
        ..declared.clone()
    }
    .checked()
}

/// Why `declared`, redeclaring `inherited` in a subtype, doesn't only narrow it, or None (4.15).
pub(crate) fn narrowing_problem(inherited: &Property, declared: &Property) -> Option<String> {
    if declared.r#type != inherited.r#type {
        return Some(format!(
            "changes the type from {:?} to {:?}",
            inherited.r#type.as_str(),
            declared.r#type.as_str()
        ));
    }
    if 0 < declared.least_count() && declared.least_count() < inherited.least_count() {
        return Some(format!("lowers min_count from {} to {}", inherited.least_count(), declared.least_count()));
    }
    let refined = match refine(inherited, declared) {
        Ok(refined) => refined,
        Err(e) => return Some(format!("contradicts the inherited facets: {e}")),
    };
    if let Some(values) = &inherited.values {
        if !refined.values.iter().flatten().all(|v| values.contains(v)) {
            return Some(format!("allows values beyond the inherited {values:?}"));
        }
    }
    if let Some(most) = inherited.max_count {
        if refined.max_count.is_none_or(|refined_most| refined_most > most) {
            return Some(format!("raises max_count above {most}"));
        }
    }
    // A subtype's instances are its parent's, so a list stays a list: narrowing
    // one to max_count 1 would make the same value a list or not by type.
    if inherited.multi_valued() && refined.max_count == Some(1) {
        return Some(
            "makes a multi-valued property single-valued; narrow max_count to 2 or more, or 0 to forbid it".to_string(),
        );
    }
    let bounds = (|| -> Result<Option<String>, String> {
        if let (Some(old), Some(new)) = (&inherited.minimum, &refined.minimum) {
            if parsed_below(refined.r#type, new, old)? {
                return Ok(Some(format!("lowers the minimum below {}", shown(old))));
            }
        }
        if let (Some(old), Some(new)) = (&inherited.maximum, &refined.maximum) {
            if parsed_below(refined.r#type, old, new)? {
                return Ok(Some(format!("raises the maximum above {}", shown(old))));
            }
        }
        Ok(None)
    })();
    match bounds {
        Err(e) => return Some(e),
        Ok(Some(problem)) => return Some(problem),
        Ok(None) => {}
    }
    if let Some(fixed) = &inherited.value {
        if refined.value.as_ref() != Some(fixed) {
            return Some(format!("changes the fixed value {}", shown(fixed)));
        }
    }
    None
}

/// The narrowest facets both `a` and `b` allow: a property inherited from two parents (4.7, 4.15).
///
/// Documentation and a `default` come from `a`, else `b`.
///
/// # Errors
/// Why no value satisfies both: `property_conflict`.
pub(crate) fn merge(a: &Property, b: &Property) -> Result<Property, String> {
    if a.r#type != b.r#type {
        return Err(format!("types {:?} and {:?} differ", a.r#type.as_str(), b.r#type.as_str()));
    }
    let values = match (&a.values, &b.values) {
        (Some(x), Some(y)) => {
            let both: Vec<String> = x.iter().filter(|v| y.contains(v)).cloned().collect();
            if both.is_empty() {
                return Err(format!("no value is in both {x:?} and {y:?}"));
            }
            Some(both)
        }
        (x, y) => x.clone().or_else(|| y.clone()),
    };
    let limits: Vec<u64> = [a.max_count, b.max_count].into_iter().flatten().collect();
    if a.multi_valued() != b.multi_valued() && !limits.contains(&0) {
        return Err("one declaration is multi-valued and the other single-valued".to_string());
    }
    if let (Some(x), Some(y)) = (&a.value, &b.value) {
        if !py_eq(x, y) {
            return Err(format!("fixed values {} and {} differ", shown(x), shown(y)));
        }
    }
    let minimum = tighter(a.r#type, &a.minimum, &b.minimum, false)?;
    let maximum = tighter(a.r#type, &a.maximum, &b.maximum, true)?;
    let least = a.least_count().max(b.least_count());
    Property {
        values,
        min_count: Some(least),
        required: least >= 1,
        max_count: limits.iter().min().copied(),
        minimum,
        maximum,
        value: or_inherited(&a.value, &b.value),
        default: or_inherited(&a.default, &b.default),
        unit: a.unit.clone().filter(|u| !u.is_empty()).or_else(|| b.unit.clone()),
        ..a.clone()
    }
    .checked()
    .map_err(|e| e.to_string())
}

/// Of two bounds, the one that admits less: the lower maximum (`lower`) or the higher minimum.
fn tighter(r#type: PropertyType, a: &Option<Json>, b: &Option<Json>, lower: bool) -> Result<Option<Json>, String> {
    let (Some(x), Some(y)) = (a, b) else { return Ok(or_inherited(a, b)) };
    let b_first = parsed_below(r#type, y, x)?;
    Ok(Some(if b_first == lower { y } else { x }.clone()))
}
