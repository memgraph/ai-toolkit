//! JSON values as the Python reader sees them: its equality, its YAML input and its `json.dumps` output.
//!
//! Byte-identical resolved output (docs/contract.md, 4.18) means writing JSON
//! exactly as Python's `json.dumps(indent=2, ensure_ascii=False)` does,
//! floats in `repr` form included.

use std::cmp::Ordering;
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_traits::FromPrimitive;
use serde_json::{Map, Number, Value};
use yaml_rust2::{Yaml, YamlLoader};

/// A JSON value that compares as Python compares the value it parsed into:
/// `1 == 1.0 == true`, and maps regardless of key order.
#[derive(Debug, Clone)]
pub struct Json(pub Value);

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        py_eq(&self.0, &other.0)
    }
}

impl std::ops::Deref for Json {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.0
    }
}

/// A number as Python holds it: an int of any size, or a float.
#[derive(Debug, Clone)]
pub(crate) enum Num {
    Int(BigInt),
    Float(f64),
}

impl Num {
    /// The number as Python parses its text: an int when it has no fraction or exponent.
    pub(crate) fn of(number: &Number) -> Num {
        let text = number.to_string();
        if !text.contains(['.', 'e', 'E']) {
            if let Ok(int) = text.parse::<BigInt>() {
                return Num::Int(int);
            }
        }
        Num::Float(number.as_f64().unwrap_or(f64::NAN))
    }

    /// Python's exact ordering: an int and a float compare by value, never by rounding the int to a float.
    pub(crate) fn cmp(&self, other: &Num) -> Option<Ordering> {
        match (self, other) {
            (Num::Int(a), Num::Int(b)) => Some(a.cmp(b)),
            (Num::Float(a), Num::Float(b)) => a.partial_cmp(b),
            (Num::Int(a), Num::Float(b)) => int_float_cmp(a, *b),
            (Num::Float(a), Num::Int(b)) => int_float_cmp(b, *a).map(Ordering::reverse),
        }
    }
}

fn int_float_cmp(int: &BigInt, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float.is_infinite() {
        return Some(if float > 0.0 { Ordering::Less } else { Ordering::Greater });
    }
    let floor = float.floor();
    // A finite float with no fraction converts to an int exactly.
    let whole = BigInt::from_f64(floor)?;
    Some(match int.cmp(&whole) {
        Ordering::Equal if float > floor => Ordering::Less,
        ordering => ordering,
    })
}

/// Python treats `True` as the int 1 when comparing it to a number.
fn numeric(value: &Value) -> Option<Num> {
    match value {
        Value::Bool(b) => Some(Num::Int(BigInt::from(u8::from(*b)))),
        Value::Number(n) => Some(Num::of(n)),
        _ => None,
    }
}

/// Whether Python's `==` holds between the values `a` and `b` parse into.
pub fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => match (numeric(a), numeric(b)) {
            (Some(x), Some(y)) => x.cmp(&y) == Some(Ordering::Equal),
            _ => false,
        },
    }
}

/// Parse YAML (and so JSON) text into one JSON value.
///
/// YAML 1.2's core schema, where Python's reader uses YAML 1.1: they differ
/// on plain scalars such as `yes`, `on` or an unquoted date, which the
/// conformance fixtures avoid (hygm/conformance/README.md).
///
/// # Errors
/// A message when the text isn't YAML or holds more than one document.
pub fn parse_yaml(text: &str) -> Result<Value, String> {
    let documents = YamlLoader::load_from_str(text).map_err(|e| e.to_string())?;
    match documents.as_slice() {
        [] => Ok(Value::Null),
        [document] => Ok(from_yaml(document)),
        _ => Err("expected a single document, found several".to_string()),
    }
}

fn from_yaml(yaml: &Yaml) -> Value {
    match yaml {
        Yaml::Null | Yaml::BadValue | Yaml::Alias(_) => Value::Null,
        Yaml::Boolean(b) => Value::Bool(*b),
        Yaml::Integer(i) => Value::from(*i),
        Yaml::Real(text) if is_integer_literal(text) => big_integer(text),
        Yaml::Real(_) => yaml
            .as_f64()
            .and_then(Number::from_f64)
            .map_or_else(|| Value::String(yaml_scalar_text(yaml)), Value::Number),
        Yaml::String(s) => Value::String(s.clone()),
        Yaml::Array(items) => Value::Array(items.iter().map(from_yaml).collect()),
        Yaml::Hash(entries) => {
            Value::Object(entries.iter().map(|(k, v)| (yaml_scalar_text(k), from_yaml(v))).collect::<Map<_, _>>())
        }
    }
}

/// A decimal integer too large for the YAML parser's i64, which hands it over as a float's text.
fn is_integer_literal(text: &str) -> bool {
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Python reads an integer of any size exactly; so does this, through serde_json's arbitrary precision.
fn big_integer(text: &str) -> Value {
    let int: BigInt = text.strip_prefix('+').unwrap_or(text).parse().expect("checked by is_integer_literal");
    Value::Number(int.to_string().parse().expect("an integer's digits are a JSON number"))
}

/// A mapping key as text: JSON keys are strings, and a non-string key fails
/// every check a string key would, as an identifier or a language tag.
fn yaml_scalar_text(yaml: &Yaml) -> String {
    match yaml {
        Yaml::String(s) | Yaml::Real(s) => s.clone(),
        Yaml::Integer(i) => i.to_string(),
        Yaml::Boolean(b) => b.to_string(),
        _ => "null".to_string(),
    }
}

/// `value` as Python's `json.dumps(value, indent=2, ensure_ascii=False)` writes it.
pub fn to_python_json(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value, 0);
    out
}

fn write_value(out: &mut String, value: &Value, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match Num::of(n) {
            Num::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Num::Float(f) => out.push_str(&float_repr(f)),
        },
        Value::String(s) => write_string(out, s),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                out.push_str(if index == 0 { "\n" } else { ",\n" });
                indent(out, depth + 1);
                write_value(out, item, depth + 1);
            }
            out.push('\n');
            indent(out, depth);
            out.push(']');
        }
        Value::Object(entries) if entries.is_empty() => out.push_str("{}"),
        Value::Object(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                out.push_str(if index == 0 { "\n" } else { ",\n" });
                indent(out, depth + 1);
                write_string(out, key);
                out.push_str(": ");
                write_value(out, item, depth + 1);
            }
            out.push('\n');
            indent(out, depth);
            out.push('}');
        }
    }
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `f` as Python's `repr(float)`: the shortest digits that round-trip, in
/// positional form unless the exponent is below -4 or at least 16.
pub(crate) fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let scientific = format!("{f:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("{:e} always writes an exponent");
    let exponent: i32 = exponent.parse().expect("{:e} writes an integer exponent");
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::from(if negative { "-" } else { "" });
    if !(-4..16).contains(&exponent) {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs());
    } else if exponent < 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-exponent - 1) as usize));
        out.push_str(&digits);
    } else {
        let point = exponent as usize + 1;
        if digits.len() <= point {
            out.push_str(&digits);
            out.push_str(&"0".repeat(point - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..point]);
            out.push('.');
            out.push_str(&digits[point..]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_are_written_as_python_reprs_them() {
        let cases = [
            (22.5, "22.5"),
            (100.0, "100.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123456789012345.6, "123456789012345.6"),
            (-0.5, "-0.5"),
            (-0.0, "-0.0"),
            (1e100, "1e+100"),
        ];
        for (f, expected) in cases {
            assert_eq!(float_repr(f), expected, "{f}");
        }
    }

    #[test]
    fn output_matches_python_json_dumps_with_indent_2() {
        let value = json!({"a": [1, 2.0, "é\n\u{1}"], "b": {}, "c": [], "d": {"e": null, "f": true}});
        assert_eq!(
            to_python_json(&value),
            "{\n  \"a\": [\n    1,\n    2.0,\n    \"é\\n\\u0001\"\n  ],\n  \"b\": {},\n  \"c\": [],\n  \"d\": {\n    \"e\": null,\n    \"f\": true\n  }\n}"
        );
    }

    #[test]
    fn equality_follows_python() {
        assert!(py_eq(&json!(1), &json!(1.0)));
        assert!(py_eq(&json!(true), &json!(1)));
        assert!(!py_eq(&json!("1"), &json!(1)));
        assert!(py_eq(&json!({"a": 1, "b": 2}), &json!({"b": 2, "a": 1})));
        assert!(!py_eq(&json!([1, 2]), &json!([2, 1])));
    }
}
