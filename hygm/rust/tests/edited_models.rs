//! A loaded model's fields are public, so whoever edits one must still get every problem from the gate.

use hygm::{model_from_value, parse_yaml, resolve_model, validate_model, ErrorCode, Json, Model};
use serde_json::json;

fn wine() -> Model {
    let raw = parse_yaml(
        "version: 2
node_types:
  - label: Wine
    description: a wine
    properties: [{name: vintage, type: integer, minimum: 1900, maximum: 2100}]
",
    )
    .expect("the model is YAML");
    model_from_value(&raw, "wine", None).expect("the model is valid")
}

fn codes(model: &Model) -> Vec<ErrorCode> {
    validate_model(model).into_iter().map(|issue| issue.code).collect()
}

#[test]
fn a_label_edited_into_an_invalid_identifier_fails_the_gate() {
    let mut model = wine();
    model.node_types[0].label = "invalid label".to_string();
    assert_eq!(codes(&model), [ErrorCode::InvalidIdentifier]);
    assert!(resolve_model(&model).is_err());
}

#[test]
fn a_minimum_edited_above_the_maximum_fails_the_gate() {
    let mut model = wine();
    model.node_types[0].properties[0].minimum = Some(Json(json!(2200)));
    assert_eq!(codes(&model), [ErrorCode::InvalidValue]);
    assert!(resolve_model(&model).is_err());
}
