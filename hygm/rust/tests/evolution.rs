//! The evolution conformance fixtures (hygm/conformance/README.md): apply and diff, as the Python package runs them.
//!
//! Each test walks one fixture directory and reports every fixture that
//! fails, so one run shows the whole gap to the Python implementation.

use std::fs;
use std::path::{Path, PathBuf};

use hygm::{
    apply, diff, load_model, model_to_json, operation_from_value, operation_to_value, to_python_json, ErrorCode,
    FileImports, ModelError, Operation,
};
use serde_json::Value;

fn evolution() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../conformance/evolution")
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.expect("a readable directory entry").path())
        .collect();
    found.sort();
    found
}

fn fixture(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The model a fixture names by a path relative to itself.
fn model(path: &Path, raw: &Value, key: &str) -> Result<hygm::Model, ModelError> {
    let relative = raw[key].as_str().unwrap_or_else(|| panic!("{}: no {key:?} path", path.display()));
    load_model(path.parent().expect("a fixture directory").join(relative))
}

/// The fixture's operations; a `set_imports` path is relative to the model it changes, as that file's `imports` are.
fn operations(path: &Path, raw: &Value) -> Result<Vec<Operation>, ModelError> {
    let model = raw["model"].as_str().unwrap_or_else(|| panic!("{}: no model path", path.display()));
    let mut resolver = FileImports::new(path.parent().expect("a fixture directory").join(model));
    raw["operations"]
        .as_array()
        .unwrap_or_else(|| panic!("{}: no operations list", path.display()))
        .iter()
        .enumerate()
        .map(|(i, op)| operation_from_value(op, &format!("{}[{i}]", path.display()), Some(&mut resolver)))
        .collect()
}

fn written(operations: &[Operation]) -> String {
    to_python_json(&Value::Array(operations.iter().map(operation_to_value).collect()))
}

fn assert_none_failed(failures: Vec<String>) {
    assert!(failures.is_empty(), "{} fixture(s) failed:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_valid_apply_fixture_writes_its_expected_model() {
    let mut failures = Vec::new();
    for path in files(&evolution().join("apply/valid")) {
        let raw = fixture(&path);
        let result = model(&path, &raw, "model").and_then(|start| {
            let ops = operations(&path, &raw)?;
            if written(&ops) != to_python_json(&raw["operations"]) {
                return Err(ModelError::new(ErrorCode::InvalidFormat, "the operations don't write back as given"));
            }
            model_to_json(&apply(&start, &ops)?)
        });
        let expected = to_python_json(&raw["expected"]) + "\n";
        match result {
            Err(e) => failures.push(format!("{}: {e} {:?}", path.display(), e.codes())),
            Ok(text) if text != expected => failures.push(format!("{}: wrote\n{text}", path.display())),
            Ok(_) => {}
        }
    }
    assert_none_failed(failures);
}

#[test]
fn every_invalid_apply_fixture_is_refused_with_its_code() {
    let mut failures = Vec::new();
    for dir in files(&evolution().join("apply/invalid")) {
        let name = dir.file_name().and_then(|n| n.to_str()).expect("a code directory").to_string();
        let code = ErrorCode::parse(&name).unwrap_or_else(|| panic!("{name} is not a contract code"));
        for path in files(&dir) {
            let raw = fixture(&path);
            let start = model(&path, &raw, "model").unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            match operations(&path, &raw).and_then(|ops| apply(&start, &ops)) {
                Ok(_) => failures.push(format!("{}: applied, expected {code}", path.display())),
                Err(e) if !e.codes().contains(&code) => {
                    failures.push(format!("{}: {:?}, expected {code}: {e}", path.display(), e.codes()))
                }
                Err(_) => {}
            }
        }
    }
    assert_none_failed(failures);
}

#[test]
fn every_diff_fixture_finds_its_operations_and_they_apply() {
    let mut failures = Vec::new();
    for path in files(&evolution().join("diff")) {
        let raw = fixture(&path);
        let (a, b) = match (model(&path, &raw, "a"), model(&path, &raw, "b")) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => {
                failures.push(format!("{}: {e}", path.display()));
                continue;
            }
        };
        let ops = diff(&a, &b);
        if written(&ops) != to_python_json(&raw["operations"]) {
            failures.push(format!("{}: found\n{}", path.display(), written(&ops)));
            continue;
        }
        match apply(&a, &ops) {
            Ok(result) if result == b => {}
            Ok(_) => failures.push(format!("{}: applying the operations doesn't give b", path.display())),
            Err(e) => failures.push(format!("{}: the operations don't apply: {e}", path.display())),
        }
    }
    assert_none_failed(failures);
}
