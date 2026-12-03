//! The model conformance fixtures every reader runs (hygm/conformance/README.md).
//!
//! Each test walks one fixture directory and reports every fixture that
//! fails, so one run shows the whole gap to the Python reader.

use std::fs;
use std::path::{Path, PathBuf};

use hygm::{load_model, model_from_value, model_to_json, parse_yaml, resolved_to_json, ErrorCode, FileImports};

fn conformance() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("conformance")
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.expect("a readable directory entry").path())
        .collect();
    found.sort();
    found
}

fn assert_none_failed(failures: Vec<String>) {
    assert!(failures.is_empty(), "{} fixture(s) failed:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_valid_model_fixture_loads() {
    let failures = files(&conformance().join("model/valid"))
        .into_iter()
        .filter_map(|path| load_model(&path).err().map(|e| format!("{}: {e} {:?}", path.display(), e.codes())))
        .collect();
    assert_none_failed(failures);
}

#[test]
fn every_invalid_model_fixture_is_refused_with_its_code() {
    let mut failures = Vec::new();
    for dir in files(&conformance().join("model/invalid")) {
        let name = dir.file_name().and_then(|n| n.to_str()).expect("a code directory").to_string();
        let code = ErrorCode::parse(&name).unwrap_or_else(|| panic!("{name} is not a contract code"));
        for path in files(&dir) {
            match load_model(&path) {
                Ok(_) => failures.push(format!("{}: loaded, expected {code}", path.display())),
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
fn every_valid_model_fixture_resolves_to_its_expected_output_byte_for_byte() {
    let mut failures = Vec::new();
    for path in files(&conformance().join("model/valid")) {
        let stem = path.file_stem().and_then(|s| s.to_str()).expect("a fixture name");
        let expected_path = conformance().join("resolved/valid").join(format!("{stem}.json"));
        let expected = fs::read_to_string(&expected_path).expect("every valid model fixture has a resolved form");
        match load_model(&path).and_then(|model| resolved_to_json(&model)) {
            Err(e) => failures.push(format!("{}: {e}", path.display())),
            Ok(written) if written != expected => failures.push(format!(
                "{}: differs from {}\n{}",
                path.display(),
                expected_path.display(),
                first_difference(&written, &expected)
            )),
            Ok(_) => {}
        }
    }
    assert_none_failed(failures);
}

#[test]
fn every_valid_model_fixture_is_written_as_python_writes_it_and_reads_back_the_same() {
    let mut failures = Vec::new();
    for path in files(&conformance().join("model/valid")) {
        let stem = path.file_stem().and_then(|s| s.to_str()).expect("a fixture name");
        let expected_path = conformance().join("written").join(format!("{stem}.json"));
        let expected = fs::read_to_string(&expected_path).expect("every valid model fixture has a written form");
        let model = match load_model(&path) {
            Ok(model) => model,
            Err(e) => {
                failures.push(format!("{}: {e}", path.display()));
                continue;
            }
        };
        let written = match model_to_json(&model) {
            Ok(written) => written,
            Err(e) => {
                failures.push(format!("{}: {e}", path.display()));
                continue;
            }
        };
        if written != expected {
            failures.push(format!(
                "{}: differs from {}\n{}",
                path.display(),
                expected_path.display(),
                first_difference(&written, &expected)
            ));
            continue;
        }
        // The written `imports` paths are the fixture's own, so they resolve from the fixture's directory.
        let mut resolver = FileImports::new(&path);
        let raw = parse_yaml(&written).expect("the writer writes JSON");
        match model_from_value(&raw, "round trip", Some(&mut resolver)) {
            Ok(again) if again == model => {}
            Ok(_) => failures.push(format!("{}: reads back as a different model", path.display())),
            Err(e) => failures.push(format!("{}: doesn't read back: {e}", path.display())),
        }
    }
    assert_none_failed(failures);
}

fn first_difference(written: &str, expected: &str) -> String {
    let line = written.lines().zip(expected.lines()).position(|(a, b)| a != b);
    match line {
        Some(at) => format!(
            "  line {}: wrote {:?}, expected {:?}",
            at + 1,
            written.lines().nth(at).unwrap_or_default(),
            expected.lines().nth(at).unwrap_or_default()
        ),
        None => format!("  wrote {} lines, expected {}", written.lines().count(), expected.lines().count()),
    }
}
