"""The evolution conformance fixtures every implementation runs: apply and diff (hygm/conformance/README.md)."""

import json
from pathlib import Path

import pytest

from hygm import ManualStrategy, ModelError, model_to_json
from hygm.evolution import apply, diff, operation_from_mapping, operation_to_mapping

EVOLUTION = Path(__file__).parent.parent / "conformance" / "evolution"
VALID = sorted((EVOLUTION / "apply" / "valid").iterdir())
INVALID = sorted((EVOLUTION / "apply" / "invalid").glob("*/*"))
DIFFS = sorted((EVOLUTION / "diff").iterdir())


def _dumps(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _fixture(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _model(path: Path, relative: str):
    return ManualStrategy().create_model(path.parent / relative)


def _operations(path: Path, fixture: dict):
    # A `set_imports` path is relative to the model it changes, as that model file's own `imports` are.
    resolver = ManualStrategy().resolver(path.parent / fixture["model"])
    raw = fixture["operations"]
    return [operation_from_mapping(op, f"{path.name}[{i}]", resolver) for i, op in enumerate(raw)]


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_a_valid_apply_fixture_writes_its_expected_model(path):
    fixture = _fixture(path)
    operations = _operations(path, fixture)

    changed = apply(_model(path, fixture["model"]), operations)

    assert model_to_json(changed) == _dumps(fixture["expected"]) + "\n"


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_a_valid_apply_fixtures_operations_are_written_as_given(path):
    fixture = _fixture(path)

    written = [operation_to_mapping(op) for op in _operations(path, fixture)]

    assert _dumps(written) == _dumps(fixture["operations"])


@pytest.mark.parametrize("path", INVALID, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_an_invalid_apply_fixture_is_refused_with_its_code(path):
    fixture = _fixture(path)
    model = _model(path, fixture["model"])

    with pytest.raises(ModelError) as raised:
        apply(model, _operations(path, fixture))

    assert path.parent.name in raised.value.codes


@pytest.mark.parametrize("path", DIFFS, ids=lambda p: p.stem)
def test_a_diff_fixture_finds_its_operations_and_they_apply(path):
    fixture = _fixture(path)
    a, b = _model(path, fixture["a"]), _model(path, fixture["b"])

    operations = diff(a, b)

    assert _dumps([operation_to_mapping(op) for op in operations]) == _dumps(fixture["operations"])
    assert apply(a, operations) == b


def test_every_layer_6_code_has_an_invalid_fixture():
    assert {"unknown_operation", "invalid_operation"} <= {p.parent.name for p in INVALID}
