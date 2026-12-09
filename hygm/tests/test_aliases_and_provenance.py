"""Aliases and provenance (docs/contract.md, 4.19): what the conformance fixtures leave implicit."""

import pytest

from hygm import (
    HygmModel,
    ModelError,
    NodeType,
    Property,
    Provenance,
    RelationType,
    model_from_mapping,
    model_to_json,
    validate_model,
)
from hygm.evolution import (
    AddNodeType,
    RemoveNodeType,
    RenameNodeType,
    RenameProperty,
    RenameRelationType,
    apply,
    diff,
)


def test_a_whole_confidence_is_written_as_a_number_with_a_fraction():
    model = model_from_mapping(
        {
            "version": 2,
            "node_types": [{"label": "Wine", "description": "", "provenance": {"source": "llm", "confidence": 1}}],
        },
        "test",
    )

    assert model.node_types[0].provenance == Provenance("llm", confidence=1.0)
    assert '"confidence": 1.0' in model_to_json(model)


@pytest.mark.parametrize("confidence", [True, "high", -0.1, 1.01])
def test_a_confidence_that_is_not_a_number_from_0_to_1_is_refused(confidence):
    with pytest.raises(ModelError) as raised:
        Provenance("llm", confidence=confidence)
    assert raised.value.codes == ("invalid_format",)


def test_a_redeclaration_keeps_its_own_provenance_and_inherits_aliases_it_leaves_unstated():
    inferred = Provenance("catalog", confidence=0.6)
    model = HygmModel(
        node_types=(
            NodeType("Wine", properties=(Property("hue", aliases=("colour",), provenance=inferred),)),
            NodeType("RedWine", parents=("Wine",), properties=(Property("hue", description="how red"),)),
        )
    )

    (hue,) = model.properties_of("RedWine")

    assert (hue.aliases, hue.provenance) == (("colour",), None)


def test_renaming_back_to_a_former_name_takes_it_out_of_the_aliases():
    model = HygmModel(node_types=(NodeType("Customer"),))

    renamed = apply(
        model,
        [
            RenameNodeType("Customer", "Client"),
            RenameNodeType("Client", "Account"),
            RenameNodeType("Account", "Client"),
        ],
    )

    assert renamed.node_types == (NodeType("Client", aliases=("Customer", "Account")),)


def test_a_rename_keeps_the_types_provenance():
    inferred = Provenance("llm", by="derivation")
    model = HygmModel(node_types=(NodeType("Customer", provenance=inferred),))

    assert apply(model, [RenameNodeType("Customer", "Client")]).node_types[0].provenance == inferred


def test_a_name_an_alias_holds_is_refused_until_the_alias_goes():
    model = apply(HygmModel(node_types=(NodeType("Customer"),)), [RenameNodeType("Customer", "Client")])

    with pytest.raises(ModelError) as raised:
        apply(model, [AddNodeType(NodeType("Customer"))])

    assert raised.value.codes == ("duplicate_name",)


def test_diff_finds_the_latest_former_name_and_renames_from_it():
    a = HygmModel(node_types=(NodeType("Customer"), NodeType("Client")))
    b = HygmModel(node_types=(NodeType("Account", aliases=("Customer", "Client")),))

    operations = diff(a, b)

    assert operations[:2] == (RenameNodeType("Client", "Account"), RemoveNodeType("Customer"))
    assert apply(a, operations) == b


def test_diff_finds_a_relation_and_its_property_renamed():
    a = HygmModel(node_types=(), relation_types=(RelationType("placed", properties=(Property("at", "datetime"),)),))
    b = HygmModel(
        node_types=(),
        relation_types=(
            RelationType(
                "ordered", aliases=("placed",), properties=(Property("placed_at", "datetime", aliases=("at",)),)
            ),
        ),
    )

    assert diff(a, b) == (
        RenameRelationType("placed", "ordered"),
        RenameProperty("relation", "ordered", "at", "placed_at"),
    )


def test_an_alias_naming_a_type_that_is_still_there_is_not_a_rename():
    a = HygmModel(node_types=(NodeType("Customer"),))
    b = HygmModel(node_types=(NodeType("Customer"), NodeType("Account", aliases=("Customer",))))

    assert not validate_model(b).success
    assert diff(a, b) == (AddNodeType(b.node_types[1]),)
