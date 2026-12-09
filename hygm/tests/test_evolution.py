"""Layer 6: operations, apply and diff."""

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from hygm import (
    HygmModel,
    Individual,
    ManualStrategy,
    ModelError,
    NodeType,
    Ontology,
    Property,
    Provenance,
    RelationRestriction,
    RelationType,
    setting,
    validate_model,
)
from hygm.evolution import (
    OPERATIONS,
    AddIndividual,
    AddNodeType,
    AddProperty,
    AddRelationType,
    MergeNodeTypes,
    MergeRelationTypes,
    OrderIndividuals,
    OrderNodeTypes,
    OrderProperties,
    OrderRelationTypes,
    RemoveIndividual,
    RemoveNodeType,
    RemoveProperty,
    RemoveRelationType,
    RenameNodeType,
    RenameProperty,
    RenameRelationType,
    SetAbstract,
    SetAliases,
    SetDescription,
    SetDisjointWith,
    SetEndpoints,
    SetImports,
    SetIndividual,
    SetInverse,
    SetIri,
    SetKey,
    SetNames,
    SetOntology,
    SetParents,
    SetProfile,
    SetProperty,
    SetProvenance,
    SetRelationCounts,
    SetRelationRestrictions,
    SetSymmetric,
    SetSynonyms,
    apply,
    diff,
    operation_from_mapping,
    operation_to_mapping,
)

LABELS = ("Person", "Org", "Place", "Tool", "Event", "Doc", "Team", "City")
RELATIONS = ("works_at", "lives_in", "uses", "owns", "attends", "wrote")
PROPERTIES = ("name", "age", "email", "since", "score", "code")
TYPES = ("string", "integer", "float", "boolean", "date", "json")
VALID_MODELS = Path(__file__).parent.parent / "conformance" / "model" / "valid"


def _fixture(name: str) -> HygmModel:
    return ManualStrategy().create_model(VALID_MODELS / name)


def _with_identity(profiles: dict, identity: str) -> dict:
    """`profiles` with `extraction.identity` set, leaving out `chunk`, the default a model file reader drops."""
    extraction = {k: v for k, v in profiles.get("extraction", {}).items() if k != "identity"}
    if identity != "chunk":
        extraction["identity"] = identity
    rest = {name: settings for name, settings in profiles.items() if name != "extraction"}
    return {**rest, "extraction": extraction} if extraction else rest


def _property(rng: random.Random, name: str) -> Property:
    kind = rng.choice(TYPES)
    return Property(
        name,
        type=kind,
        description=rng.choice(["", f"the {name}"]),
        required=rng.random() < 0.4,
        values=("a", "b") if kind == "string" and rng.random() < 0.2 else None,
        iri=rng.choice([None, f"http://example.org/{name}"]),
        profiles=rng.choice([{}, {"x_note": {"seen": rng.randint(0, 3)}}]),
        aliases=rng.choice([(), (f"old_{name}",)]),
        provenance=rng.choice([None, Provenance("llm", by="derivation", confidence=0.5)]),
    )


def _node(rng: random.Random, label: str, earlier: list[str]) -> NodeType:
    properties = tuple(_property(rng, name) for name in rng.sample(PROPERTIES, rng.randint(0, 3)))
    required = [p.name for p in properties if p.required]
    profiles: dict = {}
    if rng.random() < 0.3:
        profiles["learning"] = {"protected": rng.random() < 0.5}
    if rng.random() < 0.2:
        profiles["extraction"] = {"value": True}
    profiles = _with_identity(profiles, rng.choice(["global", "chunk", "span"]))
    return NodeType(
        label,
        description=rng.choice(["", f"a {label.lower()}"]),
        parents=tuple(rng.sample(earlier, rng.randint(0, min(2, len(earlier))))) if rng.random() < 0.5 else (),
        properties=properties,
        key=(rng.choice(required),) if required and rng.random() < 0.5 else (),
        iri=rng.choice([None, f"http://example.org/{label}"]),
        profiles=profiles,
        abstract=rng.random() < 0.15,
        disjoint_with=(rng.choice(earlier),) if earlier and rng.random() < 0.15 else (),
        synonyms=rng.choice([(), (f"{label.lower()}_alias",)]),
        names=rng.choice([{}, {"fr": label.upper()}]),
        relation_restrictions=(RelationRestriction(rng.choice(RELATIONS), min_count=1),) if rng.random() < 0.1 else (),
        aliases=rng.choice([(), (f"Old{label}",)]),
        provenance=rng.choice([None, Provenance("catalog", version=3), Provenance("owl", reviewed=True)]),
    )


def _node_of(model: HygmModel, label: str) -> NodeType:
    node = model.node_type(label)
    assert node is not None, label
    return node


def _relation(rng: random.Random, label: str, nodes: list[str]) -> RelationType:
    def side() -> tuple[str, ...]:
        return tuple(rng.sample(nodes, rng.randint(0, min(2, len(nodes)))))

    start, end = side(), side()
    symmetric = rng.random() < 0.1
    return RelationType(
        label,
        description=rng.choice(["", f"{label} fact"]),
        start_labels=start,
        end_labels=start if symmetric else end,
        properties=tuple(_property(rng, name) for name in rng.sample(PROPERTIES, rng.randint(0, 2))),
        iri=rng.choice([None, f"http://example.org/{label}"]),
        profiles=rng.choice([{}, {"x_weight": {"w": 1}}]),
        synonyms=rng.choice([(), (f"{label}_alias",)]),
        names=rng.choice([{}, {"en": label.replace("_", " ")}]),
        min_count=rng.choice([0, 0, 1]),
        max_count=rng.choice([None, None, 1, 3]),
        inverse_of=rng.choice(RELATIONS) if not symmetric and rng.random() < 0.1 else None,
        symmetric=symmetric,
        aliases=rng.choice([(), (f"old_{label}",)]),
        provenance=rng.choice([None, Provenance("export", by="sql2graph")]),
    )


def _model(rng: random.Random) -> HygmModel:
    """A random model that passes validate_model()."""
    while True:
        labels = rng.sample(LABELS, rng.randint(0, 6))
        nodes = [_node(rng, label, labels[:index]) for index, label in enumerate(labels)]
        relations = [_relation(rng, label, labels) for label in rng.sample(RELATIONS, rng.randint(0, 4))]
        profiles = {}
        if len(labels) >= 2 and rng.random() < 0.5:
            profiles["conversation"] = {"speaker": labels[0], "other_person": labels[1]}
        concrete = [node.label for node in nodes if not node.abstract and not node.relation_restrictions]
        individuals = [
            Individual(f"i{index}", rng.choice(concrete), iri=rng.choice([None, f"http://example.org/i{index}"]))
            for index in range(rng.randint(0, 3) if concrete else 0)
        ]
        model = HygmModel(
            node_types=tuple(nodes),
            relation_types=tuple(relations),
            profiles=profiles,
            ontology=rng.choice([None, Ontology(name="random", competency_questions=("Who works where?",))]),
            individuals=tuple(individuals),
        )
        if validate_model(model).success:
            return model


def _perturbed(rng: random.Random, model: HygmModel) -> HygmModel:
    """`model` with a few random edits, each kept only if the model stays valid."""
    edits = [
        lambda m: replace(m, node_types=tuple(rng.sample(m.node_types, len(m.node_types)))),
        lambda m: replace(m, relation_types=tuple(rng.sample(m.relation_types, len(m.relation_types)))),
        lambda m: replace(m, node_types=m.node_types[1:]),
        lambda m: replace(m, relation_types=m.relation_types[:-1]),
        lambda m: replace(m, profiles={}),
        lambda m: replace(m, ontology=None if m.ontology else Ontology(name="changed")),
        lambda m: replace(m, individuals=m.individuals[1:]),
        lambda m: replace(m, individuals=tuple(reversed(m.individuals))),
        lambda m: replace(m, individuals=tuple(replace(i, iri="http://example.org/moved") for i in m.individuals)),
    ]

    def edit_node(m: HygmModel) -> HygmModel:
        if not m.node_types:
            return m
        index = rng.randrange(len(m.node_types))
        node = m.node_types[index]
        node = rng.choice(
            [
                replace(node, description="changed"),
                replace(node, profiles=_with_identity(dict(node.profiles), rng.choice(["global", "chunk", "span"]))),
                replace(node, properties=tuple(rng.sample(node.properties, len(node.properties)))),
                replace(node, properties=node.properties[1:], key=()),
                replace(node, properties=(*node.properties, _property(rng, "extra"))),
                replace(node, profiles={"learning": {"catch_all": True}}),
                replace(node, iri=None),
                replace(node, parents=()),
                replace(node, abstract=not node.abstract),
                replace(node, disjoint_with=()),
                replace(node, synonyms=(), names={"de": node.label}),
                replace(node, relation_restrictions=()),
                replace(node, aliases=(), provenance=Provenance("modeler", reviewed=True)),
            ]
        )
        return replace(m, node_types=(*m.node_types[:index], node, *m.node_types[index + 1 :]))

    def edit_relation(m: HygmModel) -> HygmModel:
        if not m.relation_types:
            return m
        relation = rng.choice(m.relation_types)
        changed = rng.choice(
            [
                replace(relation, start_labels=(), end_labels=relation.start_labels),
                replace(relation, description="changed", profiles={}),
                replace(relation, properties=tuple(rng.sample(relation.properties, len(relation.properties)))),
                replace(relation, min_count=0, max_count=None, inverse_of=None),
                replace(relation, symmetric=False, synonyms=(), names={}),
                replace(relation, aliases=(f"was_{relation.label}",), provenance=None),
            ]
        )
        return replace(m, relation_types=tuple(changed if r is relation else r for r in m.relation_types))

    def rename(m: HygmModel) -> HygmModel:
        """A rename, which diff must find again from the alias it leaves."""
        free_labels = [label for label in LABELS if label not in m.node_labels()]
        free_relations = [label for label in RELATIONS if label not in m.relation_labels()]
        choices = []
        if m.node_types and free_labels:
            choices.append(RenameNodeType(rng.choice(m.node_types).label, rng.choice(free_labels)))
        if m.relation_types and free_relations:
            choices.append(RenameRelationType(rng.choice(m.relation_types).label, rng.choice(free_relations)))
        owners = [t for t in (*m.node_types, *m.relation_types) if t.properties]
        if owners:
            owner = rng.choice(owners)
            kind = "node" if isinstance(owner, NodeType) else "relation"
            prop = rng.choice(owner.properties)
            choices.append(RenameProperty(kind, owner.label, prop.name, f"{prop.name}_v2"))
        return apply(m, [rng.choice(choices)], validate=False) if choices else m

    edits += [edit_node, edit_node, edit_relation, rename, rename]
    for _ in range(rng.randint(1, 5)):
        candidate = rng.choice(edits)(model)
        if validate_model(candidate).success:
            model = candidate
    return model


def _pairs() -> list[tuple[HygmModel, HygmModel]]:
    rng = random.Random(704)
    conversational, shop = _fixture("v2-conversation-profiles.yaml"), _fixture("v2-shop.yaml")
    importing, individuals = _fixture("v2-imports-diamond.yaml"), _fixture("v2-individuals-imported.yaml")
    pairs = [
        (HygmModel(node_types=()), conversational),
        (conversational, HygmModel(node_types=())),
        (conversational, conversational),
        (conversational, shop),
        (_fixture("v1-identity-and-endpoints.yaml"), conversational),
        (shop, importing),
        (importing, individuals),
        (individuals, HygmModel(node_types=())),
        (_fixture("v2-relation-facets.yaml"), _fixture("v2-narrowing.yaml")),
    ]
    for _ in range(150):
        a = _model(rng)
        pairs.append((a, _model(rng)))
        pairs.append((a, _perturbed(rng, a)))
    return pairs


@pytest.mark.parametrize("a, b", _pairs())
def test_applying_the_diff_of_two_models_gives_the_second(a, b):
    operations = diff(a, b)
    imported = {i.path: i.model for i in (*a.imports, *b.imports)}

    assert apply(a, operations) == b
    assert all(
        operation_from_mapping(json.loads(json.dumps(operation_to_mapping(op))), resolver=imported.__getitem__) == op
        for op in operations
    )


def test_a_model_diffed_against_itself_is_no_operations():
    model = _model(random.Random(1))
    assert diff(model, model) == ()


def test_a_renamed_type_diffs_as_a_removal_and_an_addition():
    a = HygmModel(node_types=(NodeType("Org"),))
    b = HygmModel(node_types=(NodeType("Company"),))
    assert diff(a, b) == (RemoveNodeType("Org"), AddNodeType(NodeType("Company")))


NAME = Property("name", required=True)
EVERY_OPERATION = (
    AddNodeType(
        NodeType("Org", "a company", properties=(NAME,), key=("name",), profiles={"extraction": {"identity": "global"}})
    ),
    RemoveNodeType("Org"),
    RenameNodeType("Org", "Company"),
    MergeNodeTypes("Org", "Team"),
    AddRelationType(RelationType("works_at", "employment", ("Person",), ("Org",), properties=(Property("since"),))),
    RemoveRelationType("works_at"),
    RenameRelationType("works_at", "employed_by"),
    MergeRelationTypes("employed_by", "works_at"),
    AddProperty("node", "Org", Property("founded", "date", values=None)),
    RemoveProperty("relation", "works_at", "since"),
    RenameProperty("node", "Org", "name", "title"),
    SetProperty("node", "Org", Property("name", "string", "legal name", required=True, values=("x", "y"))),
    SetDescription("relation", "works_at", "employment"),
    SetIri("node", "Org", "http://example.org/Org"),
    SetIri("node", "Org", None),
    SetParents("Org", ("Group",)),
    SetKey("Org", ()),
    SetEndpoints("works_at", ("Person",), ()),
    SetProfile("conversation", {"speaker": "User", "other_person": "Person"}),
    SetProfile("extraction", {"identity": "span", "value": True}, "node", "Duration"),
    SetProfile("learning", None, "node", "Topic"),
    SetProfile("x_private", {"anything": [1, 2]}, "relation", "works_at", "since"),
    OrderNodeTypes(("Person", "Org")),
    OrderRelationTypes(("works_at",)),
    OrderProperties("node", "Org", ("name", "founded")),
    SetOntology(Ontology(name="shop", includes=("orders",), competency_questions=("Who ordered what?",))),
    SetOntology(None),
    SetImports(()),
    SetAbstract("Org", True),
    SetDisjointWith("Org", ("Person",)),
    SetSynonyms("relation", "works_at", ("employed_at",)),
    SetAliases("node", "Org", ("Company", "Firm")),
    SetProvenance("node", "Org", Provenance("catalog", by="hygm catalog", confidence=0.8, version=4)),
    SetProvenance("relation", "works_at", None),
    SetNames("node", "Org", {"en": "Organization", "fr": "Organisation"}),
    SetRelationRestrictions("Org", (RelationRestriction("works_at", ("Team",), 1, 2),)),
    SetRelationCounts("works_at", 0, None),
    SetInverse("works_at", "employs"),
    SetInverse("works_at", None),
    SetSymmetric("knows", True),
    AddIndividual(Individual("acme", "Org", properties={"name": "Acme"}, relations={"owns": ("x",)})),
    RemoveIndividual("acme"),
    SetIndividual(Individual("acme", "Org", iri="http://example.org/acme")),
    OrderIndividuals(("acme", "globex")),
)


def test_every_operation_survives_its_json_form():
    assert {type(op) for op in EVERY_OPERATION} == set(OPERATIONS.values())
    for op in EVERY_OPERATION:
        raw = json.loads(json.dumps(operation_to_mapping(op)))
        assert raw["op"] == op.op
        assert operation_from_mapping(raw) == op


def test_the_json_form_is_flat_and_embeds_model_file_entries():
    assert operation_to_mapping(RenameNodeType("Org", "Company")) == {
        "op": "rename_node_type",
        "label": "Org",
        "to": "Company",
    }
    assert operation_to_mapping(
        AddNodeType(NodeType("Org", "a company", profiles={"extraction": {"identity": "global"}}))
    ) == {
        "op": "add_node_type",
        "node_type": {"label": "Org", "description": "a company", "profiles": {"extraction": {"identity": "global"}}},
    }
    assert operation_to_mapping(SetProfile("learning", None, "node", "Topic")) == {
        "op": "set_profile",
        "profile": "learning",
        "settings": None,
        "kind": "node",
        "label": "Topic",
    }


@pytest.mark.parametrize(
    "raw, code",
    [
        ("rename_node_type", "invalid_format"),
        ({"label": "Org"}, "invalid_format"),
        ({"op": "split_node_type", "label": "Org"}, "unknown_operation"),
        ({"op": "remove_node_type", "label": "Org", "reason": "x"}, "unknown_key"),
        ({"op": "rename_node_type", "label": "Org"}, "invalid_format"),
        ({"op": "remove_node_type", "label": 3}, "invalid_format"),
        ({"op": "set_parents", "label": "Org", "parents": "Group"}, "invalid_format"),
        ({"op": "remove_node_type", "label": "9lives"}, "invalid_identifier"),
        ({"op": "set_description", "kind": "edge", "label": "Org", "description": ""}, "invalid_format"),
        ({"op": "add_node_type", "node_type": {"label": "Org", "description": "", "colour": "red"}}, "unknown_key"),
        (
            {"op": "add_property", "kind": "node", "label": "Org", "property": {"name": "n", "type": "x"}},
            "unknown_property_type",
        ),
        ({"op": "set_profile", "profile": "extration", "settings": {}}, "unknown_profile"),
        (
            {
                "op": "set_profile",
                "profile": "learning",
                "settings": {"protected": "yes"},
                "kind": "node",
                "label": "Org",
            },
            "invalid_profile_value",
        ),
        (
            {"op": "set_profile", "profile": "learning", "settings": {"pinned": True}, "kind": "node", "label": "Org"},
            "unknown_key",
        ),
        ({"op": "set_profile", "profile": "learning", "settings": {}, "kind": "node"}, "invalid_format"),
        ({"op": "set_profile", "profile": "conversation", "settings": {}, "label": "Org"}, "invalid_format"),
        ({"op": "set_abstract", "label": "Org", "abstract": "yes"}, "invalid_format"),
        ({"op": "set_relation_counts", "label": "r", "min_count": 2, "max_count": 1}, "count_conflict"),
        ({"op": "set_relation_counts", "label": "r", "min_count": True, "max_count": None}, "invalid_format"),
        ({"op": "set_relation_counts", "label": "r", "min_count": -1, "max_count": None}, "invalid_format"),
        ({"op": "set_names", "kind": "node", "label": "Org", "names": {"en_US": "Org"}}, "invalid_format"),
        ({"op": "set_names", "kind": "node", "label": "Org", "names": ["Org"]}, "invalid_format"),
        ({"op": "set_inverse", "label": "r", "inverse_of": "9r"}, "invalid_identifier"),
        ({"op": "set_ontology", "ontology": {"name": "x", "owner": "me"}}, "unknown_key"),
        (
            {"op": "set_relation_restrictions", "label": "Org", "relation_restrictions": [{"end_labels": []}]},
            "invalid_format",
        ),
        ({"op": "add_individual", "individual": {"id": "acme"}}, "invalid_format"),
        ({"op": "set_imports", "imports": [{"path": "a.yaml", "as": "a"}]}, "unknown_key"),
    ],
)
def test_a_malformed_operation_is_refused_with_its_code(raw, code):
    with pytest.raises(ModelError) as refused:
        operation_from_mapping(raw)
    assert refused.value.code == code


BASE = HygmModel(
    node_types=(
        NodeType("User", properties=(NAME,), key=("name",)),
        NodeType("Person"),
        NodeType("Org", properties=(NAME, Property("size", "integer"))),
        NodeType("Team", parents=("Org",)),
    ),
    relation_types=(
        RelationType("works_at", start_labels=("User", "Person"), end_labels=("Org",)),
        RelationType("employed_by", start_labels=("Person",), end_labels=("Team",)),
        RelationType("knows"),
    ),
    profiles={"conversation": {"speaker": "User", "other_person": "Person"}},
)


@pytest.mark.parametrize(
    "op, code",
    [
        (RemoveNodeType("Planet"), "unknown_type"),
        (RenameNodeType("Planet", "World"), "unknown_type"),
        (RenameNodeType("Org", "Team"), "duplicate_label"),
        (RenameNodeType("Org", "Org"), "invalid_operation"),
        (MergeNodeTypes("Org", "Org"), "invalid_operation"),
        (MergeNodeTypes("Org", "Planet"), "unknown_type"),
        (AddNodeType(NodeType("Org")), "duplicate_label"),
        (AddRelationType(RelationType("knows")), "duplicate_label"),
        (RenameRelationType("knows", "works_at"), "duplicate_label"),
        (MergeRelationTypes("likes", "knows"), "unknown_type"),
        (AddProperty("node", "Org", Property("size")), "duplicate_property"),
        (RemoveProperty("node", "Org", "colour"), "undeclared_property"),
        (RenameProperty("node", "Org", "size", "name"), "duplicate_property"),
        (SetProperty("relation", "knows", Property("since")), "undeclared_property"),
        (SetDescription("relation", "likes", ""), "unknown_type"),
        (SetProfile("x_note", {}, "node", "Org", "colour"), "undeclared_property"),
        (OrderNodeTypes(("User", "Person", "Org")), "invalid_operation"),
        (OrderProperties("node", "Org", ("size", "size")), "invalid_operation"),
        (SetAbstract("Planet", True), "unknown_type"),
        (SetRelationCounts("likes", 0, 1), "unknown_type"),
        (SetSynonyms("relation", "likes", ()), "unknown_type"),
        (RemoveIndividual("acme"), "unknown_individual"),
        (SetIndividual(Individual("acme", "Org")), "unknown_individual"),
        (OrderIndividuals(("acme",)), "invalid_operation"),
    ],
)
def test_an_operation_that_does_not_apply_is_refused_with_its_code(op, code):
    with pytest.raises(ModelError) as refused:
        apply(BASE, [op])
    assert refused.value.code == code
    assert f"({op.op})" in str(refused.value)


def test_an_individual_id_is_added_once():
    add = AddIndividual(Individual("ada", "Person"))
    with pytest.raises(ModelError) as refused:
        apply(BASE, [add, add])
    assert refused.value.code == "duplicate_individual"


def test_the_result_is_validated_once_after_every_operation():
    removed = [RemoveNodeType("Person")]
    with pytest.raises(ModelError) as refused:
        apply(BASE, removed)
    assert "undeclared_endpoint" in refused.value.codes

    fixed = [
        *removed,
        SetEndpoints("works_at", ("User",), ("Org",)),
        SetEndpoints("employed_by", (), ("Team",)),
        SetProfile("conversation", None),
    ]
    assert apply(BASE, fixed).node_labels() == ("User", "Org", "Team")
    assert apply(BASE, removed, validate=False).node_labels() == ("User", "Org", "Team")


def test_applying_leaves_the_model_it_was_given_alone():
    before = BASE
    apply(BASE, [RenameNodeType("Org", "Company")])
    assert before == BASE and BASE.node_type("Org")


def test_renaming_a_node_type_carries_through_parents_endpoints_and_profiles():
    renamed = apply(BASE, [RenameNodeType("Org", "Company"), RenameNodeType("User", "Me")])

    assert renamed.node_labels() == ("Me", "Person", "Company", "Team")
    assert _node_of(renamed, "Team").parents == ("Company",)
    assert renamed.relation_types[0].start_labels == ("Me", "Person")
    assert renamed.relation_types[0].end_labels == ("Company",)
    assert renamed.profiles == {"conversation": {"speaker": "Me", "other_person": "Person"}}


def test_renaming_a_property_carries_through_keys_and_descendants():
    model = HygmModel(
        node_types=(
            NodeType("Org", properties=(NAME,)),
            NodeType("Team", parents=("Org",), properties=(Property("name", description="team name"),)),
            NodeType("Squad", parents=("Team",), key=("name",)),
        )
    )

    renamed = apply(model, [RenameProperty("node", "Org", "name", "title")])

    assert _node_of(renamed, "Org").properties == (replace(NAME, name="title", aliases=("name",)),)
    assert _node_of(renamed, "Team").properties[0].name == "title"
    assert _node_of(renamed, "Team").properties[0].aliases == ()
    assert {p.name: p.aliases for p in renamed.properties_of("Team")} == {"title": ("name",)}
    assert _node_of(renamed, "Squad").key == ("title",)
    assert _node_of(apply(BASE, [RenameProperty("node", "User", "name", "handle")]), "User").key == ("handle",)


def test_merging_node_types_relabels_what_named_the_merged_one():
    merged = apply(BASE, [MergeNodeTypes("Team", "Org"), MergeNodeTypes("Person", "User")])

    assert merged.node_labels() == ("User", "Org")
    assert merged.relation_types[0].start_labels == ("User",)
    assert merged.relation_types[1].end_labels == ("Org",)
    assert merged.profiles == {"conversation": {"speaker": "User", "other_person": "User"}}


def test_merging_a_parent_into_its_child_drops_the_parent_rather_than_a_cycle():
    merged = apply(BASE, [MergeNodeTypes("Org", "Team")])
    assert _node_of(merged, "Team").parents == ()


def test_merging_relation_types_joins_their_endpoints():
    merged = apply(BASE, [MergeRelationTypes("employed_by", "works_at")])
    assert merged.relation_labels() == ("works_at", "knows")
    assert merged.relation_types[0].start_labels == ("User", "Person")
    assert merged.relation_types[0].end_labels == ("Org", "Team")

    into_any = apply(BASE, [MergeRelationTypes("works_at", "knows")])
    assert into_any.relation_types[-1].start_labels == ()


def test_a_node_types_extraction_profile_holds_its_identity():
    model = apply(BASE, [SetProfile("extraction", {"identity": "global", "value": True}, "node", "Org")])
    assert setting(_node_of(model, "Org").profiles, "extraction", "identity") == "global"
    assert _node_of(model, "Org").profiles == {"extraction": {"identity": "global", "value": True}}

    cleared = apply(model, [SetProfile("extraction", None, "node", "Org")])
    assert setting(_node_of(cleared, "Org").profiles, "extraction", "identity", "chunk") == "chunk"
    assert _node_of(cleared, "Org").profiles == {}


def test_structured2graph_operations_have_a_counterpart():
    """Each of structured2graph's model-level operations, said as hygm operations, on a structured2graph-shaped model."""
    model = HygmModel(
        node_types=(NodeType("Customer", properties=(Property("id", "integer"),)), NodeType("Order")),
        relation_types=(RelationType("PLACED", start_labels=("Customer",), end_labels=("Order",)),),
    )
    steps = [
        RenameNodeType("Customer", "Client"),  # change_node_label
        RenameProperty("node", "Client", "id", "client_id"),  # rename_property
        AddProperty("node", "Order", Property("total")),  # add_property
        RemoveProperty("node", "Order", "total"),  # drop_property
        RenameRelationType("PLACED", "ORDERED"),  # change_relationship_name
        AddNodeType(NodeType("Product", properties=(Property("sku"),))),  # add_node
        AddRelationType(RelationType("CONTAINS", start_labels=("Order",), end_labels=("Product",))),  # add_relationship
        SetProperty("node", "Product", Property("sku", required=True)),  # add_constraint existence
        SetKey("Product", ("sku",)),  # add_constraint unique
        SetProperty("node", "Client", Property("client_id", "string")),  # add_constraint data_type
        SetKey("Product", ()),  # drop_constraint unique
        RemoveRelationType("CONTAINS"),  # drop_relationship; drop_node drops its relationships first
        RemoveNodeType("Product"),  # drop_node
    ]

    result = apply(model, steps)

    assert result.node_labels() == ("Client", "Order")
    assert result.relation_types == (
        RelationType("ORDERED", start_labels=("Client",), end_labels=("Order",), aliases=("PLACED",)),
    )
    assert _node_of(result, "Client").aliases == ("Customer",)
    assert _node_of(result, "Client").properties == (Property("client_id", "string"),)
