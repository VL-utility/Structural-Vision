import hashlib

import pytest

from structural_vision.contracts import (
    ContractError,
    EpistemicStatus,
    GroundRef,
    GroundSpec,
    LensSpec,
    ObservationReceipt,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SourceRef,
    SourceScope,
    canonical_bytes,
    canonical_digest,
)


def source_ref(*, data=b"payload", scope=SourceScope.COMPLETE_INLINE_BYTES):
    return SourceRef.from_bytes(
        data,
        source_id="fixture:one",
        revision="r1",
        scope=scope,
        locator=(
            {"byte_start": 0, "byte_end": len(data)}
            if scope is SourceScope.VERIFIED_RANGE
            else {}
        ),
        provenance={"adapter": "test"},
    )


def ground_spec():
    return GroundSpec(
        ground_id="finite-counter",
        revision="g1",
        language="finite-moore.v1",
        state_space={"states": ["a", "b"], "actions": ["stay", "flip"]},
        transitions=("total-deterministic",),
        invariants=("state-in-domain",),
        observers=("parity", "identity"),
        cost_model={"navigation": "unit-step"},
        evidence={"scope": "finite-fixture"},
    )


def intention(subject=None, ground=None, budget=None):
    ground = ground or ground_spec().ref
    subject = subject or source_ref()
    return ObserverIntention(
        ground=ground,
        subject=subject,
        task="observe-future-equivalence",
        observation={"kind": "finite-output", "field": "parity"},
        coordinate_domain="action-word.v1",
        projection=("parity",),
        action_alphabet=("stay", "flip"),
        horizon=8,
        budget=budget or ResourceVector(compute_ops=100, verification_ops=100),
        authority_requirements=("read-source",),
    )


def test_canonical_digest_is_independent_of_mapping_insertion_order():
    left = {"b": 2, "a": {"y": [1, 2], "x": True}}
    right = {"a": {"x": True, "y": (1, 2)}, "b": 2}
    assert canonical_bytes(left) == canonical_bytes(right)
    assert canonical_digest("test.v1", left) == canonical_digest("test.v1", right)


@pytest.mark.parametrize("value", [
    {"not-finite": float("nan")},
    {"not-finite": float("inf")},
    {1: "non-string key"},
    {"nested": object()},
])
def test_canonicalization_rejects_ambiguous_or_non_json_values(value):
    with pytest.raises(ContractError):
        canonical_bytes(value)


def test_source_ref_binds_bytes_scope_and_provenance():
    complete = source_ref(data=b"same")
    fixture = source_ref(data=b"same", scope=SourceScope.SYNTHETIC_FIXTURE)
    changed = source_ref(data=b"changed")
    assert complete.content_digest == hashlib.sha256(b"same").hexdigest()
    assert complete.digest != fixture.digest
    assert complete.digest != changed.digest


def test_verified_range_requires_a_byte_locator():
    with pytest.raises(ContractError, match="verified-range"):
        SourceRef(
            "remote-object", "rev-4", hashlib.sha256(b"x").hexdigest(),
            SourceScope.VERIFIED_RANGE,
        )
    valid = source_ref(data=b"range", scope=SourceScope.VERIFIED_RANGE)
    assert valid.locator["byte_start"] == 0


def test_source_ref_nested_metadata_is_frozen():
    locator = {"range": {"start": 0, "labels": ["a", "b"]}}
    reference = SourceRef(
        "s", "r", hashlib.sha256(b"x").hexdigest(),
        SourceScope.COMPLETE_OBJECT, locator=locator,
    )
    original_digest = reference.digest
    locator["range"]["start"] = 50
    locator["range"]["labels"].append("c")
    assert reference.digest == original_digest
    with pytest.raises(TypeError):
        reference.locator["new"] = "mutation"
    with pytest.raises(TypeError):
        reference.locator["range"]["start"] = 2


def test_ground_spec_is_content_addressed_and_immutable():
    state_space = {"states": ["a", "b"]}
    first = GroundSpec(
        "g", "r1", "finite", state_space,
        ("step",), ("total",), ("read",),
    )
    state_space["states"].append("c")
    second = GroundSpec(
        "g", "r1", "finite", {"states": ["a", "b"]},
        ("step",), ("total",), ("read",),
    )
    revision = GroundSpec(
        "g", "r2", "finite", {"states": ["a", "b"]},
        ("step",), ("total",), ("read",),
    )
    assert first.digest == second.digest
    assert first.digest != revision.digest
    assert first.ref.spec_digest == first.digest
    assert first.state_space["states"] == ("a", "b")


def test_ground_requires_an_observer_and_unique_contract_labels():
    with pytest.raises(ContractError, match="at least one observer"):
        GroundSpec("g", "r", "finite", {}, (), (), ())
    with pytest.raises(ContractError, match="unique"):
        GroundSpec("g", "r", "finite", {}, (), (), ("read", "read"))
    with pytest.raises(ContractError, match="sequence"):
        GroundSpec("g", "r", "finite", {}, "step", (), ("read",))


def test_lens_spec_binds_mapping_context_and_observation_contract():
    lens = LensSpec(
        lens_id="utf8",
        revision="1",
        source_schema="bytes.v1",
        target_schema="unicode.v1",
        mapping={"decoder": "utf-8", "errors": "strict"},
        observation_contract={"roundtrip": "exact"},
        context={"normalization": "none"},
        invertibility="exact",
    )
    changed = LensSpec(
        lens_id="utf8",
        revision="1",
        source_schema="bytes.v1",
        target_schema="unicode.v1",
        mapping={"decoder": "utf-8", "errors": "strict"},
        observation_contract={"roundtrip": "exact"},
        context={"normalization": "NFC"},
        invertibility="exact",
    )
    assert lens.digest != changed.digest
    with pytest.raises(TypeError):
        lens.mapping["decoder"] = "latin-1"
    with pytest.raises(ContractError, match="invertibility"):
        LensSpec("bad", "1", "a", "b", {}, {}, invertibility="guessed")


def test_resource_vector_keeps_dimensions_separate():
    measured = ResourceVector(latency_ns=10, compute_ops=50, bytes_read=100)
    ceiling = ResourceVector(latency_ns=10, compute_ops=100, bytes_read=100)
    too_small = ResourceVector(latency_ns=9, compute_ops=100, bytes_read=100)
    assert measured.within(ceiling)
    assert not measured.within(too_small)
    with pytest.raises(ContractError, match="non-negative integer"):
        ResourceVector(compute_ops=-1)
    with pytest.raises(ContractError, match="non-negative integer"):
        ResourceVector(compute_ops=True)


def test_observer_intention_binds_ground_subject_projection_and_budget():
    base = intention()
    different_projection = ObserverIntention(
        ground=base.ground,
        subject=base.subject,
        task=base.task,
        observation=base.observation,
        coordinate_domain=base.coordinate_domain,
        projection=("identity",),
        action_alphabet=base.action_alphabet,
        horizon=base.horizon,
        budget=base.budget,
        authority_requirements=base.authority_requirements,
    )
    assert base.digest != different_projection.digest
    assert base.digest == intention().digest
    with pytest.raises(ContractError, match="horizon"):
        ObserverIntention(
            ground=base.ground, subject=base.subject, task="x",
            observation={}, coordinate_domain="ticks", horizon=-1,
        )
    with pytest.raises(ContractError, match="sequence"):
        ObserverIntention(
            ground=base.ground, subject=base.subject, task="x",
            observation={}, coordinate_domain="ticks", projection="parity",
        )


def test_observation_receipt_binds_result_realizer_and_exact_contracts():
    source = source_ref()
    ground = ground_spec()
    request = intention(subject=source, ground=ground.ref)
    representation = RepresentationRef.from_payload(
        "finite-observation", "1", {"outputs": ["even", "odd"]}
    )
    realizer = RealizerSpec(
        "python-reference", "0.0.3", ("finite-quotient", "replay-verification")
    )
    output_digest = canonical_digest("test.output.v1", {"classes": 2})
    receipt = ObservationReceipt(
        source=source,
        representation=representation,
        ground=ground.ref,
        intention=request,
        realizer=realizer,
        status=EpistemicStatus.EXACT,
        output_digest=output_digest,
        evidence_scope="complete-finite-fixture",
        witnesses=(canonical_digest("test.witness.v1", {"pair": ["a", "b"]}),),
        resources=ResourceVector(compute_ops=25, verification_ops=10),
        metadata={"test": "observer quotient"},
    )
    assert receipt.verify()
    assert receipt.receipt_digest == canonical_digest(
        ObservationReceipt.SCHEMA, receipt.payload_dict()
    )
    assert receipt.to_dict()["status"] == "exact"


def test_receipt_rejects_source_or_ground_identity_substitution():
    source = source_ref()
    ground = ground_spec()
    request = intention(subject=source, ground=ground.ref)
    representation = RepresentationRef.from_payload("view", "1", {"x": 1})
    realizer = RealizerSpec("ref", "1", ())
    fields = dict(
        source=source,
        representation=representation,
        ground=ground.ref,
        intention=request,
        realizer=realizer,
        status=EpistemicStatus.BOUNDED,
        output_digest=canonical_digest("test.output", {"value": 1}),
        evidence_scope="finite-horizon",
    )
    with pytest.raises(ContractError, match="source"):
        ObservationReceipt(**{**fields, "source": source_ref(data=b"other")})
    other_ground = GroundSpec(
        "other", "1", "finite", {}, (), (), ("parity",)
    )
    with pytest.raises(ContractError, match="Ground"):
        ObservationReceipt(**{**fields, "ground": other_ground.ref})


def test_receipt_digest_is_checked_when_deserializing():
    source = source_ref()
    ground = ground_spec()
    request = intention(subject=source, ground=ground.ref)
    receipt = ObservationReceipt(
        source=source,
        representation=RepresentationRef.from_payload("view", "1", {"v": 1}),
        ground=ground.ref,
        intention=request,
        realizer=RealizerSpec("ref", "1", ("observe",)),
        status=EpistemicStatus.HEURISTIC,
        output_digest=canonical_digest("output", {"v": 1}),
        evidence_scope="held-out-sample",
    )
    with pytest.raises(ContractError, match="receipt_digest"):
        ObservationReceipt(
            source=source,
            representation=receipt.representation,
            ground=ground.ref,
            intention=request,
            realizer=receipt.realizer,
            status=receipt.status,
            output_digest=receipt.output_digest,
            evidence_scope=receipt.evidence_scope,
            receipt_digest="0" * 64,
        )
