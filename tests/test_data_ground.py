import hashlib
import json
from fractions import Fraction

import pytest

from structural_vision.contracts import SourceScope
from structural_vision.data_ground import (
    MAX_WINDOW,
    SUPPORTED_LENSES,
    DataGround,
    DataGroundRefused,
    DataLens,
    build_ipv4_datagram,
)
from structural_vision.finite_observer import (
    FINITE_GROUND_SCHEMA,
    FiniteGroundDocument,
    FiniteGroundRefused,
)


def test_data_ground_binds_exact_bytes_and_source_scope():
    raw = b"source bytes"
    ground = DataGround.from_bytes(
        raw, source_id="fixture:bytes", revision="r3",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    assert ground.source.content_digest == hashlib.sha256(raw).hexdigest()
    assert ground.digest != DataGround.from_bytes(
        raw, source_id="fixture:bytes", revision="r3",
        scope=SourceScope.SYNTHETIC_FIXTURE,
    ).digest
    with pytest.raises(DataGroundRefused, match="does not identify"):
        DataGround(b"changed", ground.source)


def test_data_ground_enforces_the_finite_byte_window():
    with pytest.raises(DataGroundRefused, match="exceeds"):
        DataGround.from_bytes(b"x" * (MAX_WINDOW + 1))
    with pytest.raises(DataGroundRefused, match="immutable bytes"):
        DataGround.from_bytes(bytearray(b"x"))


def test_byte_lens_candidates_keep_interpretation_unselected():
    ground = DataGround.from_bytes(b"123", source_id="ambiguous")
    candidates = ground.candidate_views()
    assert tuple(candidates.candidate_views) == ("json", "opaque", "uint-be", "uint-le", "utf8")
    assert candidates.interpretation_selected is None
    assert candidates.byte_length == 3
    assert candidates.source.digest == ground.source.digest
    assert candidates.envelope_digest


def test_opaque_integer_and_utf8_lenses_verify_exact_roundtrips():
    raw = b"ABC"
    ground = DataGround.from_bytes(raw)
    opaque = ground.interpret(DataLens("opaque"))
    big = ground.interpret(DataLens("uint-be"))
    little = ground.interpret(DataLens("uint-le"))
    utf8 = ground.interpret(DataLens("utf8"))
    assert opaque.value == tuple(raw)
    assert opaque.invertible and opaque.roundtrip_verified
    assert big.value == int.from_bytes(raw, "big")
    assert little.value == int.from_bytes(raw, "little")
    assert big.invertible and big.roundtrip_verified
    assert little.invertible and little.roundtrip_verified
    assert utf8.value == "ABC" and utf8.roundtrip_verified
    assert big.contract.invertibility == "exact"


def test_lens_range_is_bounded_and_has_its_own_representation_identity():
    ground = DataGround.from_bytes(b"prefix:42:suffix")
    first = ground.interpret(DataLens("utf8", offset=7, length=2))
    second = ground.interpret(DataLens("utf8", offset=7, length=2))
    assert first.value == "42"
    assert first.representation.digest == second.representation.digest
    assert first.representation.digest != ground.interpret(
        DataLens("utf8", offset=8, length=1)
    ).representation.digest
    with pytest.raises(DataGroundRefused, match="exceeds"):
        ground.interpret(DataLens("utf8", offset=7, length=100))


def test_json_lens_uses_exact_rationals_and_retains_source_bytes():
    raw = b'{"amount": 1.25, "whole": 4, "items": [true, null, "x"]}'
    ground = DataGround.from_bytes(raw)
    view = ground.interpret(DataLens("json"))
    assert view.value["amount"] == Fraction(5, 4)
    assert view.value["whole"] == Fraction(4, 1)
    assert view.value["items"] == (True, None, "x")
    assert not view.invertible
    assert not view.roundtrip_verified
    assert view.source.content_digest == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("raw", [
    b'{"a":1,"a":2}',
    b'{"a":NaN}',
    b'{"a":Infinity}',
    b'\xef\xbb\xbf{"a":1}',
    b'{"a":"\\ud800"}',
    b'{"a":',
    b'',
])
def test_json_lens_rejects_duplicate_nonfinite_bom_surrogate_and_malformed_input(raw):
    with pytest.raises(DataGroundRefused):
        DataGround.from_bytes(raw).interpret(DataLens("json"))


def test_json_lens_enforces_depth_budget():
    raw = (b"[" * 34) + b"0" + (b"]" * 34)
    with pytest.raises(DataGroundRefused, match="depth"):
        DataGround.from_bytes(raw).interpret(DataLens("json"))


def test_ipv4_lens_checks_header_and_payload_identity():
    packet = build_ipv4_datagram(
        b"payload", source="10.0.0.1", destination="10.0.0.2", ttl=32
    )
    view = DataGround.from_bytes(packet).interpret(DataLens("ipv4-datagram"))
    assert view.value["source"] == "10.0.0.1"
    assert view.value["destination"] == "10.0.0.2"
    assert view.value["payload_length"] == len(b"payload")
    assert view.value["ttl"] == 32
    assert not view.invertible
    damaged = bytearray(packet)
    damaged[8] ^= 1
    with pytest.raises(DataGroundRefused, match="checksum"):
        DataGround.from_bytes(bytes(damaged)).interpret(DataLens("ipv4-datagram"))


def test_data_ground_to_observation_preserves_source_identity_and_offsets():
    raw = b"first window" + b"second wind"
    ground = DataGround.from_bytes(raw, source_id="fixture:source")
    observation = ground.to_observation(window_size=12)
    assert observation.source_id == ground.source.digest
    assert observation.modality == "bytes"
    assert observation.metadata["source_ref_digest"] == ground.source.digest
    assert observation.metadata["data_ground_digest"] == ground.digest
    assert len(observation.units) == 2
    assert observation.units[1].provenance.byte_start == 12


def finite_document() -> bytes:
    payload = {
        "schema": FINITE_GROUND_SCHEMA,
        "ground_id": "three-state-counter",
        "revision": "1",
        "states": ["s0", "s1", "t"],
        "actions": ["stay", "jump"],
        "transitions": {
            "s0": {"stay": "s0", "jump": "t"},
            "s1": {"stay": "s1", "jump": "t"},
            "t": {"stay": "t", "jump": "t"},
        },
        "observations": {
            "s0": {"parity": 0, "identity": "s0"},
            "s1": {"parity": 0, "identity": "s1"},
            "t": {"parity": 1, "identity": "t"},
        },
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def test_same_finite_ground_forms_different_exact_quotients_by_intention():
    raw = finite_document()
    document = FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id="finite-fixture", revision="r1")
    )
    parity = document.observe(("parity",))
    identity = document.observe(("identity",))

    assert parity.state_count == 2
    assert parity.quotient.block_of["s0"] == parity.quotient.block_of["s1"]
    assert identity.state_count == 3
    assert identity.quotient.block_of["s0"] != identity.quotient.block_of["s1"]

    assert parity.ground.digest == identity.ground.digest
    assert parity.intention.digest != identity.intention.digest
    assert parity.receipt.verify() and identity.receipt.verify()
    assert parity.receipt.source.digest == identity.receipt.source.digest
    assert parity.receipt.witnesses
    assert len(identity.receipt.witnesses) == 3
    assert parity.receipt.resources.bytes_read == len(raw)
    assert parity.quotient.verify(parity.system)
    assert identity.quotient.verify(identity.system)


def test_finite_observer_receipt_carries_shortest_distinguishing_witnesses():
    document = FiniteGroundDocument.from_data_ground(DataGround.from_bytes(finite_document()))
    result = document.observe(("identity",))
    assert result.quotient.distinguishing_word(result.system, "s0", "s1") == ()
    assert result.receipt.status.value == "exact"
    assert result.receipt.evidence_scope == "complete-finite-total-deterministic-system"


def test_finite_ground_rejects_incomplete_or_ambiguous_transition_tables():
    payload = json.loads(finite_document())
    del payload["transitions"]["s1"]["jump"]
    with pytest.raises(FiniteGroundRefused, match="every action"):
        FiniteGroundDocument.from_data_ground(
            DataGround.from_bytes(json.dumps(payload).encode())
        )

    payload = json.loads(finite_document())
    payload["transitions"]["s1"]["jump"] = "undeclared"
    with pytest.raises(FiniteGroundRefused, match="undeclared state"):
        FiniteGroundDocument.from_data_ground(
            DataGround.from_bytes(json.dumps(payload).encode())
        )


def test_finite_ground_requires_consistent_observation_fields():
    payload = json.loads(finite_document())
    del payload["observations"]["s1"]["identity"]
    with pytest.raises(FiniteGroundRefused, match="same observation fields"):
        FiniteGroundDocument.from_data_ground(
            DataGround.from_bytes(json.dumps(payload).encode())
        )


def test_finite_observer_requires_declared_nonempty_projection():
    document = FiniteGroundDocument.from_data_ground(DataGround.from_bytes(finite_document()))
    for projection in ((), ("unknown",), "parity", ("parity", "parity")):
        with pytest.raises(FiniteGroundRefused):
            document.observe(projection)


def test_finite_observer_enforces_the_declared_resource_budget():
    from structural_vision.contracts import ResourceVector

    document = FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(finite_document())
    )
    with pytest.raises(FiniteGroundRefused, match="byte-read budget"):
        document.observe(("parity",), budget=ResourceVector(bytes_read=1))


def test_finite_ground_declarations_are_immutable_after_admission():
    document = FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(finite_document())
    )
    with pytest.raises(TypeError):
        document.transitions["s0"]["stay"] = "t"
    with pytest.raises(TypeError):
        document.outputs["s0"]["parity"] = 1

    result = document.observe(("parity",))
    with pytest.raises(TypeError):
        result.quotient_payload["state_count"] = 99
    assert result.state_count == 2


def test_verified_range_locator_must_match_observed_window_length():
    from structural_vision.contracts import ContractError, SourceRef

    raw = b"1234"
    source = SourceRef.from_bytes(
        raw,
        source_id="remote-object",
        revision="object-rev",
        scope=SourceScope.VERIFIED_RANGE,
        locator={"byte_start": 10, "byte_end": 14},
    )
    assert DataGround(raw, source).source.digest == source.digest

    mismatched = SourceRef.from_bytes(
        raw,
        source_id="remote-object",
        revision="object-rev",
        scope=SourceScope.VERIFIED_RANGE,
        locator={"byte_start": 10, "byte_end": 15},
    )
    with pytest.raises(DataGroundRefused, match="locator length"):
        DataGround(raw, mismatched)


def test_candidate_lens_request_is_validated_as_a_contract():
    ground = DataGround.from_bytes(b"123")
    with pytest.raises(DataGroundRefused, match="unique"):
        ground.candidate_views(("opaque", "opaque"))
    with pytest.raises(DataGroundRefused, match="unsupported lens"):
        ground.candidate_views(("opaque", "guess"))
    with pytest.raises(DataGroundRefused, match="sequence"):
        ground.candidate_views("opaque")


def test_data_ground_observation_window_size_is_bounded():
    ground = DataGround.from_bytes(b"123")
    with pytest.raises(DataGroundRefused, match="window_size"):
        ground.to_observation(window_size=MAX_WINDOW + 1)


def test_ipv4_builder_requires_immutable_payload_bytes():
    with pytest.raises(DataGroundRefused, match="immutable bytes"):
        build_ipv4_datagram(bytearray(b"payload"))
