from fractions import Fraction

import pytest

from structural_vision.accumulation import (
    AccumulationPolicy,
    AccumulationRefused,
    BINARY32_FMA_ACCUMULATION,
    BINARY32_SEPARATE_ACCUMULATION,
    BINARY64_FMA_ACCUMULATION,
    BINARY64_SEPARATE_ACCUMULATION,
    EXACT_RATIONAL_ACCUMULATION,
    accumulate_dot_products,
)
from structural_vision.binary_float import IEEE_BINARY32, fraction_to_binary_bits
from structural_vision.accumulation import (
    ACCUMULATION_BINDING_SCHEMA,
    bind_accumulation_policy,
    verify_accumulation_policy_binding,
)
from structural_vision.contracts import canonical_digest
from structural_vision.neural_graph import NeuralGraphSpec, NeuralOperatorNode
from tests.test_neural_graph import valid_graph


def test_exact_rational_policy_preserves_products_and_bias_without_rounding():
    terms = (
        (Fraction(1, 3), Fraction(3, 5)),
        (Fraction(7, 11), Fraction(-2, 13)),
    )
    bias = Fraction(5, 17)
    expected = bias + sum((left * right for left, right in terms), Fraction(0))
    assert accumulate_dot_products(
        iter(terms), EXACT_RATIONAL_ACCUMULATION, bias=bias
    ) == expected


def test_binary32_fma_and_separate_product_add_have_distinct_declared_results():
    # Both operands are exact binary32 values. Their exact product is just below
    # the midpoint above 1.0. A separate product rounds to 1.0 before bias -1;
    # fused multiply-add rounds the exact product-plus-bias once.
    left = Fraction(1) + Fraction(1, 1 << 23)
    right = Fraction(1) - Fraction(1, 1 << 24)
    bias = Fraction(-1)
    terms = ((left, right),)

    fused = accumulate_dot_products(
        terms, BINARY32_FMA_ACCUMULATION, bias=bias
    )
    separate = accumulate_dot_products(
        terms, BINARY32_SEPARATE_ACCUMULATION, bias=bias
    )
    exact = accumulate_dot_products(
        terms, EXACT_RATIONAL_ACCUMULATION, bias=bias
    )

    assert exact == Fraction(1, 1 << 24) - Fraction(1, 1 << 47)
    assert fused == exact
    assert separate == 0


def test_wider_binary64_accumulator_preserves_terms_lost_by_binary32_accumulation():
    terms = (
        (Fraction(1), Fraction(1)),
        (Fraction(1, 1 << 12), Fraction(1, 1 << 12)),
        (Fraction(1, 1 << 12), Fraction(1, 1 << 12)),
    )
    binary32 = accumulate_dot_products(terms, BINARY32_FMA_ACCUMULATION)
    binary64 = accumulate_dot_products(terms, BINARY64_FMA_ACCUMULATION)

    assert binary32 == 1
    assert binary64 == Fraction(1) + Fraction(1, 1 << 23)
    assert fraction_to_binary_bits(binary32, IEEE_BINARY32) == 0x3F800000
    assert fraction_to_binary_bits(binary64, IEEE_BINARY32) == 0x3F800001


def test_accumulation_is_ordered_and_order_is_semantically_observable():
    one = Fraction(1)
    minus_one = Fraction(-1)
    tiny = Fraction(1, 1 << 24)
    first_order = ((one, one), (minus_one, one), (tiny, one))
    second_order = ((one, one), (tiny, one), (minus_one, one))

    first = accumulate_dot_products(first_order, BINARY32_FMA_ACCUMULATION)
    second = accumulate_dot_products(second_order, BINARY32_FMA_ACCUMULATION)

    assert first == tiny
    assert second == 0


def test_binary64_separate_policy_is_explicit_and_returns_a_finite_rational():
    terms = (
        (Fraction(1) + Fraction(1, 1 << 23), Fraction(1) - Fraction(1, 1 << 24)),
    )
    result = accumulate_dot_products(
        terms, BINARY64_SEPARATE_ACCUMULATION, bias=Fraction(-1)
    )
    assert result == Fraction(1, 1 << 24) - Fraction(1, 1 << 47)


def test_bias_is_rounded_into_the_accumulator_before_the_first_term():
    bias = Fraction(1) + Fraction(1, 1 << 24)
    empty = accumulate_dot_products((), BINARY32_FMA_ACCUMULATION, bias=bias)
    expected_bits = fraction_to_binary_bits(bias, IEEE_BINARY32)
    assert fraction_to_binary_bits(empty, IEEE_BINARY32) == expected_bits


def test_overflow_is_refused_and_not_converted_to_infinity():
    with pytest.raises(AccumulationRefused, match="overflows"):
        accumulate_dot_products(
            ((Fraction(1 << 128), Fraction(1)),),
            BINARY32_FMA_ACCUMULATION,
        )


def test_accumulation_policy_rejects_contradictory_descriptions():
    with pytest.raises(ValueError, match="exact accumulator"):
        AccumulationPolicy(None, "fused")
    with pytest.raises(ValueError, match="floating accumulator"):
        AccumulationPolicy(IEEE_BINARY32, "exact")
    with pytest.raises(ValueError, match="provided-order"):
        AccumulationPolicy(IEEE_BINARY32, "fused", "unordered")


def test_accumulation_rejects_non_rational_or_malformed_terms():
    with pytest.raises(TypeError, match="Fractions"):
        accumulate_dot_products(((1.0, Fraction(1)),), EXACT_RATIONAL_ACCUMULATION)
    with pytest.raises(TypeError, match="exactly two"):
        accumulate_dot_products(((Fraction(1),),), EXACT_RATIONAL_ACCUMULATION)
    with pytest.raises(TypeError, match="bias"):
        accumulate_dot_products((), EXACT_RATIONAL_ACCUMULATION, bias=1.0)
    with pytest.raises(TypeError, match="AccumulationPolicy"):
        accumulate_dot_products((), "f32")


def test_empty_exact_accumulation_returns_the_exact_bias():
    bias = Fraction(1, 7)
    assert accumulate_dot_products((), EXACT_RATIONAL_ACCUMULATION, bias=bias) == bias


def test_policy_ids_are_canonical_and_derived_from_the_declared_format_and_mode():
    assert EXACT_RATIONAL_ACCUMULATION.policy_id.endswith(
        "exact-rational.input-order.v1"
    )
    assert BINARY32_FMA_ACCUMULATION.policy_id.endswith(
        "binary32-fma.input-order.v1"
    )
    assert BINARY32_SEPARATE_ACCUMULATION.policy_id.endswith(
        "binary32-separate.input-order.v1"
    )
    assert BINARY64_FMA_ACCUMULATION.policy_id.endswith(
        "binary64-fma.input-order.v1"
    )
    assert BINARY64_SEPARATE_ACCUMULATION.policy_id.endswith(
        "binary64-separate.input-order.v1"
    )


def test_accumulation_policy_binding_changes_node_and_graph_identity():
    graph = valid_graph()
    original_node = graph.nodes[0]
    bound_node = bind_accumulation_policy(
        original_node, BINARY32_FMA_ACCUMULATION
    )
    rebound_graph = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=(bound_node, graph.nodes[1]),
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )

    assert bound_node.digest != original_node.digest
    assert rebound_graph.digest != graph.digest
    assert bound_node.semantics_id.startswith(
        original_node.semantics_id + ".accumulation."
    )
    assert verify_accumulation_policy_binding(bound_node) == (
        BINARY32_FMA_ACCUMULATION
    )


def test_accumulation_policy_binding_is_policy_specific_and_canonical():
    graph = valid_graph()
    node = graph.nodes[0]
    fma = bind_accumulation_policy(node, BINARY32_FMA_ACCUMULATION)
    separate = bind_accumulation_policy(node, BINARY32_SEPARATE_ACCUMULATION)

    assert fma.semantics_id != separate.semantics_id
    assert fma.digest != separate.digest
    assert (
        verify_accumulation_policy_binding(fma).policy_id
        != verify_accumulation_policy_binding(separate).policy_id
    )


def test_accumulation_policy_binding_rejects_unresolved_or_non_linear_nodes():
    graph = valid_graph()
    unresolved = NeuralOperatorNode(
        node_id=graph.nodes[0].node_id,
        operation=graph.nodes[0].operation,
        semantics_id=graph.nodes[0].semantics_id,
        semantics_status="unresolved",
        inputs=graph.nodes[0].inputs,
        outputs=graph.nodes[0].outputs,
        attributes=graph.nodes[0].attributes,
        version=graph.nodes[0].version,
    )
    with pytest.raises(AccumulationRefused, match="declared linear"):
        bind_accumulation_policy(unresolved, BINARY32_FMA_ACCUMULATION)
    with pytest.raises(AccumulationRefused, match="declared linear"):
        bind_accumulation_policy(graph.nodes[1], BINARY32_FMA_ACCUMULATION)


def test_accumulation_policy_binding_rejects_double_binding():
    graph = valid_graph()
    bound = bind_accumulation_policy(
        graph.nodes[0], BINARY32_FMA_ACCUMULATION
    )
    with pytest.raises(AccumulationRefused, match="already contains"):
        bind_accumulation_policy(bound, BINARY64_FMA_ACCUMULATION)


def test_accumulation_policy_binding_verifier_rejects_semantics_id_tampering():
    graph = valid_graph()
    bound = bind_accumulation_policy(
        graph.nodes[0], BINARY32_FMA_ACCUMULATION
    )
    base_semantics = bound.attributes["accumulation_binding"][
        "operator_semantics_id"
    ]
    tampered = NeuralOperatorNode(
        node_id=bound.node_id,
        operation=bound.operation,
        semantics_id=base_semantics,
        semantics_status=bound.semantics_status,
        inputs=bound.inputs,
        outputs=bound.outputs,
        attributes=bound.attributes,
        version=bound.version,
    )
    with pytest.raises(AccumulationRefused, match="does not bind"):
        verify_accumulation_policy_binding(tampered)


def test_accumulation_policy_binding_verifier_rejects_digest_tampering():
    graph = valid_graph()
    bound = bind_accumulation_policy(
        graph.nodes[0], BINARY32_FMA_ACCUMULATION
    )
    attributes = dict(bound.attributes)
    binding = dict(attributes["accumulation_binding"])
    binding["digest"] = "0" * 64
    attributes["accumulation_binding"] = binding
    tampered = NeuralOperatorNode(
        node_id=bound.node_id,
        operation=bound.operation,
        semantics_id=bound.semantics_id,
        semantics_status=bound.semantics_status,
        inputs=bound.inputs,
        outputs=bound.outputs,
        attributes=attributes,
        version=bound.version,
    )
    with pytest.raises(AccumulationRefused, match="digest mismatch"):
        verify_accumulation_policy_binding(tampered)


def test_accumulation_policy_binding_verifier_rejects_unknown_policy_ids():
    graph = valid_graph()
    original = graph.nodes[0]
    core = {
        "schema": ACCUMULATION_BINDING_SCHEMA,
        "operator_semantics_id": original.semantics_id,
        "policy_id": "structural-vision.accumulation.unknown.input-order.v1",
    }
    digest = canonical_digest(ACCUMULATION_BINDING_SCHEMA, core)
    attributes = dict(original.attributes)
    attributes["accumulation_binding"] = {**core, "digest": digest}
    unknown_node = NeuralOperatorNode(
        node_id=original.node_id,
        operation=original.operation,
        semantics_id=f"{original.semantics_id}.accumulation.{digest}",
        semantics_status=original.semantics_status,
        inputs=original.inputs,
        outputs=original.outputs,
        attributes=attributes,
        version=original.version,
    )
    with pytest.raises(AccumulationRefused, match="unknown accumulation policy"):
        verify_accumulation_policy_binding(unknown_node)
