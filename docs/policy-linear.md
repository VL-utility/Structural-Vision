# Graph-bound policy linear reference execution

A `PolicyLinearPlan` executes one row-major F32 linear node whose accumulation law is explicitly bound into its neural graph identity. The plan binds the graph, node, policy, input value, parameter descriptors, and complete tensor source streams. It is a source-bound reference executor, not a framework or accelerator backend.

## Admission

The selected node must:
- be a declared `linear` node with one F32 activation output;
- carry a valid `accumulation_binding` produced by `bind_accumulation_policy`;
- preserve the exact base operator law `structural-vision.operator.linear.row-major-f32.v1`;
- retain only the supported `transpose=false` attribute after removing the binding record;
- consume a rank-1 F32 graph input and a rank-2 F32 weight tensor;
- optionally consume a rank-1 F32 bias vector;
- bind every parameter descriptor and model file to the same ModelGround;
- fit one weight row, the input vector, optional bias vector, and output vector inside the declared bounded read/materialization ceilings.

An existing F32/BF16/F16 exact-linear node is not admitted by this plan. It keeps its original exact-rational dot-product semantics and realizer contract.

## Execution

The executor reads the input bytes from the request's `DataGround`, decodes those finite F32 values as exact rational numbers, and reads one complete weight row from the `TensorWindowStream` at a time. It invokes the graph-bound policy over the features in node input order. The optional bias initializes the accumulator. The final represented accumulator value is converted once to F32 using the shared exact round-to-nearest, ties-to-even codec.

The initial policy catalog contains:
- exact rational accumulation with no intermediate rounding;
- binary32 fused multiply-add;
- binary32 separately rounded product and addition;
- binary64 fused multiply-add;
- binary64 separately rounded product and addition.

The output payload binds the request input source and data digest, ModelGround-backed graph and node identities, accumulation policy ID, complete weight and bias stream digests, output value ID, F32 shape, output bytes, and output SHA-256. The observation receipt binds the same intention and model Ground, with bounded evidence scope.

## Independent verification

`PolicyLinearVerifier` does not call `accumulate_dot_products`. It independently repeats the ordered policy transitions from exact rational input values, using the shared finite-format codec only for individual rounding and decoding steps. It reconstructs the full expected output payload and validates the payload digest, receipt, graph Ground, representation, policy ID, and source-bound plan identity.

The candidate and verifier are separate implementations of the policy iteration. The result is still a local reference computation over caller-supplied observed-range bytes; it is not a proof that a separate runtime, framework, GPU, TPU, or accelerator uses the same policy.

## Evidence boundary

- Complete tensor windows provide exact range coverage and byte identities. They remain observed-range evidence unless their acquisition SourceRefs carry stronger verified scope.
- The receipt status is `BOUNDED`, and parameter provenance remains `observed-range`.
- The implementation reports `runtime_qualification=reference-only`.
- The resource vector measures actual executor latency and bytes/operations from the declared plan only as previously defined by the local resource model; memory is a bounded working-set estimate, not a profiled peak.
- Framework/device differential comparison is a separate outstanding qualification task.

## Example

```python
from structural_vision import (
    BINARY32_FMA_ACCUMULATION,
    POLICY_LINEAR_OPERATION,
    PolicyLinearPlan,
    PolicyLinearRealizer,
    PolicyLinearVerifier,
    RealizerRegistry,
    bind_accumulation_policy,
)

# graph is built from one pinned ModelGround and contains a row-major F32
# linear node whose semantics ID is POLICY_LINEAR_BASE_SEMANTICS.
base_node = graph.nodes[0]
bound_node = bind_accumulation_policy(base_node, BINARY32_FMA_ACCUMULATION)
bound_graph = replace_graph_node(graph, bound_node)  # rebuild immutable NeuralGraphSpec

plan = PolicyLinearPlan(
    bound_graph,
    node_id=bound_node.node_id,
    weight_stream=weight_stream,
    bias_stream=bias_stream,
)
intention = make_intention(
    operation=POLICY_LINEAR_OPERATION,
    graph=bound_graph,
    plan=plan,
    input_data=input_data,
)
request = RealizationRequest(POLICY_LINEAR_OPERATION, input_data, intention)

realizer = PolicyLinearRealizer(plan)
verifier = PolicyLinearVerifier(plan, realizer)
registry = RealizerRegistry()
registry.register(realizer, verifier=verifier)
report = registry.realize(request)
assert report.response.receipt.verify()
assert report.response.output_payload["policy_id"] == BINARY32_FMA_ACCUMULATION.policy_id
```

The helper names `replace_graph_node` and `make_intention` above stand for the caller's graph reconstruction and ObserverIntention construction; the executable, complete fixture is in `examples/policy_linear.py`.
