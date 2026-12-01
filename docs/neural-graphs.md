# Neural graph Grounds

A NeuralGraphSpec is a typed directed acyclic graph bound to one immutable ModelGroundSpec v2.

The model Ground supplies source identities: model ID and immutable revision; model-file references and observed Safetensors headers; architecture metadata; and the actual TensorDescriptor records under a canonical tensor-directory digest.

The graph supplies computational structure: typed input, parameter, and activation values; operator nodes with ordered inputs and outputs; producer relationships; operator semantics identities and versions; explicit declared or unresolved semantics status; and graph input/output identities.

## Value roles

| Role | Meaning | Source |
|---|---|---|
| `input` | External runtime value supplied for an invocation | Observer intention / request |
| `parameter` | Model parameter value | Exact TensorDescriptor in ModelGroundSpec |
| `activation` | Produced intermediate or output value | Exactly one NeuralOperatorNode |

A parameter NeuralValueSpec includes a TensorDescriptor digest. Graph admission resolves that digest against the exact ModelGroundSpec and checks dtype and shape equality. Each referenced descriptor is bound to one pinned model file in that same Ground.

## Operator nodes

Each node has a unique ID, operation label, semantics identity and version, ordered input/output value IDs, and immutable attributes.

`semantics_status="declared"` records that the graph supplies a declared operator interpretation. `semantics_status="unresolved"` preserves an operator node whose numerical or semantic law remains to be established. Unresolved nodes remain visible in the graph and are exposed through `unresolved_nodes`.

The graph layer describes topology and dependencies. Numerical realization is a separate operation contract and realizer.

## Admission invariants

A NeuralGraphSpec validates:

1. Every graph input references an input-role value.
2. Every parameter value resolves to a tensor descriptor in the bound ModelGround.
3. Parameter dtype and shape match the descriptor exactly.
4. Every operator input is available before that node in the declared topological order.
5. Every output is a unique activation value whose producer identity equals the node producing it.
6. Every activation value is produced by exactly one node.
7. Graph outputs are available after the final node.
8. ModelGround and graph identities are content-addressed and immutable.

This allows dense, hybrid-attention, MoE, recurrent, and multimodal model graphs to share one dependency contract while retaining architecture-specific operator semantics.


## Independently checked graph-lift evidence

A `GraphLiftReceipt` composes an admitted `NeuralGraphSpec` with complete
`TensorWindowStream` evidence for every unique parameter descriptor referenced
by the graph.

```python
from structural_vision import (
    GraphLiftVerifier,
    PersistentStructuralMemory,
    build_graph_lift_receipt,
)

receipt = build_graph_lift_receipt(graph, parameter_streams)
assert receipt.verify()
assert GraphLiftVerifier().verify(graph, parameter_streams, receipt)

memory.put_graph_lift_receipt(
    "models/example/graph-lifts/main",
    receipt,
    graph=graph,
    streams=parameter_streams,
    expected_revision=0,
)
restored = PersistentStructuralMemory(memory_root).get_graph_lift_receipt(
    "models/example/graph-lifts/main"
)
assert GraphLiftVerifier().verify(graph, parameter_streams, restored)
```

The receipt binds the model ID/revision, ModelGround digest, tensor-directory
digest, graph digest, graph inputs/outputs, node and value digests, each
parameter-to-TensorDescriptor binding, and one source-range receipt per unique
parameter tensor. Each range receipt preserves the complete ordered SourceRef
set, relative and absolute offsets, per-window byte hashes, tensor stream
digest, and full concatenated content digest.

`GraphLiftVerifier` independently rechecks the raw source windows. It validates
their pinned model file and descriptor, source ID/revision, SourceRef content
hash, Safetensors header/descriptor provenance, absolute coordinates, exact
contiguous cover, concatenated tensor hash, and reconstructed TensorWindowStream
digest. It then rebuilds the entire graph-lift receipt and compares it with the
supplied receipt.

### Evidence boundary

- A complete `OBSERVED_RANGE` cover is still observed evidence. It does not
  establish that arbitrary supplied bytes came from the declared model file.
- Existing `VERIFIED_RANGE` scopes are preserved as asserted by their acquisition
  SourceRefs; the graph-lift verifier does not create or independently upgrade
  those authenticity claims.
- A mixed set of observed and verified windows is reported as mixed, never
  summarized as a fully verified tensor.
- An empty tensor has an explicit empty complete cover.
- `semantics_status="declared"` remains a declaration. The receipt always
  records `operator_semantics_verified=false`; it does not prove operator laws,
  architecture-family correctness, framework graph equivalence, or model logits.

The graph-lift scope is therefore
`model-bound-topology-and-parameter-range-linkage-only`. Architecture-family
contracts and independently verified graph derivations remain separate work.

## Example

```python
from structural_vision import (
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    SafetensorsHeader,
)

# header is a SafetensorsHeader admitted from a pinned model file.
model_ground = ModelGroundSpec.from_headers(
    model_id="org/model",
    revision="pinned-commit",
    architecture={"model_type": "dense"},
    headers=(header,),
)
weight = header.tensor("layers.0.weight")

graph = NeuralGraphSpec(
    model_ground=model_ground,
    values={
        "hidden_in": NeuralValueSpec("hidden_in", "F32", (4096,), "input"),
        "weight": NeuralValueSpec(
            "weight", weight.dtype, weight.shape, "parameter",
            tensor_descriptor_digest=weight.digest,
        ),
        "hidden_out": NeuralValueSpec(
            "hidden_out", "F32", (4096,), "activation",
            producer_node="projection",
        ),
    },
    nodes=(
        NeuralOperatorNode(
            node_id="projection",
            operation="linear",
            semantics_id="structural-vision.operator.linear.v1",
            semantics_status="declared",
            inputs=("hidden_in", "weight"),
            outputs=("hidden_out",),
            attributes={"transpose": False},
        ),
    ),
    graph_inputs=("hidden_in",),
    graph_outputs=("hidden_out",),
)
```

See `examples/neural_graph.py` for a complete executable synthetic fixture.
