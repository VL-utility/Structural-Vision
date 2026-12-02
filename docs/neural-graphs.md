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

## Explicit accumulation-policy bindings

A declared linear node may bind one supported numerical accumulation policy
with `bind_accumulation_policy(node, policy)`. The helper returns a new
immutable `NeuralOperatorNode`; it does not mutate the original node or graph.

The binding is stored in the node's digest-bound `accumulation_binding`
attribute and records:
- the binding schema version;
- the original operator `semantics_id`;
- the canonical accumulation `policy_id`;
- a digest of those binding fields.

The returned node's outer `semantics_id` appends the binding digest. Since
node attributes and semantics IDs participate in graph canonicalization, a
policy change alters the node digest and the enclosing `NeuralGraphSpec.digest`.
Repeated binding of the same original node to the same policy is deterministic.
Binding an already-bound node, an unresolved node, a non-linear node, or an
unknown policy is refused.

```python
from structural_vision import (
    BINARY32_FMA_ACCUMULATION,
    bind_accumulation_policy,
    verify_accumulation_policy_binding,
)

linear_node = graph.nodes[0]
bound_node = bind_accumulation_policy(
    linear_node,
    BINARY32_FMA_ACCUMULATION,
)
bound_graph = NeuralGraphSpec(
    model_ground=graph.model_ground,
    values=graph.values,
    nodes=(bound_node, *graph.nodes[1:]),
    graph_inputs=graph.graph_inputs,
    graph_outputs=graph.graph_outputs,
)

assert verify_accumulation_policy_binding(bound_node) == BINARY32_FMA_ACCUMULATION
assert bound_graph.digest != graph.digest
```

The initial catalog includes exact-rational, binary32 FMA/separate, and
binary64 FMA/separate policies. The binding declares expected numerical
semantics only. It does not prove that a particular realizer, framework, or
device follows that policy; runtime qualification and differential parity
remain separate acceptance gates. Existing F32/BF16/F16 exact-linear semantics
are not silently rewritten by this binding.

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


## Architecture-family contracts

\`standard_architecture_family_contracts()\` returns versioned graph-pattern
contracts for four composable families: \`dense-ffn\`,
\`hybrid-linear-attention\`, \`moe-routing\`, and \`multimodal-subgraph\`.

The family assessment requires both:
1. an explicit \`architecture_family\` claim in the pinned
   \`ModelGroundSpec.architecture\` mapping; and
2. the contract's required operator-pattern evidence on graph nodes that
   contribute transitively to the declared graph outputs.

All four standard contracts also require at least two graph parameter values
bound to tensor descriptors in the same ModelGround. The MoE contract requires
distinct \`expert_id\` values across at least two expert branches. The multimodal
contract requires at least two supported modality labels and an explicit
\`modality_input\` edge from each encoder to a distinct graph input.

\`\`\`python
from structural_vision import (
    ArchitectureFamilyVerifier,
    assess_architecture_families,
    standard_architecture_family_contracts,
)

contracts = standard_architecture_family_contracts()
classification = assess_architecture_families(graph, contracts)
assert ArchitectureFamilyVerifier().verify_classification(
    graph,
    tuple(standard_architecture_family_contracts()),
    classification,
)
print(classification.status, classification.selected_family_id)
\`\`\`

Assessment statuses are deliberately non-binary:
- \`supported\`: explicit claim plus complete required graph and parameter evidence; all required matched operators have declared semantics.
- \`partial\`: some structure is present but a required pattern/parameter is missing, the config claim is absent, or matched operators remain unresolved.
- \`conflict\`: a present family claim is invalid or disagrees with the contract.
- \`unresolved\`: no required graph pattern was found.
- Aggregate \`ambiguous\`: more than one family contract is independently supported; no family is selected.

The verifier rebuilds the assessment from the graph, its pinned ModelGround,
and the immutable contract definitions. The assessment binds both graph and
ModelGround digests, family-contract digest, matched node identities, missing
requirements, unresolved nodes and conflict reasons.

**Evidence boundary:** the ModelGround family field is a declaration supplied
by the model/config acquisition layer. Its digest pins the declaration, but
this subsystem does not authenticate that config against a remote repository.
The node patterns are structural evidence, not proof of the mathematical law
implemented by an operator. Unresolved operator semantics remain unresolved;
family support never upgrades them. Architecture-family contracts are not a
framework-level computation graph equivalence proof, a model-logit proof, or a
behavioral capability certificate.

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
