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

## Optional native CPU backend

The Virtual Layer's `vl-core` exposes a scalar C-ABI kernel,
`vl_policy_linear_f32`, with an explicit ABI version function. Structural
Vision adapts it through `VLCoreNativePolicyLinearRealizer`.

| Native mode | Accumulator | Product/add rule |
|---|---|---|
| 0 | Binary32 | Fused multiply-add |
| 1 | Binary32 | Separately rounded product, then add |
| 2 | Binary64 | Fused multiply-add |
| 3 | Binary64 | Separately rounded product, then add |

The native adapter refuses exact-rational policy, non-little-endian hosts,
unknown ABI versions, missing symbols, or a failed 1×1 FMA sentinel. It invokes
the kernel one output row at a time, so large weight tensors are not
materialized as one native buffer. The C ABI validates dimensions, overflow,
pointer spans/alignment, output aliasing, finite operands/intermediates, and
unsupported modes before writing the row.

A native receipt identifies the shared-library SHA-256, C symbol, ABI version,
and mode. The Python `PolicyLinearVerifier` independently computes the exact
expected value from rational operands and validates the native output and
receipt. This is scalar host-CPU evidence only. It is not evidence of PyTorch,
cuBLAS, CUDA, TPU, SIMD, or a batched GEMM implementation's behavior.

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

The complete executable fixture is in
`examples/policy_linear.py`. It constructs a pinned ModelGround header,
observed tensor streams, a graph node with an FMA policy binding, an
ObserverIntention, and a RealizerRegistry with the independent verifier. By
default it uses the Python reference executor. Set `VL_CORE_LIBRARY` to a built
`vl-core` shared-library path to select the native scalar CPU backend; the same
independent verifier is used in either case. The example prints the selected
policy, decoded output vector, receipt integrity, and runtime qualification.
