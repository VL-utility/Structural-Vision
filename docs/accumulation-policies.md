# Explicit accumulation policies

A dot product does not have one universal floating-point result. The product precision, accumulator precision, fusion rule, and reduction order all affect the result. Structural Vision now represents these choices as immutable, versioned `AccumulationPolicy` values rather than burying them inside a candidate implementation.

## Policy matrix

| Policy | Accumulator | Product treatment | Per-term transition |
|---|---|---|---|
| `EXACT_RATIONAL_ACCUMULATION` | Exact rational | Exact product | Exact addition; no intermediate rounding |
| `BINARY32_FMA_ACCUMULATION` | Binary32 | Exact product fused with accumulator | One binary32 ties-to-even rounding of `acc + a*b` |
| `BINARY32_SEPARATE_ACCUMULATION` | Binary32 | Product rounded to binary32 first | Round product, then round accumulator addition |
| `BINARY64_FMA_ACCUMULATION` | Binary64 | Exact product fused with accumulator | One binary64 ties-to-even rounding of `acc + a*b` |
| `BINARY64_SEPARATE_ACCUMULATION` | Binary64 | Product rounded to binary64 first | Round product, then round accumulator addition |

The binary formats are declared by the shared `BinaryFloatFormat` codec. Binary64 is included as a wider reference accumulator even though the current linear operators have F32, BF16, or F16 tensor formats.

## Ordered transition semantics

`accumulate_dot_products(terms, policy, bias=...)` consumes an iterable of exact rational operand pairs. Its input order is semantic and observable. A linear caller can supply products in row-major feature order; the primitive does not sort, batch, tree-reduce, or reassociate them.

The bias initializes the accumulator. Floating policies round that initial bias to their accumulator format before consuming terms. Exact policy preserves it as a rational.

For a fused policy, each transition is `acc_next = round_to_format(acc + left * right)`. Multiplication and addition are evaluated exactly before the single rounding to the accumulator format.

For a separate policy, the transition is two operations: `rounded_product = round_to_format(left * right)`, followed by `acc_next = round_to_format(acc + rounded_product)`.

The function returns the exact rational represented by the final accumulator word. Output-tensor conversion is deliberately separate; callers may use `fraction_to_binary_bits` with the destination format.

## Adversarial distinctions

The tests establish three important separations:

1. **FMA versus separate operations.** With binary32 operands `x = 1 + 2^-23`, `w = 1 - 2^-24`, and initial bias `-1`, the exact fused result is `2^-24 - 2^-47`. The separate product rounds just below the midpoint to `1`, then adding `-1` produces zero.
2. **Binary32 versus binary64 accumulation.** Starting from `1`, adding two products of `2^-12 * 2^-12 = 2^-24` causes each binary32 step to tie back to `1`. Binary64 retains both increments and returns `1 + 2^-23`.
3. **Order dependence.** The sequences `1, -1, 2^-24` and `1, 2^-24, -1` produce different binary32 results. The policy ID records input-order reduction; there is no implied associativity.

## Binding a policy into graph identity

A declared linear `NeuralOperatorNode` can bind one supported policy through
`bind_accumulation_policy`. The helper returns a new immutable node with an
`accumulation_binding` attribute containing the original operator semantics
ID, canonical policy ID, schema, and binding digest. The outer node semantics
ID incorporates that digest. Because both fields are part of graph
canonicalization, two otherwise identical graphs with different accumulation
policies have different identities.

`verify_accumulation_policy_binding` checks the schema, binding fields,
digest, outer semantics ID, and known policy catalog before returning the
policy. Binding is currently limited to declared linear nodes. It is a
declaration of the expected numerical contract, not evidence that a runtime
executes it correctly; runtime parity remains a separate gate.

## Evidence and compatibility boundary

The policies are exact reference models built from rational arithmetic plus the shared format codec. They do not depend on host floating-point evaluation to decide rounding. Overflow is refused, subnormal underflow follows the declared format, and exponent-all-ones values never enter the rational model.

These policies do not claim equivalence with PyTorch, CUDA, TPU, cuBLAS, or any other framework or hardware kernel. Real implementations may use different FMA behavior, accumulator precision, reduction trees, denormal modes, or intermediate casts. A future backend may claim parity only by binding one of these policies (or a more precise separately versioned policy) and passing its own differential tests.

The policies are not silently applied to the existing F32/BF16/F16 linear operators. Their exact-rational output contracts remain unchanged until a graph node explicitly declares a different accumulation semantics.
