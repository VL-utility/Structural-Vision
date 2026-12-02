# F16 linear realization

The F16 linear path is a separately versioned numerical contract. It does not
reinterpret the F32 or BF16 operators, and it does not assume framework
accumulation behavior.

For a row-major weight matrix and optional bias:

\[
y_i = \operatorname{round}_{\mathrm{F16,RNE}}
\left(
\sum_{j=0}^{n-1} W_{ij}x_j + b_i
\right)
\]

Finite IEEE 754 binary16 operands are read from little-endian 16-bit words.
Each operand is interpreted as its exact dyadic rational. The declared
operation is an exact rational dot product and optional bias addition,
followed by one round-to-nearest, ties-to-even conversion to F16.

## Format and conversion

- Normal values have an 11-bit significand including the implicit leading bit,
  exponent bias 15, and unbiased exponent range \(-14\) through \(+15\).
- Subnormal values use an exact \(2^{-24}\) quantum.
- Midpoints use ties-to-even.
- NaN and infinity operands are refused.
- A result that rounds outside the finite binary16 range is refused.
- Exact zero is canonical positive zero. A negative non-zero value that
  underflows may round to negative zero.

The codec operates directly on the 16-bit representation. The independent
verifier decodes each finite value to an exact \`Fraction\`, so it does not rely
on a framework, CPU half-precision instruction, or a second F16 implementation
to define the reference value.

## Candidate and independent verifier

\`F16LinearRealizer\` is a bounded candidate. Every F16 operand is exactly
representable in binary64. The candidate forms binary64 products and uses
\`math.fsum\`, then converts the binary64 sum to F16 once.

\`F16LinearVerifier\` recomputes the full dot product and optional bias with exact
rational arithmetic and independently rounds the exact result to F16 using
integer quotient/remainder arithmetic. It validates the complete output bytes
and digest, source, Ground, intention, representation, realizer, and receipt
identities.

As with the BF16 path, binary64 summation is a candidate, not the semantic
authority. A tiny product can be lost when an exact result lies just above a
binary16 midpoint. The verifier rejects that candidate. The conformance suite
constructs the case \(1 + 2^{-11} + 2^{-48}\): exact rational rounding selects
the upper F16 value, while binary64 accumulation loses the final term and
chooses the even lower midpoint result.

## Graph and streaming bounds

The graph node must declare:

- \`operation="linear"\`;
- \`semantics_id="structural-vision.operator.linear.f16.exact-rational-round.v1"\`;
- \`semantics_status="declared"\`;
- \`attributes={"transpose": false}\`;
- a rank-1 F16 input, rank-2 F16 row-major parameter, optional rank-1 F16 bias,
  and rank-1 F16 output.

Parameter values bind to F16 tensor descriptors inside the same ModelGround.
Their exact TensorWindowStream digests are part of the plan and intention.
The implementation streams one bounded weight row at a time; the full weight
matrix may exceed one DataGround window. Input, row, bias, and output windows
must each remain within the 65,536-byte window bound.

Measured receipt dimensions are candidate latency and source bytes read.
Compute operation counts and Python working-set size are preflight estimates,
not asserted measurements. Parameter source scope is retained; observed bytes
are not promoted to repository-authenticated weights.

**Compatibility boundary:** this is not a claim of equivalence to a
PyTorch/CUDA/TPU binary16 GEMM kernel. Frameworks may use F32 accumulation,
fused operations, different reduction orders, or different rounding
boundaries. Any such implementation must declare its own semantics and pass
independent verification.

See \`examples/f16_linear.py\` and \`tests/test_f16_linear.py\` for the runnable
fixture and conformance suite.
