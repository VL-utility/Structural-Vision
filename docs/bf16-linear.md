# BF16 linear realization

M6-C adds a separate BF16 linear contract rather than treating BF16 as a
storage-only variation of the F32 realizer.

For a row-major weight matrix and optional bias, the numerical operator is:

\[
y_i = \operatorname{round}_{\mathrm{BF16,RNE}}
\left(
\sum_{j=0}^{n-1} W_{ij}x_j + b_i
\right)
\]

The operands are finite IEEE 754 bfloat16 values decoded from little-endian
16-bit words. Each operand is interpreted as its exact dyadic rational value.
The declared semantics are **exact rational dot product and bias addition,
followed by exactly one round-to-nearest, ties-to-even conversion to BF16**.

No intermediate BF16 rounding, implicit transpose, broadcast, activation,
mixed-precision accumulation policy, or framework-specific behavior is
inferred by this contract.

## Graph and source requirements

The selected graph node must declare:

- \`operation="linear"\`;
- \`semantics_id="structural-vision.operator.linear.bf16.exact-rational-round.v1"\`;
- \`semantics_status="declared"\`;
- \`attributes={"transpose": false}\`;
- one rank-1 BF16 input, one rank-2 BF16 parameter, optional rank-1 BF16 bias,
  and one rank-1 BF16 output.

Input/weight/bias bytes are little-endian BF16. The weight matrix is row-major.
Every parameter stream must bind to its tensor descriptor in the same
\`ModelGround\`; its exact \`TensorWindowStream\` digest is bound into the plan and
ObserverIntention.

## Candidate and independent verifier

\`BF16LinearRealizer\` is a candidate backend. BF16 operands are exactly
representable in binary64. The candidate forms binary64 products, sums them
with \`math.fsum\`, then rounds its binary64 result once to BF16.

\`BF16LinearVerifier\` is independent. It decodes the BF16 bit patterns directly
into exact \`Fraction\` values, performs the full dot product and optional bias
addition using exact rational arithmetic, and independently converts the
exact result to BF16 using integer arithmetic with round-to-nearest,
ties-to-even. The verifier checks the complete output bytes and digest,
source, Ground, intention, representation, realizer, and receipt identities.

The candidate is **not guaranteed to reproduce the exact contract for every
possible input**. Binary64 summation can lose a tiny term when the exact
rational result lies extremely close to a BF16 midpoint. The verifier rejects
such a candidate rather than accepting a self-consistent but incorrectly
rounded output. The conformance suite includes a constructed case:
\(1 + 2^{-8} + 2^{-266}\). The exact result rounds upward from the midpoint,
while the binary64 candidate loses the \(2^{-266}\) term and rounds to the
even lower value.

## BF16 conversion behavior

- Normal values use an 8-bit significand (including the implicit leading bit)
  and exponent bias 127.
- Subnormal values use an exact \(2^{-133}\) quantum.
- Midpoints use ties-to-even.
- NaN and infinity operands are refused.
- Overflow to a non-finite BF16 result is refused; the realizer never emits
  infinity as a successful result.
- Exact zero is canonical positive zero. A negative non-zero value that
  underflows may round to negative zero, consistent with the sign of the input
  rational.

## Bounded v1

The adapter supports one vector input and output, one rank-2 row-major weight
tensor, optional rank-1 bias, finite BF16 operands, and per-window bounds:
input vector, one weight row, bias vector, and output vector must each fit the
65,536-byte DataGround window. The full weight matrix may be larger and is read
one bounded row at a time by both candidate and verifier.

The measured resource dimensions are candidate latency and bytes read.
Arithmetic operation count and working-set size remain explicit preflight
estimates, not fabricated measurements. The result is marked \`BOUNDED\` because
parameter bytes are observed tensor ranges unless a separate trusted
acquisition mechanism proves their repository origin.

**Compatibility note:** this contract is not a claim of equivalence to any
particular PyTorch, CUDA, TPU, or other framework BF16 GEMM kernel. Such
implementations may use different accumulation, fusion, intermediate
rounding, saturation, or reduction-order rules. A framework adapter must
declare and independently verify its own numerical semantics.

See \`examples/bf16_linear.py\` and \`tests/test_bf16_linear.py\` for the synthetic
end-to-end example and conformance suite.
