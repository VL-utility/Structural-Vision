# F32 linear realization

M6-C begins numerical model realization with one intentionally small operator contract:

[
y = W x + b
]

The supported graph node must declare:
- `operation="linear"`;
- `semantics_id="structural-vision.operator.linear.f32.exact-rational-round.v1"`;
- `semantics_status="declared"`;
- `attributes={"transpose": false}`;
- one rank-1 F32 input, one rank-2 F32 parameter, optional rank-1 F32 bias, and one rank-1 F32 output.

The weight rows are stored in row-major order. Input, weights, and bias are decoded from little-endian binary32 values. No implicit transposition, broadcasting, activation, quantization, or mixed precision is performed.

## Candidate and verifier

`F32LinearRealizer` is a candidate backend. It forms products and sums using Python binary64 operations and packs the resulting values back to binary32.

`F32LinearVerifier` is a separately registered verifier. It decodes every finite binary32 operand directly from its bit pattern into an exact rational (dyadic) value, computes each dot product and bias addition using exact `Fraction` arithmetic, and rounds the exact result to binary32 using integer arithmetic with round-to-nearest, ties-to-even.

The verifier compares the exact expected output bytes, output digest, representation identity, and receipt. It does not reuse the candidate's floating-point sum. A candidate that differs from the exact contract is rejected even when its payload and receipt are internally self-consistent.

The result receipt is marked `BOUNDED`, not `EXACT`: the computation is checked against the exact binary32 arithmetic contract, but the parameter bytes themselves are observed tensor windows unless a trusted acquisition mechanism proves their inclusion in the source file.

## Intention identity

The ObserverIntention binds:
- the ModelGroundRef and input SourceRef;
- the graph/node/operator semantics;
- the exact tensor window stream digests for weight and optional bias;
- input/output value IDs and shapes;
- dtype, endianness, and rounding semantics;
- a multidimensional resource ceiling.

Changing a supplied tensor window changes the plan digest and therefore the required intention. A computation cannot reuse the same intention while silently substituting different observed parameter bytes.

## Bounded v1

This reference backend is intentionally limited to:
- one vector input and one output;
- F32 only;
- one rank-2 weight tensor;
- optional rank-1 bias;
- finite input, parameter, and output values;
- input vector, one weight row, optional bias vector, and output vector each no larger than the DataGround 65,536-byte window.

The total weight matrix may be larger than 65,536 bytes. The candidate reads one row at a time from the indexed TensorWindowStream; the verifier independently repeats those bounded row reads and performs exact-rational arithmetic. Its working memory scales with the input vector, one row, bias, and output—not the total weight matrix. Future extensions can tile within rows and specify accumulation/reduction semantics for wider input vectors.

See `examples/f32_linear.py` for an executable synthetic example.
