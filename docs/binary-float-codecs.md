# Exact binary floating-point codecs

Structural Vision uses one small, exact codec for finite binary formats required by its numerical operators and reference accumulators. The codec centralizes representation arithmetic; it does **not** merge operator contracts, accumulation policies, or candidate implementations.

## Format descriptors

| Descriptor | Storage | Exponent bits | Fraction bits | Bias | Minimum normal exponent | Minimum subnormal quantum |
|---|---:|---:|---:|---:|---:|---:|
| `IEEE_BINARY16` | 16 | 5 | 10 | 15 | -14 | `2^-24` |
| `BFLOAT16` | 16 | 8 | 7 | 127 | -126 | `2^-133` |
| `IEEE_BINARY32` | 32 | 8 | 23 | 127 | -126 | `2^-149` |
| `IEEE_BINARY64` | 64 | 11 | 52 | 1023 | -1022 | `2^-1074` |

Each `BinaryFloatFormat` is an immutable description of the sign, exponent, and fraction fields. Format-specific limits are derived from those declared fields rather than duplicated in each linear operator. Binary64 is available as a wider reference accumulator; its addition and FMA transitions are defined separately in [accumulation policies](accumulation-policies.md).

## Canonical codec contract

- Payload words are little-endian.
- The encoder accepts an exact `fractions.Fraction` and rounds to nearest, ties to even.
- Normal and subnormal values use the format's declared exponent bias and fraction width.
- Exponent-all-ones encodings are refused. NaN and infinity are not admitted into these finite operator contracts.
- Values that round beyond the largest finite encoding are refused instead of emitting infinity.
- Exact zero is encoded as positive zero. Decoding a negative-zero word to `Fraction` loses its sign by design; re-encoding that rational produces canonical positive zero.
- The codec does not silently widen, narrow, or reinterpret one format as another.

The shared functions are `fraction_to_binary_bits`, `fraction_to_binary_bytes`, and `binary_bytes_to_fractions`. The last function reconstructs each finite source word as an exact rational dyadic value.

## Operator boundary

The public `fraction_to_f32_*`, `fraction_to_bf16_*`, and `fraction_to_f16_*` functions remain available as compatibility wrappers. Each supplies its own immutable descriptor and its own operator-specific refusal type to the shared codec.

The candidate paths remain distinct. F32 decodes through binary32 host floats; BF16 and F16 decode through their respective host-compatible paths. The candidates use binary64 products with `math.fsum`; this is not the same algorithm as the new ordered per-step binary64 FMA or separate policies. The exact verifier performs rational products and summation, with the shared codec supplying the format's exact input interpretation and final rounding rule.

This refactor does not change any operation or semantics identifier:
- `neural.linear.f32.v1` remains the exact-dyadic dot-product-plus-bias contract followed by one binary32 ties-to-even conversion.
- `neural.linear.bf16.v1` remains the corresponding bfloat16 contract.
- `neural.linear.f16.v1` remains the corresponding binary16 contract.

It does not assert equivalence with PyTorch, CUDA, TPU, or any other framework kernel. Framework accumulation order, fusion, denormal handling, and rounding behavior remain separate declared semantics that require their own differential evidence.

## Verification

`tests/test_binary_float.py` exercises exact rounding and decode vectors across all three formats, including normal midpoints, subnormal half-way cases, minimum subnormals, sign handling, maximum finite encodings, non-finite rejection, and overflow refusal. The format-specific linear suites continue to exercise the compatibility wrappers; BF16 and F16 also retain exhaustive round trips over every finite 16-bit encoding.

The shared codec is a representation kernel, not a performance backend. Operator resource receipts continue to measure and estimate their own candidate execution separately.
