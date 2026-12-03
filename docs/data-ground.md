# DataGround and exact finite observers

Structural Vision represents every admitted finite byte window as an exact source-linked object, then applies declared lenses to construct typed views.

## Byte domain

A DataGround stores an immutable byte window (b\in(\mathbb Z/256\mathbb Z)^n), subject to a 65,536-byte admission limit. Its SourceRef binds the raw SHA-256 digest, source identifier, revision, scope, locator, and acquisition provenance.

The source identity remains the same across candidate interpretations. Each lens produces a separate RepresentationRef and LensSpec.

## Supported lenses

| Lens | Domain | Result | Round-trip |
|---|---|---|---|
| `opaque` | Every finite byte window | Byte coordinates in ((Z/256Z)^n) | Exact |
| `uint-be` | 1–16 bytes | Unsigned integer, big-endian | Exact |
| `uint-le` | 1–16 bytes | Unsigned integer, little-endian | Exact |
| `utf8` | Strict valid UTF-8 | Unicode scalar sequence | Exact |
| `json` | Strict JSON within depth and numeric-expansion bounds | Typed values with exact rational numbers | Typed structural observation |
| `ipv4-datagram` | Complete IPv4 datagram with valid header checksum | Header fields, payload digest, and offsets | Typed structural observation |

JSON admission rejects duplicate keys, non-finite numbers, UTF-8 BOMs, malformed encodings, unpaired surrogates, excessive nesting, and excessive numeric expansion. Decimal tokens are represented as exact `Fraction` values.

`candidate_views()` tests the declared lens set and records every valid interpretation. Its result retains `interpretation_selected=None`; an observer intention selects the view required by its task.

## Observation integration

`DataGround.to_observation()` uses the existing byte adapter. It retains the canonical SourceRef and DataGround identities in Observation metadata, while the observation units preserve byte-window offsets and relationships.

## Finite Ground JSON schema

The exact observer workflow consumes a finite deterministic transition system described by this schema:

```json
{
  "schema": "structural-vision.finite-transition-system.v1",
  "ground_id": "example-system",
  "revision": "1",
  "states": ["s0", "s1"],
  "actions": ["stay", "flip"],
  "transitions": {
    "s0": {"stay": "s0", "flip": "s1"},
    "s1": {"stay": "s1", "flip": "s0"}
  },
  "observations": {
    "s0": {"parity": 0, "identity": "s0"},
    "s1": {"parity": 1, "identity": "s1"}
  }
}
```

The declaration requires unique state and action labels, one total transition per state/action pair, in-set transition targets, and a consistent non-empty observer field set across states.

## Observer-relative quotient

`FiniteGroundDocument.from_data_ground()` constructs a versioned Ground from the JSON declaration. Calling `observe(projection)` creates an ObserverIntention and minimizes the system under equality of the selected output fields after every finite action word:

[
x\sim_F y
\iff
\forall w\in A^*:\quad
O_F(\delta^*(x,w))=O_F(\delta^*(y,w)).
]

The quotient returns state classes, representatives, projected outputs, transitions, register width, and refinement rounds. It computes a shortest distinguishing word for every pair of quotient representatives and binds each witness digest into an ObservationReceipt. The result is replay-verified against the original finite system.

Different projections over the same Ground produce different observer and quotient identities. For example, a three-state source may reduce to two parity classes while an identity projection retains all three states.

## Finite-horizon observer

The same Ground can also be observed under an explicit finite action horizon. Calling \`observe(projection, horizon=h)\` requests:

\[
x\sim_{F,\le h}y
\iff
\forall w\in A^{\le h}:
O_F(\delta^*(x,w))=O_F(\delta^*(y,w)).
\]

The initial partition (\(h=0\)) preserves only the current projected observation. Each refinement layer adds one more action to the maximum distinguishing word. The result carries the requested horizon, every refinement layer through the effective fixed point, shortest distinguishing words bounded by the requested horizon, and a replay verifier.

A crucial structural distinction: horizon-\(h\) equivalence is not generally a congruence under transitions within the same horizon. One action consumes one unit of remaining observation budget. Consequently, the transition rows in a bounded result map representatives in the horizon-\(h\) partition into block IDs in the horizon-\((h-1)\) partition. They must not be interpreted as transitions between classes of the same horizon.

Refinement stops early when the partition reaches a fixed point. The requested horizon remains in the intention and receipt; the effective refinement depth is reported separately. This makes very large requested horizons safe without silently changing the declared request.

A bounded intention uses \`ObserverIntention.horizon=h\`, an observation declaration with \`equivalence="action-words-up-to-horizon"\`, and a horizon-specific representation identity. Its receipt is marked \`BOUNDED\` and names the maximum action-word length in its evidence scope. This is deliberately distinct from the all-future quotient, which uses \`horizon=None\`, \`EXACT\`, and the all-finite-words evidence scope.

The bounded implementation is available as \`minimize_bounded_future_observer(system, horizon)\`; the source-bound workflow exposes it through \`FiniteGroundDocument.observe(..., horizon=h)\`. The Lean counterpart in \`formal/VLObserver/BoundedObserverQuotient.lean\` proves the adjacent-layer transition law.

## Resource accounting and receipts

The finite observer workflow records measured latency and source bytes read. These dimensions are enforced against the intention's declared budget. Other ResourceVector dimensions remain available to realizers that expose corresponding measurements. The receipt records which dimensions were measured and enforced.

The receipt binds the same SourceRef and GroundRef used by the intention, its selected representation, the realizer identity, exact output digest, evidence scope, distinguishing witnesses, and measured resource vector.

## API

```python
from structural_vision import DataGround, FiniteGroundDocument

source = DataGround.from_bytes(
    open("system.json", "rb").read(),
    source_id="experiment:system",
    revision="snapshot-1",
)
ground = FiniteGroundDocument.from_data_ground(source)

parity = ground.observe(("parity",))
identity = ground.observe(("identity",))

assert parity.receipt.verify()
assert identity.receipt.verify()
print(parity.state_count, identity.state_count)
```

See `examples/finite_observer.py` for a complete in-memory example.
