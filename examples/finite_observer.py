"""Build two exact observers over one finite Ground."""

from __future__ import annotations

import json

from structural_vision import DataGround, FiniteGroundDocument


def main() -> None:
    description = {
        "schema": "structural-vision.finite-transition-system.v1",
        "ground_id": "three-state-counter",
        "revision": "1",
        "states": ["s0", "s1", "t"],
        "actions": ["stay", "jump"],
        "transitions": {
            "s0": {"stay": "s0", "jump": "t"},
            "s1": {"stay": "s1", "jump": "t"},
            "t": {"stay": "t", "jump": "t"},
        },
        "observations": {
            "s0": {"parity": 0, "identity": "s0"},
            "s1": {"parity": 0, "identity": "s1"},
            "t": {"parity": 1, "identity": "t"},
        },
    }
    raw = json.dumps(description, separators=(",", ":")).encode("utf-8")
    source = DataGround.from_bytes(
        raw, source_id="example:three-state-counter", revision="snapshot-1"
    )
    ground = FiniteGroundDocument.from_data_ground(source)

    parity = ground.observe(("parity",))
    identity = ground.observe(("identity",))

    print("same Ground:", parity.ground.digest == identity.ground.digest)
    print("same source:", parity.receipt.source.digest == identity.receipt.source.digest)
    print("different intentions:", parity.intention.digest != identity.intention.digest)
    print("parity quotient states:", parity.state_count)
    print("identity quotient states:", identity.state_count)
    print("parity register width:", parity.register_width)
    print("identity register width:", identity.register_width)
    print("parity receipt verified:", parity.receipt.verify())
    print("identity receipt verified:", identity.receipt.verify())
    print("identity witness count:", len(identity.receipt.witnesses))


if __name__ == "__main__":
    main()
