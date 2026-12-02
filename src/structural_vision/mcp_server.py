"""Read-only Model Context Protocol bridge for independent agent peers.

The bridge accepts supplied content rather than filesystem paths. It exposes
structural observations and latent projections without mutation or persistence.
"""
from __future__ import annotations

import base64
import binascii
import json
from typing import Any, Literal

from . import __version__
from .adapters import observe_payload
from .engine import StructuralVision
from .exchange import (
    MAX_CONTRIBUTION_BYTES,
    MAX_STATE_BYTES,
    MAX_STATE_CONTRIBUTIONS,
    SharedStructuralState,
)
from .peer_auth import PeerTrustAnchor, SignedContribution
from .peer_trust import check_sequenced_contribution, inspect_peer_registry

ContentEncoding = Literal["utf-8", "base64"]
Modality = Literal["auto", "bytes", "text", "html", "table", "json", "image"]

PROTOCOL_CONTRACT = "structural-vision.agent-interoperability.v1"
MAX_INPUT_BYTES = 256 * 1024
MAX_OUTPUT_UNITS = 1024
MAX_TOP_K = 64
MAX_LATENT_DIMENSION = 256
SUPPORTED_MODALITIES = ("auto", "bytes", "text", "html", "table", "json", "image")


def capabilities() -> dict[str, Any]:
    """Return the machine-readable, versioned peer capability manifest."""
    return {
        "contract": PROTOCOL_CONTRACT,
        "package": "structural-vision",
        "package_version": __version__,
        "transport": "Model Context Protocol",
        "interface": "read-only",
        "tools": [
            {
                "name": "sv_capabilities",
                "purpose": "Discover protocol version, modalities, limits, and safety boundary.",
            },
            {
                "name": "sv_inspect_content",
                "purpose": (
                    "Inspect supplied content and return its structural graph, "
                    "latent projections, predictions, and attention targets."
                ),
            },
            {
                "name": "sv_compare_structural_state",
                "purpose": "Compare peer contributions while preserving divergent interpretations.",
            },
            {
                "name": "sv_merge_structural_state",
                "purpose": "Deterministically merge two portable contribution snapshots without persistence.",
            },
            {
                "name": "sv_verify_signed_contribution",
                "purpose": "Verify one Ed25519-signed contribution against an explicitly supplied external trust anchor.",
            },
            {
                "name": "sv_inspect_peer_registry",
                "purpose": "Verify an authority-signed peer registry and inspect active/revoked peer policy.",
            },
            {
                "name": "sv_check_sequenced_contribution",
                "purpose": "Statelessly preflight a sequenced contribution against a signed peer registry; persistent replay admission remains a PeerTrustStore operation.",
            },
        ],
        "resources": [
            {
                "uri": "structural-vision://capabilities",
                "mime_type": "application/json",
            }
        ],
        "modalities": list(SUPPORTED_MODALITIES),
        "limits": {
            "input_bytes": MAX_INPUT_BYTES,
            "output_units": MAX_OUTPUT_UNITS,
            "top_k": MAX_TOP_K,
            "latent_dimension": MAX_LATENT_DIMENSION,
            "source_label_characters": 256,
            "contribution_payload_bytes": MAX_CONTRIBUTION_BYTES,
            "shared_state_document_bytes": MAX_STATE_BYTES,
            "shared_state_contributions": MAX_STATE_CONTRIBUTIONS,
        },
        "safety": {
            "reads_host_filesystem": False,
            "writes_host_filesystem": False,
            "persists_observations": False,
            "executes_realizers": False,
            "performs_external_network_access": False,
            "returns_raw_source_content": False,
            "http_remote_binding": False,
            "shared_state_merge_is_stateless": True,
            "shared_state_merge_persists": False,
            "peer_identity_authenticated": False,
            "signed_contribution_verification": "explicit Ed25519 trust-anchor input",
            "trust_registry_installed": False,
            "shared_state_merge_checks_signatures": False,
            "peer_trust_registry_persisted_by_mcp": False,
            "peer_sequence_replay_admission_persisted_by_mcp": False,
            "peer_trust_preflight_is_stateless": True,
        },
        "epistemic_boundary": (
            "Latent vectors are deterministic feature-hash projections. "
            "Prediction residuals and attention priorities are inspection signals, "
            "not calibrated probabilities, semantic truth, or independent proof."
        ),
    }


def _decode_content(content: str, encoding: ContentEncoding) -> bytes:
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if encoding == "utf-8":
        if len(content) > MAX_INPUT_BYTES:
            raise ValueError(f"content exceeds the {MAX_INPUT_BYTES}-byte input limit")
        try:
            payload = content.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("content is not valid UTF-8 text") from exc
    elif encoding == "base64":
        max_encoded = 4 * ((MAX_INPUT_BYTES + 2) // 3)
        if len(content) > max_encoded:
            raise ValueError(f"encoded content exceeds the {MAX_INPUT_BYTES}-byte input limit")
        try:
            payload = base64.b64decode(content.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
            raise ValueError("content must be strict, valid base64") from exc
    else:
        raise ValueError("encoding must be 'utf-8' or 'base64'")

    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError(f"content exceeds the {MAX_INPUT_BYTES}-byte input limit")
    return payload


def inspect_content(
    content: str,
    *,
    encoding: ContentEncoding = "utf-8",
    modality: Modality = "auto",
    source: str = "agent-input",
    top_k: int = 8,
    latent_dim: int = 64,
) -> dict[str, Any]:
    """Inspect supplied content and return a bounded, provenance-linked graph.

    The source value is an opaque provenance label. It is never interpreted as
    a path or dereferenced by this function.
    """
    if modality not in SUPPORTED_MODALITIES:
        raise ValueError(f"unsupported modality {modality!r}")
    if type(source) is not str or not source.strip() or len(source) > 256:
        raise ValueError("source must be a non-empty label of at most 256 characters")
    if any(ord(character) < 32 for character in source):
        raise ValueError("source label must not contain control characters")
    if type(top_k) is not int or not 0 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 0 and {MAX_TOP_K}")
    if type(latent_dim) is not int or not 1 <= latent_dim <= MAX_LATENT_DIMENSION:
        raise ValueError(
            f"latent_dim must be an integer between 1 and {MAX_LATENT_DIMENSION}"
        )

    payload = _decode_content(content, encoding)
    observation = observe_payload(payload, source=source, modality=modality)
    if len(observation.units) > MAX_OUTPUT_UNITS:
        raise ValueError(
            f"observation contains {len(observation.units)} units; "
            f"the peer interface limit is {MAX_OUTPUT_UNITS}. "
            "Submit a smaller or more focused source."
        )

    result = StructuralVision(latent_dim=latent_dim).inspect(observation, top_k=top_k)
    report = result.to_dict()
    latent_nodes = result.latent_field.node_index

    report["structural_graph"] = {
        "schema": "structural-vision.observation-graph.v1",
        "unit_count": len(observation.units),
        "relationship_count": len(observation.relationships),
        "global_latent_vector": list(result.latent_field.global_vector),
        "units": [
            {
                "id": unit.id,
                "modality": unit.modality,
                "kind": unit.kind,
                "features": dict(unit.features),
                "position": dict(unit.position),
                "provenance": {
                    "source": unit.provenance.source,
                    "locator": unit.provenance.locator,
                    "byte_start": unit.provenance.byte_start,
                    "byte_end": unit.provenance.byte_end,
                },
                "latent_vector": list(latent_nodes[unit.id].vector),
                "neighbor_ids": list(latent_nodes[unit.id].neighbor_ids),
            }
            for unit in observation.units
        ],
        "relationships": [
            {
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "kind": edge.kind,
                "weight": edge.weight,
            }
            for edge in observation.relationships
        ],
    }
    report["peer_contract"] = {
        "schema": PROTOCOL_CONTRACT,
        "source_content_included": False,
        "persistence_performed": False,
        "realizer_execution_performed": False,
    }
    return report



def compare_structural_state(state_json: str) -> dict[str, Any]:
    """Return task-scoped agreement and divergence without majority voting."""
    state = SharedStructuralState.from_json(state_json)
    return {
        "schema": "structural-vision.exchange-comparison-report.v1",
        "subject_digest": state.subject.digest,
        "state_digest": state.state_digest,
        "contribution_count": len(state.contributions),
        "comparisons": [item.to_dict() for item in state.comparisons],
        "unresolved_parents": list(state.unresolved_parents),
        "trust_boundary": (
            "Peer identifiers are self-asserted. Content digests verify integrity, "
            "not peer identity, authorship, or the truth of a contribution."
        ),
    }


def merge_structural_states(left_json: str, right_json: str) -> dict[str, Any]:
    """Return the deterministic union of two same-subject exchange snapshots."""
    left = SharedStructuralState.from_json(left_json)
    right = SharedStructuralState.from_json(right_json)
    merged = left.merge(right)
    # Enforce the same serialized-size bound on the merged output as on imports.
    merged_document = json.loads(merged.to_json())
    return {
        "schema": "structural-vision.exchange-merge-report.v1",
        "state": merged_document,
        "comparisons": [item.to_dict() for item in merged.comparisons],
        "unresolved_parents": list(merged.unresolved_parents),
    }


def verify_signed_contribution(
    signed_contribution_json: str,
    trust_anchor_json: str,
) -> dict[str, Any]:
    """Verify one signed contribution against a separately supplied trust anchor.

    The public key embedded in the signed envelope is never used as its own
    trust anchor. This operation is stateless and makes no correctness or
    authorization decision about the contribution's payload.
    """
    signed = SignedContribution.from_json(signed_contribution_json)
    anchor = PeerTrustAnchor.from_json(trust_anchor_json)
    try:
        contribution = signed.admit(anchor)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    return {
        "schema": "structural-vision.signed-contribution-verification.v1",
        "verified": True,
        "peer_id": signed.peer_id,
        "key_generation": signed.key_generation,
        "public_key_hex": signed.public_key_hex,
        "contribution_digest": contribution.contribution_digest,
        "contribution": contribution.to_dict(),
        "persistence_performed": False,
        "authorization_granted": False,
        "correctness_certified": False,
        "trust_boundary": (
            "Signature control was verified against the supplied trust anchor. "
            "The caller must have pinned that anchor independently; this result "
            "does not authorize the peer or certify the contribution's truth."
        ),
    }


def inspect_peer_registry_tool(
    registry_json: str,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
) -> dict[str, Any]:
    """Verify a supplied registry against a caller-pinned authority; do not install it."""
    return inspect_peer_registry(
        registry_json,
        trusted_authority_id=trusted_authority_id,
        trusted_authority_public_key_hex=trusted_authority_public_key_hex,
    )


def check_sequenced_contribution_tool(
    signed_contribution_json: str,
    registry_json: str,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
) -> dict[str, Any]:
    """Check signer, policy, and key sequence floor without consuming replay state."""
    return check_sequenced_contribution(
        signed_contribution_json,
        registry_json,
        trusted_authority_id=trusted_authority_id,
        trusted_authority_public_key_hex=trusted_authority_public_key_hex,
    )


def create_mcp_server() -> Any:
    """Create the optional MCP server without making it a core dependency."""
    try:
        from mcp.server import MCPServer
    except ImportError as exc:
        raise RuntimeError(
            'MCP support is optional. Install it with: pip install "structural-vision[agents]"'
        ) from exc

    server = MCPServer(
        "Structural Vision",
        title="Structural Vision",
        description="A source-linked structural observer for independent agent peers.",
        instructions=(
            "Structural Vision is a read-only structural observer. Call "
            "sv_capabilities first to inspect limits and semantics, then pass "
            "caller-supplied content to sv_inspect_content. Verify signed "
            "contributions with sv_verify_signed_contribution using a trust "
            "anchor pinned outside the envelope. State compare/merge remains "
            "signature-unaware. Use sv_inspect_peer_registry and "
            "sv_check_sequenced_contribution for stateless trust preflight; "
            "persistent replay admission must use a caller-configured "
            "PeerTrustStore backed by PersistentStructuralMemory. The source argument "
            "is only a provenance label; this server does not open local paths. "
            "Prediction and attention outputs are heuristic inspection signals."
        ),
        version=__version__,
    )

    @server.tool()
    def sv_capabilities() -> dict[str, Any]:
        """Discover supported operations, modalities, limits, and safety properties."""
        return capabilities()

    @server.tool()
    def sv_inspect_content(
        content: str,
        encoding: ContentEncoding = "utf-8",
        modality: Modality = "auto",
        source: str = "agent-input",
        top_k: int = 8,
        latent_dim: int = 64,
    ) -> dict[str, Any]:
        """Inspect supplied text or base64 bytes as a structural graph.

        Source is a provenance label only. Results include unit features,
        relationships, latent projections, prediction residuals, and attention
        priorities. Raw source content is not echoed. Inputs above 256 KiB and
        observations above 1024 units are refused.
        """
        return inspect_content(
            content,
            encoding=encoding,
            modality=modality,
            source=source,
            top_k=top_k,
            latent_dim=latent_dim,
        )


    @server.tool()
    def sv_compare_structural_state(state_json: str) -> dict[str, Any]:
        """Compare a portable shared state and report agreement or divergence.

        Interpretations are compared only within a matching Ground, intention,
        representation schema/revision, and payload schema. The tool never
        selects a winner or writes the state to storage.
        """
        return compare_structural_state(state_json)

    @server.tool()
    def sv_merge_structural_state(
        left_state_json: str,
        right_state_json: str,
    ) -> dict[str, Any]:
        """Merge two portable state snapshots for the exact same SourceRef.

        The merge is deterministic, idempotent, and stateless. Different peer
        contributions are retained, including conflicting outputs. No memory
        authority or persistence is activated by this operation.
        """
        return merge_structural_states(left_state_json, right_state_json)


    @server.tool()
    def sv_verify_signed_contribution(
        signed_contribution_json: str,
        trust_anchor_json: str,
    ) -> dict[str, Any]:
        """Verify Ed25519 authorship against an independently pinned peer key.

        The supplied trust anchor is verifier configuration, not a value to
        copy from the signed envelope. The tool does not install trust policy,
        persist the contribution, authorize actions, or certify payload truth.
        """
        return verify_signed_contribution(
            signed_contribution_json,
            trust_anchor_json,
        )


    @server.tool()
    def sv_inspect_peer_registry(
        registry_json: str,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
    ) -> dict[str, Any]:
        """Verify a signed peer registry using an externally pinned authority key.

        This tool is stateless: it does not install or persist trust policy.
        """
        return inspect_peer_registry_tool(
            registry_json,
            trusted_authority_id,
            trusted_authority_public_key_hex,
        )


    @server.tool()
    def sv_check_sequenced_contribution(
        signed_contribution_json: str,
        registry_json: str,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
    ) -> dict[str, Any]:
        """Preflight a sequenced signature and active peer grant against a registry.

        This does not check the persistent sequence high-water or consume a
        sequence. Use a caller-configured PeerTrustStore for actual admission.
        """
        return check_sequenced_contribution_tool(
            signed_contribution_json,
            registry_json,
            trusted_authority_id,
            trusted_authority_public_key_hex,
        )


    @server.resource(
        "structural-vision://capabilities",
        name="Structural Vision capability manifest",
        description="Versioned machine-readable capabilities and limits.",
        mime_type="application/json",
    )
    def capabilities_resource() -> str:
        return json.dumps(capabilities(), sort_keys=True, separators=(",", ":"))

    return server


def run_mcp_server(
    *,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run the peer server; HTTP is intentionally restricted to loopback."""
    if transport not in ("stdio", "streamable-http"):
        raise ValueError("transport must be 'stdio' or 'streamable-http'")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")
    if transport == "streamable-http" and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            "unauthenticated HTTP transport is restricted to loopback; "
            "remote exposure requires an authenticated deployment"
        )

    server = create_mcp_server()
    if transport == "stdio":
        server.run()
    else:
        server.run(transport="streamable-http", host=host, port=port)
