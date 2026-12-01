"""Evidence-backed architecture-family contracts for typed neural DAGs.

Family recognition is a structural assessment over a pinned ModelGround and
NeuralGraphSpec. A family label in model metadata is a declaration, not proof.
The assessment also requires graph-pattern evidence and preserves unresolved
operator semantics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .contracts import canonical_digest
from .model_ground import ModelGroundSpec
from .neural_graph import NeuralGraphSpec, SEMANTICS_UNRESOLVED


ARCHITECTURE_FAMILY_CONTRACT_SCHEMA = "structural-vision.architecture-family-contract.v1"
ARCHITECTURE_FAMILY_ASSESSMENT_SCHEMA = "structural-vision.architecture-family-assessment.v1"
ARCHITECTURE_FAMILY_CLASSIFICATION_SCHEMA = "structural-vision.architecture-family-classification.v1"
ARCHITECTURE_FAMILY_CLAIM_FIELD = "architecture_family"

ASSESSMENT_SUPPORTED = "supported"
ASSESSMENT_PARTIAL = "partial"
ASSESSMENT_CONFLICT = "conflict"
ASSESSMENT_UNRESOLVED = "unresolved"

CLASSIFICATION_SUPPORTED = "supported"
CLASSIFICATION_AMBIGUOUS = "ambiguous"
CLASSIFICATION_PARTIAL = "partial"
CLASSIFICATION_CONFLICT = "conflict"
CLASSIFICATION_UNRESOLVED = "unresolved"

SUPPORTED_MODALITIES = ("audio", "image", "text", "video")


class ArchitectureFamilyRefused(ValueError):
    """An architecture-family contract or assessment is malformed."""


def _require_text(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ArchitectureFamilyRefused(f"{label} must be non-empty text")
    return value


def _require_digest(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ArchitectureFamilyRefused(f"{label} must be a lowercase SHA-256 digest")
    return value


def _unique_text(values: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ArchitectureFamilyRefused(f"{label} must be a finite sequence of strings")
    result = tuple(values)
    if any(type(item) is not str or not item.strip() for item in result):
        raise ArchitectureFamilyRefused(f"{label} must contain non-empty strings")
    if len(result) != len(set(result)):
        raise ArchitectureFamilyRefused(f"{label} entries must be unique")
    return result


@dataclass(frozen=True, slots=True)
class ArchitectureNodeRequirement:
    """One graph-pattern requirement expressed as exact operation and attribute evidence."""

    requirement_id: str
    operation_aliases: tuple[str, ...]
    minimum_matches: int = 1
    distinct_attribute: str | None = None
    minimum_distinct_values: int = 0
    allowed_distinct_attribute_values: tuple[str, ...] = ()
    require_graph_input_edge: bool = False
    graph_input_attribute: str | None = None
    minimum_distinct_graph_inputs: int = 0

    SCHEMA = "structural-vision.architecture-node-requirement.v1"

    def __post_init__(self) -> None:
        _require_text(self.requirement_id, "requirement_id")
        aliases = _unique_text(self.operation_aliases, "operation_aliases")
        if not aliases:
            raise ArchitectureFamilyRefused("operation_aliases cannot be empty")
        if any(alias != alias.strip().lower() for alias in aliases):
            raise ArchitectureFamilyRefused("operation aliases must be canonical lowercase labels")
        if type(self.minimum_matches) is not int or self.minimum_matches < 1:
            raise ArchitectureFamilyRefused("minimum_matches must be a positive integer")
        if self.distinct_attribute is not None:
            _require_text(self.distinct_attribute, "distinct_attribute")
            if type(self.minimum_distinct_values) is not int or self.minimum_distinct_values < 1:
                raise ArchitectureFamilyRefused(
                    "minimum_distinct_values must be positive when distinct_attribute is set"
                )
        elif self.minimum_distinct_values != 0:
            raise ArchitectureFamilyRefused(
                "minimum_distinct_values requires a distinct_attribute"
            )
        allowed_values = _unique_text(
            self.allowed_distinct_attribute_values,
            "allowed_distinct_attribute_values",
        )
        if allowed_values and self.distinct_attribute is None:
            raise ArchitectureFamilyRefused(
                "allowed_distinct_attribute_values requires a distinct_attribute"
            )
        if any(value != value.strip().lower() for value in allowed_values):
            raise ArchitectureFamilyRefused("allowed distinct attribute values must be lowercase")
        object.__setattr__(self, "allowed_distinct_attribute_values", allowed_values)
        if type(self.require_graph_input_edge) is not bool:
            raise ArchitectureFamilyRefused("require_graph_input_edge must be boolean")
        if self.graph_input_attribute is not None:
            _require_text(self.graph_input_attribute, "graph_input_attribute")
            if type(self.minimum_distinct_graph_inputs) is not int or self.minimum_distinct_graph_inputs < 1:
                raise ArchitectureFamilyRefused(
                    "minimum_distinct_graph_inputs must be positive when graph_input_attribute is set"
                )
        elif self.minimum_distinct_graph_inputs != 0:
            raise ArchitectureFamilyRefused(
                "minimum_distinct_graph_inputs requires graph_input_attribute"
            )
        object.__setattr__(self, "operation_aliases", aliases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "requirement_id": self.requirement_id,
            "operation_aliases": list(self.operation_aliases),
            "minimum_matches": self.minimum_matches,
            "distinct_attribute": self.distinct_attribute,
            "minimum_distinct_values": self.minimum_distinct_values,
            "allowed_distinct_attribute_values": list(self.allowed_distinct_attribute_values),
            "require_graph_input_edge": self.require_graph_input_edge,
            "graph_input_attribute": self.graph_input_attribute,
            "minimum_distinct_graph_inputs": self.minimum_distinct_graph_inputs,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArchitectureNodeRequirement":
        expected = {
            "schema", "requirement_id", "operation_aliases", "minimum_matches",
            "distinct_attribute", "minimum_distinct_values",
            "allowed_distinct_attribute_values", "require_graph_input_edge",
            "graph_input_attribute", "minimum_distinct_graph_inputs",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ArchitectureFamilyRefused("architecture node requirement fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise ArchitectureFamilyRefused("unsupported architecture node requirement schema")
        requirement = cls(
            requirement_id=payload["requirement_id"],
            operation_aliases=tuple(payload["operation_aliases"]),
            minimum_matches=payload["minimum_matches"],
            distinct_attribute=payload["distinct_attribute"],
            minimum_distinct_values=payload["minimum_distinct_values"],
            allowed_distinct_attribute_values=tuple(payload["allowed_distinct_attribute_values"]),
            require_graph_input_edge=payload["require_graph_input_edge"],
            graph_input_attribute=payload["graph_input_attribute"],
            minimum_distinct_graph_inputs=payload["minimum_distinct_graph_inputs"],
        )
        if requirement.to_dict() != dict(payload):
            raise ArchitectureFamilyRefused("architecture node requirement is not canonically normalized")
        return requirement


@dataclass(frozen=True, slots=True)
class ArchitectureFamilyContract:
    """Versioned structural criteria for one named architecture family."""

    family_id: str
    revision: str
    config_claims: tuple[str, ...]
    requirements: tuple[ArchitectureNodeRequirement, ...]
    description: str
    minimum_parameter_values: int = 1
    claim_field: str = ARCHITECTURE_FAMILY_CLAIM_FIELD

    SCHEMA = ARCHITECTURE_FAMILY_CONTRACT_SCHEMA

    def __post_init__(self) -> None:
        _require_text(self.family_id, "family_id")
        _require_text(self.revision, "revision")
        _require_text(self.description, "description")
        _require_text(self.claim_field, "claim_field")
        if type(self.minimum_parameter_values) is not int or self.minimum_parameter_values < 0:
            raise ArchitectureFamilyRefused("minimum_parameter_values must be non-negative")
        claims = _unique_text(self.config_claims, "config_claims")
        if not claims:
            raise ArchitectureFamilyRefused("config_claims cannot be empty")
        if any(claim != claim.strip().lower() for claim in claims):
            raise ArchitectureFamilyRefused("config claims must be canonical lowercase labels")
        requirements = tuple(self.requirements)
        if not requirements or any(
            not isinstance(item, ArchitectureNodeRequirement)
            for item in requirements
        ):
            raise ArchitectureFamilyRefused(
                "family contracts require ArchitectureNodeRequirement objects"
            )
        ids = tuple(item.requirement_id for item in requirements)
        if len(ids) != len(set(ids)):
            raise ArchitectureFamilyRefused("family requirement IDs must be unique")
        object.__setattr__(self, "config_claims", claims)
        object.__setattr__(self, "requirements", requirements)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "family_id": self.family_id,
            "revision": self.revision,
            "config_claims": list(self.config_claims),
            "requirements": [item.to_dict() for item in self.requirements],
            "description": self.description,
            "minimum_parameter_values": self.minimum_parameter_values,
            "claim_field": self.claim_field,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArchitectureFamilyContract":
        expected = {
            "schema", "family_id", "revision", "config_claims", "requirements",
            "description", "minimum_parameter_values", "claim_field",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ArchitectureFamilyRefused("architecture family contract fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise ArchitectureFamilyRefused("unsupported architecture family contract schema")
        try:
            contract = cls(
                family_id=payload["family_id"],
                revision=payload["revision"],
                config_claims=tuple(payload["config_claims"]),
                requirements=tuple(
                    ArchitectureNodeRequirement.from_dict(item)
                    for item in payload["requirements"]
                ),
                description=payload["description"],
                minimum_parameter_values=payload["minimum_parameter_values"],
                claim_field=payload["claim_field"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ArchitectureFamilyRefused):
                raise
            raise ArchitectureFamilyRefused("architecture family contract could not be reconstructed") from exc
        if contract.to_dict() != dict(payload):
            raise ArchitectureFamilyRefused("architecture family contract is not canonically normalized")
        return contract


@dataclass(frozen=True, slots=True)
class ArchitectureFamilyAssessment:
    """Digest-bound structural evidence for one family contract and graph."""

    family_id: str
    contract_digest: str
    model_id: str
    model_revision: str
    model_ground_digest: str
    graph_digest: str
    architecture_claim: str | tuple[str, ...] | None
    claim_valid: bool
    status: str
    matched_requirements: Mapping[str, tuple[str, ...]]
    missing_requirements: tuple[str, ...]
    matched_unresolved_node_ids: tuple[str, ...]
    conflict_reasons: tuple[str, ...]
    assessment_digest: str = ""

    SCHEMA = ARCHITECTURE_FAMILY_ASSESSMENT_SCHEMA

    def __post_init__(self) -> None:
        for value, label in (
            (self.family_id, "family_id"),
            (self.model_id, "model_id"),
            (self.model_revision, "model_revision"),
            (self.status, "status"),
        ):
            _require_text(value, label)
        _require_digest(self.contract_digest, "contract_digest")
        _require_digest(self.model_ground_digest, "model_ground_digest")
        _require_digest(self.graph_digest, "graph_digest")
        if self.architecture_claim is not None:
            if type(self.architecture_claim) is str:
                _require_text(self.architecture_claim, "architecture_claim")
            else:
                claims = _unique_text(self.architecture_claim, "architecture_claims")
                if not claims:
                    raise ArchitectureFamilyRefused("architecture_claims cannot be empty")
                object.__setattr__(self, "architecture_claim", claims)
        if type(self.claim_valid) is not bool:
            raise ArchitectureFamilyRefused("claim_valid must be boolean")
        if self.status not in {
            ASSESSMENT_SUPPORTED,
            ASSESSMENT_PARTIAL,
            ASSESSMENT_CONFLICT,
            ASSESSMENT_UNRESOLVED,
        }:
            raise ArchitectureFamilyRefused("architecture assessment status is invalid")
        matched = dict(self.matched_requirements)
        if any(type(key) is not str or not key.strip() for key in matched):
            raise ArchitectureFamilyRefused("matched requirement IDs must be non-empty text")
        normalized: dict[str, tuple[str, ...]] = {}
        for key, value in matched.items():
            ids = _unique_text(value, f"matched node IDs for {key}")
            normalized[key] = ids
        missing = _unique_text(self.missing_requirements, "missing_requirements")
        unresolved = _unique_text(
            self.matched_unresolved_node_ids,
            "matched_unresolved_node_ids",
        )
        conflicts = _unique_text(self.conflict_reasons, "conflict_reasons")
        frozen = MappingProxyType(dict(sorted(normalized.items())))
        object.__setattr__(self, "matched_requirements", frozen)
        object.__setattr__(self, "missing_requirements", missing)
        object.__setattr__(self, "matched_unresolved_node_ids", unresolved)
        object.__setattr__(self, "conflict_reasons", conflicts)
        computed = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.assessment_digest:
            _require_digest(self.assessment_digest, "assessment_digest")
            if self.assessment_digest != computed:
                raise ArchitectureFamilyRefused("architecture assessment digest mismatch")
        else:
            object.__setattr__(self, "assessment_digest", computed)

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "family_id": self.family_id,
            "contract_digest": self.contract_digest,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "model_ground_digest": self.model_ground_digest,
            "graph_digest": self.graph_digest,
            "architecture_claim": (
                list(self.architecture_claim)
                if isinstance(self.architecture_claim, tuple)
                else self.architecture_claim
            ),
            "claim_valid": self.claim_valid,
            "status": self.status,
            "matched_requirements": {
                key: list(value) for key, value in self.matched_requirements.items()
            },
            "missing_requirements": list(self.missing_requirements),
            "matched_unresolved_node_ids": list(self.matched_unresolved_node_ids),
            "conflict_reasons": list(self.conflict_reasons),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "assessment_digest": self.assessment_digest}

    @property
    def digest(self) -> str:
        return self.assessment_digest

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "ArchitectureFamilyAssessment":
        expected = set(cls.__dataclass_fields__) - {"assessment_digest"}
        expected |= {"schema", "assessment_digest"}
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ArchitectureFamilyRefused("architecture assessment fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise ArchitectureFamilyRefused("unsupported architecture assessment schema")
        try:
            return cls(
                family_id=payload["family_id"],
                contract_digest=payload["contract_digest"],
                model_id=payload["model_id"],
                model_revision=payload["model_revision"],
                model_ground_digest=payload["model_ground_digest"],
                graph_digest=payload["graph_digest"],
                architecture_claim=(
                    tuple(payload["architecture_claim"])
                    if isinstance(payload["architecture_claim"], list)
                    else payload["architecture_claim"]
                ),
                claim_valid=payload["claim_valid"],
                status=payload["status"],
                matched_requirements=payload["matched_requirements"],
                missing_requirements=tuple(payload["missing_requirements"]),
                matched_unresolved_node_ids=tuple(payload["matched_unresolved_node_ids"]),
                conflict_reasons=tuple(payload["conflict_reasons"]),
                assessment_digest=payload["assessment_digest"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ArchitectureFamilyRefused):
                raise
            raise ArchitectureFamilyRefused("architecture assessment could not be reconstructed") from exc


@dataclass(frozen=True, slots=True)
class ArchitectureFamilyClassification:
    """Aggregate result across multiple contracts; never hides multi-family ambiguity."""

    model_ground_digest: str
    graph_digest: str
    assessments: tuple[ArchitectureFamilyAssessment, ...]
    status: str
    selected_family_id: str | None
    classification_digest: str = ""

    SCHEMA = ARCHITECTURE_FAMILY_CLASSIFICATION_SCHEMA

    def __post_init__(self) -> None:
        _require_digest(self.model_ground_digest, "model_ground_digest")
        _require_digest(self.graph_digest, "graph_digest")
        assessments = tuple(self.assessments)
        if not assessments or any(
            not isinstance(item, ArchitectureFamilyAssessment) for item in assessments
        ):
            raise ArchitectureFamilyRefused("classification requires architecture assessments")
        family_ids = tuple(item.family_id for item in assessments)
        if len(family_ids) != len(set(family_ids)):
            raise ArchitectureFamilyRefused("classification family IDs must be unique")
        supported = [
            item.family_id for item in assessments
            if item.status == ASSESSMENT_SUPPORTED
        ]
        expected_status = (
            CLASSIFICATION_AMBIGUOUS if len(supported) > 1
            else CLASSIFICATION_SUPPORTED if len(supported) == 1
            else CLASSIFICATION_PARTIAL if any(
                item.status == ASSESSMENT_PARTIAL for item in assessments
            )
            else CLASSIFICATION_CONFLICT if any(
                item.status == ASSESSMENT_CONFLICT for item in assessments
            )
            else CLASSIFICATION_UNRESOLVED
        )
        if self.status != expected_status:
            raise ArchitectureFamilyRefused("classification status differs from its family assessments")
        expected_selected = supported[0] if len(supported) == 1 else None
        if self.selected_family_id != expected_selected:
            raise ArchitectureFamilyRefused("selected family differs from supported assessment set")
        if any(
            item.model_ground_digest != self.model_ground_digest
            or item.graph_digest != self.graph_digest
            for item in assessments
        ):
            raise ArchitectureFamilyRefused("family assessments refer to different graph or ModelGround identities")
        object.__setattr__(self, "assessments", assessments)
        computed = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.classification_digest:
            _require_digest(self.classification_digest, "classification_digest")
            if self.classification_digest != computed:
                raise ArchitectureFamilyRefused("classification digest mismatch")
        else:
            object.__setattr__(self, "classification_digest", computed)

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_ground_digest": self.model_ground_digest,
            "graph_digest": self.graph_digest,
            "assessments": [item.to_dict() for item in self.assessments],
            "status": self.status,
            "selected_family_id": self.selected_family_id,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "classification_digest": self.classification_digest}

    @property
    def digest(self) -> str:
        return self.classification_digest

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "ArchitectureFamilyClassification":
        expected = {
            "schema", "model_ground_digest", "graph_digest",
            "assessments", "status", "selected_family_id",
            "classification_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ArchitectureFamilyRefused("architecture classification fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise ArchitectureFamilyRefused("unsupported architecture classification schema")
        try:
            assessments = tuple(
                ArchitectureFamilyAssessment.from_dict(item)
                for item in payload["assessments"]
            )
            classification = cls(
                model_ground_digest=payload["model_ground_digest"],
                graph_digest=payload["graph_digest"],
                assessments=assessments,
                status=payload["status"],
                selected_family_id=payload["selected_family_id"],
                classification_digest=payload["classification_digest"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ArchitectureFamilyRefused):
                raise
            raise ArchitectureFamilyRefused(
                "architecture classification could not be reconstructed"
            ) from exc
        if classification.to_dict() != dict(payload):
            raise ArchitectureFamilyRefused(
                "architecture classification is not canonically normalized"
            )
        return classification


def _graph_output_ancestor_nodes(graph: NeuralGraphSpec) -> frozenset[str]:
    """Return nodes that contribute transitively to one of the declared graph outputs."""
    producer_by_value = {
        output_id: node
        for node in graph.nodes
        for output_id in node.outputs
    }
    pending = list(graph.graph_outputs)
    visited_values: set[str] = set()
    visited_nodes: set[str] = set()
    while pending:
        value_id = pending.pop()
        if value_id in visited_values:
            continue
        visited_values.add(value_id)
        producer = producer_by_value.get(value_id)
        if producer is None or producer.node_id in visited_nodes:
            continue
        visited_nodes.add(producer.node_id)
        pending.extend(producer.inputs)
    return frozenset(visited_nodes)


def _requirement_matches(
    requirement: ArchitectureNodeRequirement,
    graph: NeuralGraphSpec,
    relevant_node_ids: frozenset[str],
) -> tuple[str, ...]:
    graph_inputs = set(graph.graph_inputs)
    matched: list[str] = []
    distinct_values: set[str] = set()
    distinct_graph_inputs: set[str] = set()
    for node in graph.nodes:
        if node.node_id not in relevant_node_ids:
            continue
        if node.operation not in requirement.operation_aliases:
            continue
        if requirement.require_graph_input_edge and not graph_inputs.intersection(node.inputs):
            continue
        if requirement.graph_input_attribute is not None:
            graph_input_id = node.attributes.get(requirement.graph_input_attribute)
            if (
                type(graph_input_id) is not str
                or graph_input_id not in graph_inputs
                or graph_input_id not in node.inputs
            ):
                continue
            distinct_graph_inputs.add(graph_input_id)
        if requirement.distinct_attribute is not None:
            attribute = node.attributes.get(requirement.distinct_attribute)
            if type(attribute) is not str or not attribute.strip():
                continue
            if (
                requirement.allowed_distinct_attribute_values
                and attribute not in requirement.allowed_distinct_attribute_values
            ):
                continue
            distinct_values.add(attribute)
        matched.append(node.node_id)
    if len(matched) < requirement.minimum_matches:
        return tuple(matched)
    if (
        requirement.distinct_attribute is not None
        and len(distinct_values) < requirement.minimum_distinct_values
    ):
        return tuple(matched)
    if (
        requirement.graph_input_attribute is not None
        and len(distinct_graph_inputs) < requirement.minimum_distinct_graph_inputs
    ):
        return tuple(matched)
    return tuple(matched)


def _requirement_satisfied(
    requirement: ArchitectureNodeRequirement,
    node_ids: tuple[str, ...],
    graph: NeuralGraphSpec,
) -> bool:
    if len(node_ids) < requirement.minimum_matches:
        return False
    nodes = {node.node_id: node for node in graph.nodes}
    if requirement.distinct_attribute is not None:
        distinct = {
            nodes[node_id].attributes.get(requirement.distinct_attribute)
            for node_id in node_ids
            if (
                type(nodes[node_id].attributes.get(requirement.distinct_attribute)) is str
                and (
                    not requirement.allowed_distinct_attribute_values
                    or nodes[node_id].attributes.get(requirement.distinct_attribute)
                    in requirement.allowed_distinct_attribute_values
                )
            )
        }
        if len(distinct) < requirement.minimum_distinct_values:
            return False
    if requirement.graph_input_attribute is not None:
        graph_inputs = set(graph.graph_inputs)
        distinct_inputs = {
            nodes[node_id].attributes.get(requirement.graph_input_attribute)
            for node_id in node_ids
            if (
                type(nodes[node_id].attributes.get(requirement.graph_input_attribute)) is str
                and nodes[node_id].attributes.get(requirement.graph_input_attribute) in graph_inputs
                and nodes[node_id].attributes.get(requirement.graph_input_attribute) in nodes[node_id].inputs
            )
        }
        if len(distinct_inputs) < requirement.minimum_distinct_graph_inputs:
            return False
    return True


def assess_architecture_family(
    graph: NeuralGraphSpec,
    contract: ArchitectureFamilyContract,
) -> ArchitectureFamilyAssessment:
    """Assess one family using explicit model metadata and graph-pattern evidence."""
    if not isinstance(graph, NeuralGraphSpec):
        raise ArchitectureFamilyRefused("graph must be a NeuralGraphSpec")
    if not isinstance(contract, ArchitectureFamilyContract):
        raise ArchitectureFamilyRefused("contract must be an ArchitectureFamilyContract")

    architecture = graph.model_ground.architecture
    raw_claim = architecture.get(contract.claim_field)
    claim_valid = raw_claim is None or (
        (type(raw_claim) is str and bool(raw_claim.strip()))
        or (
            isinstance(raw_claim, (list, tuple))
            and bool(raw_claim)
            and all(type(item) is str and item.strip() for item in raw_claim)
            and len({item.strip().lower() for item in raw_claim}) == len(raw_claim)
        )
    )
    if type(raw_claim) is str and raw_claim.strip():
        claim: str | tuple[str, ...] | None = raw_claim.strip().lower()
    elif claim_valid and isinstance(raw_claim, (list, tuple)):
        claim = tuple(item.strip().lower() for item in raw_claim)
    else:
        claim = None

    matched: dict[str, tuple[str, ...]] = {}
    missing: list[str] = []
    unresolved: set[str] = set()
    any_match = False
    relevant_node_ids = _graph_output_ancestor_nodes(graph)
    for requirement in contract.requirements:
        node_ids = _requirement_matches(requirement, graph, relevant_node_ids)
        matched[requirement.requirement_id] = node_ids
        any_match = any_match or bool(node_ids)
        if not _requirement_satisfied(requirement, node_ids, graph):
            missing.append(requirement.requirement_id)
        for node_id in node_ids:
            node = next(item for item in graph.nodes if item.node_id == node_id)
            if node.semantics_status == SEMANTICS_UNRESOLVED:
                unresolved.add(node_id)

    parameter_values = tuple(sorted(graph.parameter_values))
    matched["model-parameter-values"] = parameter_values
    if len(parameter_values) < contract.minimum_parameter_values:
        missing.append("model-parameter-values")
    structural_complete = not missing
    claim_values = (
        (claim,) if isinstance(claim, str)
        else claim if isinstance(claim, tuple)
        else ()
    )
    claim_matches = any(item in contract.config_claims for item in claim_values)
    conflicts: list[str] = []
    if not claim_valid:
        conflicts.append("architecture_family_claim_is_not_nonempty_text")
    elif claim is not None and not claim_matches:
        conflicts.append("architecture_family_claim_does_not_match_contract")

    if conflicts:
        status = ASSESSMENT_CONFLICT
    elif not any_match:
        # An explicit claim with no corroborating graph pattern is incomplete
        # evidence, not an absence of classification intent.
        status = ASSESSMENT_PARTIAL if claim_matches else ASSESSMENT_UNRESOLVED
    elif missing or unresolved or claim is None:
        status = ASSESSMENT_PARTIAL
    else:
        status = ASSESSMENT_SUPPORTED

    return ArchitectureFamilyAssessment(
        family_id=contract.family_id,
        contract_digest=contract.digest,
        model_id=graph.model_ground.model_id,
        model_revision=graph.model_ground.revision,
        model_ground_digest=graph.model_ground.digest,
        graph_digest=graph.digest,
        architecture_claim=claim,
        claim_valid=claim_valid,
        status=status,
        matched_requirements=matched,
        missing_requirements=tuple(missing),
        matched_unresolved_node_ids=tuple(sorted(unresolved)),
        conflict_reasons=tuple(conflicts),
    )


def assess_architecture_families(
    graph: NeuralGraphSpec,
    contracts: Sequence[ArchitectureFamilyContract] | None = None,
) -> ArchitectureFamilyClassification:
    """Assess all supplied family contracts and explicitly expose ambiguity."""
    if contracts is None:
        contracts = standard_architecture_family_contracts()
    if isinstance(contracts, (str, bytes)) or not isinstance(contracts, Sequence):
        raise ArchitectureFamilyRefused("contracts must be a finite sequence")
    contract_tuple = tuple(contracts)
    if not contract_tuple:
        raise ArchitectureFamilyRefused("at least one family contract is required")
    assessments = tuple(
        assess_architecture_family(graph, contract)
        for contract in contract_tuple
    )
    supported = [
        item.family_id for item in assessments
        if item.status == ASSESSMENT_SUPPORTED
    ]
    status = (
        CLASSIFICATION_AMBIGUOUS if len(supported) > 1
        else CLASSIFICATION_SUPPORTED if len(supported) == 1
        else CLASSIFICATION_PARTIAL if any(
            item.status == ASSESSMENT_PARTIAL for item in assessments
        )
        else CLASSIFICATION_CONFLICT if any(
            item.status == ASSESSMENT_CONFLICT for item in assessments
        )
        else CLASSIFICATION_UNRESOLVED
    )
    return ArchitectureFamilyClassification(
        model_ground_digest=graph.model_ground.digest,
        graph_digest=graph.digest,
        assessments=assessments,
        status=status,
        selected_family_id=supported[0] if len(supported) == 1 else None,
    )


class ArchitectureFamilyVerifier:
    """Independent deterministic verifier for one family assessment or an aggregate classification."""

    def verify_assessment(
        self,
        graph: NeuralGraphSpec,
        contract: ArchitectureFamilyContract,
        assessment: ArchitectureFamilyAssessment,
    ) -> bool:
        try:
            expected = assess_architecture_family(graph, contract)
            return expected.to_dict() == assessment.to_dict()
        except (ArchitectureFamilyRefused, TypeError, ValueError):
            return False

    def verify_classification(
        self,
        graph: NeuralGraphSpec,
        contracts: Sequence[ArchitectureFamilyContract],
        classification: ArchitectureFamilyClassification,
    ) -> bool:
        try:
            expected = assess_architecture_families(graph, contracts)
            return expected.to_dict() == classification.to_dict()
        except (ArchitectureFamilyRefused, TypeError, ValueError):
            return False


def standard_architecture_family_contracts() -> tuple[ArchitectureFamilyContract, ...]:
    """Return the versioned, composable M6-B family-pattern contract set."""
    return (
        ArchitectureFamilyContract(
            family_id="dense-ffn",
            revision="1",
            config_claims=("dense", "dense-ffn", "dense-transformer"),
            description="Two or more dense projections with an explicit pointwise nonlinearity.",
            minimum_parameter_values=2,
            requirements=(
                ArchitectureNodeRequirement(
                    "projection-pair",
                    ("dense_projection", "gemm", "linear", "matmul"),
                    minimum_matches=2,
                ),
                ArchitectureNodeRequirement(
                    "pointwise-nonlinearity",
                    ("activation", "gelu", "geglu", "relu", "silu", "swiglu", "tanh"),
                    minimum_matches=1,
                ),
            ),
        ),
        ArchitectureFamilyContract(
            family_id="hybrid-linear-attention",
            revision="1",
            config_claims=(
                "hybrid-linear-attention",
                "linear-attention-hybrid",
                "hybrid-attention",
            ),
            description="Projection, causal convolution, recurrent/linear attention update, and gating subgraph.",
            minimum_parameter_values=2,
            requirements=(
                ArchitectureNodeRequirement(
                    "projections",
                    ("dense_projection", "gemm", "linear", "matmul"),
                    minimum_matches=2,
                ),
                ArchitectureNodeRequirement(
                    "causal-convolution",
                    ("causal_conv1d", "conv1d", "depthwise_conv1d"),
                ),
                ArchitectureNodeRequirement(
                    "linear-or-recurrent-update",
                    ("delta_rule", "gated_delta_update", "linear_attention", "recurrent_update"),
                ),
                ArchitectureNodeRequirement(
                    "gate",
                    ("gate", "gated_norm", "output_gate", "sigmoid"),
                ),
            ),
        ),
        ArchitectureFamilyContract(
            family_id="moe-routing",
            revision="1",
            config_claims=("moe", "moe-routing", "mixture-of-experts"),
            description="Router, expert dispatch, multiple explicitly identified expert branches, and expert combine.",
            minimum_parameter_values=2,
            requirements=(
                ArchitectureNodeRequirement(
                    "router",
                    ("moe_router", "router", "topk_router"),
                ),
                ArchitectureNodeRequirement(
                    "expert-dispatch",
                    ("dispatch_experts", "expert_dispatch"),
                ),
                ArchitectureNodeRequirement(
                    "expert-branches",
                    ("expert", "expert_mlp", "expert_projection", "linear", "matmul"),
                    minimum_matches=2,
                    distinct_attribute="expert_id",
                    minimum_distinct_values=2,
                ),
                ArchitectureNodeRequirement(
                    "expert-combine",
                    ("combine_experts", "expert_combine", "weighted_expert_sum"),
                ),
            ),
        ),
        ArchitectureFamilyContract(
            family_id="multimodal-subgraph",
            revision="1",
            config_claims=("multimodal", "multimodal-subgraph", "vision-language"),
            description="At least two modality-typed input encoders connected to a fusion operation.",
            minimum_parameter_values=2,
            requirements=(
                ArchitectureNodeRequirement(
                    "modality-encoders",
                    ("encoder", "modality_encoder", "audio_encoder", "image_encoder", "text_encoder", "video_encoder"),
                    minimum_matches=2,
                    distinct_attribute="modality",
                    minimum_distinct_values=2,
                    allowed_distinct_attribute_values=SUPPORTED_MODALITIES,
                    require_graph_input_edge=True,
                    graph_input_attribute="modality_input",
                    minimum_distinct_graph_inputs=2,
                ),
                ArchitectureNodeRequirement(
                    "multimodal-fusion",
                    ("alignment_fusion", "concat_fusion", "cross_attention", "multimodal_fusion", "fusion"),
                ),
            ),
        ),
    )
