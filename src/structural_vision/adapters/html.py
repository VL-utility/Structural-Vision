"""Non-executing HTML structure observer based on the standard library parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser

from ..features import text_features
from ..models import Observation, ObservationUnit, Relationship
from .base import decode_text, provenance, source_fingerprint


_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


@dataclass
class _Element:
    id: str
    tag: str
    depth: int
    order: int
    attributes: dict[str, str]
    text_parts: list[str] = field(default_factory=list)


class _TreeParser(HTMLParser):
    def __init__(self, max_nodes: int) -> None:
        super().__init__(convert_charrefs=True)
        self.max_nodes = max_nodes
        self.elements: list[_Element] = []
        self.relationships: list[Relationship] = []
        self.stack: list[str] = []
        self.by_id: dict[str, _Element] = {}
        self.text_outside: list[str] = []
        self.truncated = False
        self._root = _Element("html:root", "document", 0, 0, {})
        self.by_id[self._root.id] = self._root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if len(self.elements) >= self.max_nodes:
            self.truncated = True
            return
        normalized = {key.lower(): (value or "") for key, value in attrs}
        index = len(self.elements)
        depth = len(self.stack) + 1
        unit_id = f"element:{index}"
        element = _Element(unit_id, tag.lower(), depth, index, normalized)
        self.elements.append(element)
        self.by_id[unit_id] = element
        parent = self.stack[-1] if self.stack else self._root.id
        self.relationships.append(Relationship(parent, unit_id, "contains"))
        if tag.lower() not in _VOID_TAGS:
            self.stack.append(unit_id)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in _VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, -1, -1):
            element = self.by_id[self.stack[index]]
            if element.tag == tag.lower():
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if self.stack:
            self.by_id[self.stack[-1]].text_parts.append(data)
        else:
            self.text_outside.append(data)


class HTMLAdapter:
    """Parse supplied HTML without executing scripts or fetching referenced resources."""

    def __init__(self, max_nodes: int = 10_000, max_chars: int = 2_000_000) -> None:
        if max_nodes < 1 or max_chars < 1:
            raise ValueError("HTML limits must be positive")
        self.max_nodes = max_nodes
        self.max_chars = max_chars

    def observe(self, payload: bytes | str, source: str = "memory") -> Observation:
        text = decode_text(payload) if isinstance(payload, bytes) else payload
        observed = text[: self.max_chars]
        encoded = observed.encode("utf-8", errors="replace")
        parser = _TreeParser(self.max_nodes)
        parser.feed(observed)
        parser.close()

        elements = [parser._root, *parser.elements]
        units: list[ObservationUnit] = []
        for element in elements:
            element_text = "".join(element.text_parts)
            tag_features = {f"html.tag_is_{element.tag}": 1.0}
            attrs = element.attributes
            features = {
                **text_features(element_text),
                **tag_features,
                "html.depth": float(element.depth),
                "html.attribute_count": float(len(attrs)),
                "html.has_href": float("href" in attrs),
                "html.has_src": float("src" in attrs),
                "html.has_id": float("id" in attrs),
                "html.has_class": float("class" in attrs),
                "html.is_interactive": float(element.tag in {"a", "button", "input", "select", "textarea"}),
            }
            metadata = {"tag": element.tag, "attribute_names": sorted(attrs)}
            if "href" in attrs:
                metadata["href_present"] = True
            if "src" in attrs:
                metadata["src_present"] = True
            units.append(
                ObservationUnit(
                    id=element.id,
                    modality="html",
                    kind="html_element" if element.id != "html:root" else "html_document",
                    features=features,
                    position={"depth": float(element.depth), "order": float(element.order)},
                    provenance=provenance(source, element.id),
                    metadata=metadata,
                )
            )

        root_text = "".join(parser.text_outside) + "".join("".join(element.text_parts) for element in parser.elements)
        units[0] = ObservationUnit(
            id="html:root",
            modality="html",
            kind="html_document",
            features={
                **text_features(root_text),
                "html.element_count": float(len(parser.elements)),
                "html.truncated": float(parser.truncated or len(text) > len(observed)),
            },
            position={"depth": 0.0, "order": 0.0},
            provenance=provenance(source, "document"),
            metadata={"source": source},
        )
        return Observation(
            source_id=source_fingerprint(source, encoded),
            modality="html",
            units=tuple(units),
            relationships=tuple(parser.relationships),
            metadata={
                "source": source,
                "element_count": len(parser.elements),
                "truncated": parser.truncated or len(text) > len(observed),
                "scripts_executed": False,
                "resources_fetched": False,
            },
        )
