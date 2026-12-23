"""The ontology as a graph: objects are nodes, declared links are edges.

Built once per tool from the Ontology service's graph and object views, then read
by every tool without another call. networkx answers the structural questions:
which objects lie near one the question names, and which chain of links joins two
objects. A link is kept as a directed edge from its ``source`` side; paths are
found over the undirected view, since a join can walk a link either way.
"""

from itertools import islice, product
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx  # type: ignore[import-untyped]

from .errors import NoPathError, UnknownObjectError
from .model import BusinessObject, Link, PathStep, Property

#: Equal-length paths compared before one is picked; bounds the work on a dense graph.
MAX_TIED_PATHS = 64


class OntologyGraph:
    """One ontology's objects and links, with the walks between them."""

    def __init__(
        self, name: str, objects: Iterable[BusinessObject], links: Iterable[Link]
    ) -> None:
        self.name = name
        self._objects = {o.name: o for o in objects}
        self._links = tuple(link for link in links if self._connects(link))
        self._graph = nx.MultiDiGraph()
        self._graph.add_nodes_from(self._objects)
        for link in self._links:
            # Keyed by the declaring side too: two links of one name running
            # opposite ways between two objects stay two edges when undirected.
            self._graph.add_edge(
                link.source, link.target, key=f"{link.source}.{link.name}", link=link
            )
        # A statement walks a link either way, so paths are found undirected.
        self._undirected = self._graph.to_undirected()

    @classmethod
    def from_service(
        cls,
        name: str,
        graph: Mapping[str, Any],
        views: Mapping[str, Mapping[str, Any]],
    ) -> "OntologyGraph":
        """Build from ``GET /graph`` and each object's ``GET /graph/objects/{name}``.

        The listing names objects and links; a view adds the object's properties.
        An object without a view keeps what the listing says of it.
        """
        listed = [o for o in graph.get("objects") or [] if o and o.get("name")]
        return cls(
            name,
            (_object(o, views.get(str(o["name"])) or {}) for o in listed),
            (_link(r) for r in graph.get("relationships") or [] if r),
        )

    @property
    def objects(self) -> tuple[BusinessObject, ...]:
        """Every object, by name."""
        return tuple(self._objects[n] for n in sorted(self._objects))

    @property
    def links(self) -> tuple[Link, ...]:
        """Every link, by source then name."""
        return tuple(sorted(self._links, key=lambda k: (k.source, k.name)))

    def object(self, name: str) -> BusinessObject:
        """The object called ``name``, matching case-insensitively.

        Raises:
            UnknownObjectError: no object has that name.
        """
        found = self._objects.get(name)
        if found is not None:
            return found
        lowered = name.strip().lower()
        for candidate in self._objects.values():
            if candidate.name.lower() == lowered:
                return candidate
        raise UnknownObjectError(name, self._objects)

    def links_of(self, name: str) -> tuple[Link, ...]:
        """Every link that touches the object, from either side."""
        node = self.object(name).name
        edges = list(self._graph.out_edges(node, data="link")) + list(
            self._graph.in_edges(node, data="link")
        )
        unique = {(link.source, link.name): link for _, _, link in edges}
        return tuple(unique[k] for k in sorted(unique))

    def neighbourhood(self, names: Sequence[str], depth: int = 1) -> tuple[str, ...]:
        """The objects within ``depth`` links of any of ``names``, those included."""
        found: set[str] = set()
        for name in names:
            start = self.object(name).name
            found.update(
                nx.single_source_shortest_path_length(
                    self._undirected, start, cutoff=depth
                )
            )
        return tuple(sorted(found))

    def path(self, source: str, target: str) -> tuple[PathStep, ...]:
        """The shortest chain of links from ``source`` to ``target``.

        The first of :meth:`paths`. An object's path to itself is empty.

        Raises:
            UnknownObjectError: either name is no object.
            NoPathError: no chain of links connects them.
        """
        return self.paths(source, target, limit=1)[0]

    def paths(
        self, source: str, target: str, limit: int = 3
    ) -> tuple[tuple[PathStep, ...], ...]:
        """The shortest chains of links from ``source`` to ``target``.

        Two chains of the same length can mean different things (a claim reaches
        its policy through its coverage or through the insured object), so up to
        ``limit`` are returned for the caller to choose by meaning. They are
        ordered by their link names, so the same question always gets the same
        answer, whatever order the service listed the links in.

        Raises:
            UnknownObjectError: either name is no object.
            NoPathError: no chain of links connects them.
        """
        start, end = self.object(source).name, self.object(target).name
        try:
            node_paths = list(
                islice(
                    nx.all_shortest_paths(self._undirected, start, end), MAX_TIED_PATHS
                )
            )
        except nx.NetworkXNoPath as missing:
            raise NoPathError(start, end) from missing
        chains = islice(
            (chain for nodes in node_paths for chain in self._chains(nodes)),
            MAX_TIED_PATHS,
        )
        ordered = sorted(chains, key=lambda steps: [s.link.name for s in steps])
        return tuple(ordered[:limit])

    def join_tree(self, names: Sequence[str]) -> tuple[PathStep, ...]:
        """The links that join every object in ``names`` into one statement.

        Built greedily: each object not yet joined is reached by the shortest
        path from the nearest object already joined, in the order given, so the
        same names always give the same joins. Every hop starts at an object
        already joined, and no object is joined twice.

        Raises:
            UnknownObjectError: a name is no object.
            NoPathError: no chain of links reaches one of them.
        """
        wanted = list(dict.fromkeys(self.object(n).name for n in names))
        if not wanted:
            return ()
        joined = [wanted[0]]
        steps: list[PathStep] = []
        for target in wanted[1:]:
            if target in joined:
                continue
            nearest: tuple[PathStep, ...] | None = None
            for start in joined:
                try:
                    found = self.path(start, target)
                except NoPathError:
                    continue
                if nearest is None or len(found) < len(nearest):
                    nearest = found
            if nearest is None:
                raise NoPathError(joined[0], target)
            for step in nearest:
                steps.append(step)
                joined.append(step.end)
        return tuple(steps)

    def _chains(self, nodes: Sequence[str]) -> Iterable[tuple[PathStep, ...]]:
        """Every way to walk ``nodes``: one chain per choice of parallel link."""
        hops = [
            [
                PathStep(link=link, forward=link.source == start)
                for link in sorted(
                    (
                        d["link"]
                        for d in self._undirected.get_edge_data(start, end).values()
                    ),
                    key=lambda link: link.name,
                )
            ]
            for start, end in zip(nodes, nodes[1:], strict=False)
        ]
        return product(*hops)

    def _connects(self, link: Link) -> bool:
        return link.source in self._objects and link.target in self._objects


def _object(summary: Mapping[str, Any], view: Mapping[str, Any]) -> BusinessObject:
    keys = view.get("keys") or summary.get("keys") or [summary.get("key")]
    return BusinessObject(
        name=str(summary["name"]),
        label=_text(view.get("label") or summary.get("label")),
        description=_one_line(view.get("description") or summary.get("description")),
        key=tuple(str(k) for k in keys if k),
        domain=_text(summary.get("domain")),
        synonyms=_names(summary.get("synonyms")),
        properties=tuple(
            _property(p) for p in view.get("properties") or [] if p and p.get("name")
        ),
    )


def _property(source: Mapping[str, Any]) -> Property:
    return Property(
        name=str(source["name"]),
        type=_short_type(source.get("range") or source.get("kind")),
        label=_text(source.get("label")),
        description=_one_line(source.get("description")),
        synonyms=_names(source.get("synonyms")),
        aggregations=_names(source.get("aggregations")),
    )


def _link(source: Mapping[str, Any]) -> Link:
    join = source.get("join") or {}
    return Link(
        name=str(source.get("name") or source.get("label") or ""),
        source=str(source.get("from")),
        target=str(source.get("to")),
        cardinality=_text(source.get("cardinality")),
        label=_text(source.get("label")),
        description=_one_line(source.get("description")),
        source_property=_text(join.get("fromProperty")),
        target_property=_text(join.get("toProperty")),
    )


def _short_type(value: Any) -> str:
    """``xsd:decimal`` read as ``decimal``: the prefix tells the model nothing."""
    text = str(value or "text")
    return text.split(":", 1)[1] if ":" in text else text


def _one_line(text: Any) -> str | None:
    return " ".join(str(text).split()) if text else None


def _text(value: Any) -> str | None:
    return str(value) if value else None


def _names(values: Any) -> tuple[str, ...]:
    return tuple(str(v) for v in values or [] if v)
