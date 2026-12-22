"""Three independent semantic HNSW graphs plus cross-layer structural edges."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import hnswlib
import numpy as np

from preprocess import Hierarchy
from vector_representation import DualVector

CHUNK, BLOCK, ITEM = 0, 1, 2
LAYER_NAMES = {ITEM: "item", BLOCK: "block", CHUNK: "chunk"}
INDEX_FORMAT = "hire-hnsw-native-v1"


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 1.0 if denom == 0 else 1.0 - float(np.dot(left, right) / denom)


def layer_weights(layer: int, gamma: float = 2.0, highest_layer: int = ITEM) -> tuple[float, float]:
    schema = 1.0 / (1.0 + math.exp(-gamma * (2.0 * layer / highest_layer - 1.0)))
    return schema, 1.0 - schema


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, np.float32(1e-12))


@dataclass
class NSWGraph:
    """One paper-level NSW layer backed by hnswlib's C++ HNSW index.

    Each schema/content segment is normalized independently and scaled by
    ``sqrt(layer_weight)``. Inner-product distance on the resulting vector is
    therefore exactly the weighted dual-view cosine distance from Eq. (5).
    """

    layer: int
    vectors: dict[str, DualVector] = field(repr=False)
    m: int = 16
    gamma: float = 2.0
    ef_construction: int = 64
    random_seed: int = 100
    _index: hnswlib.Index | None = field(default=None, init=False, repr=False)
    _node_to_label: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _label_to_node: list[str] = field(default_factory=list, init=False, repr=False)
    _schema_dim: int = field(default=0, init=False, repr=False)
    _content_dim: int = field(default=0, init=False, repr=False)

    @property
    def entry_point(self) -> str | None:
        return self._label_to_node[0] if self._label_to_node else None

    def __len__(self) -> int:
        return len(self._label_to_node)

    def _set_dimensions(self, vector: DualVector) -> None:
        schema = np.asarray(vector.schema)
        content = np.asarray(vector.content)
        if schema.ndim != 1 or content.ndim != 1:
            raise ValueError("DualVector schema and content values must be one-dimensional")
        if not self._schema_dim and not self._content_dim:
            self._schema_dim, self._content_dim = int(schema.size), int(content.size)
        elif schema.size != self._schema_dim or content.size != self._content_dim:
            raise ValueError(
                f"Inconsistent DualVector dimensions: expected "
                f"({self._schema_dim}, {self._content_dim}), got ({schema.size}, {content.size})"
            )

    def _transform_many(self, values: Iterable[DualVector]) -> np.ndarray:
        values = list(values)
        if not values:
            return np.empty((0, self._schema_dim + self._content_dim), dtype=np.float32)
        for vector in values:
            self._set_dimensions(vector)
        schema = _normalize_rows(np.stack([vector.schema for vector in values]))
        content = _normalize_rows(np.stack([vector.content for vector in values]))
        schema_weight, content_weight = layer_weights(self.layer, self.gamma)
        schema *= np.float32(math.sqrt(schema_weight))
        content *= np.float32(math.sqrt(content_weight))
        return np.ascontiguousarray(np.concatenate([schema, content], axis=1), dtype=np.float32)

    def _transform_one(self, vector: DualVector) -> np.ndarray:
        return self._transform_many([vector])[0]

    def _ensure_index(self, capacity: int) -> None:
        if self._index is not None:
            if capacity > self._index.get_max_elements():
                self._index.resize_index(capacity)
            return
        if self._schema_dim + self._content_dim <= 0:
            raise ValueError("Cannot initialize an HNSW graph before vector dimensions are known")
        self._index = hnswlib.Index(space="ip", dim=self._schema_dim + self._content_dim)
        self._index.init_index(
            max_elements=max(1, capacity),
            M=self.m,
            ef_construction=self.ef_construction,
            random_seed=self.random_seed,
        )

    def add_many(self, node_ids: Iterable[str], batch_size: int = 1024) -> None:
        pending = [node_id for node_id in node_ids if node_id not in self._node_to_label]
        if not pending:
            return
        missing = [node_id for node_id in pending if node_id not in self.vectors]
        if missing:
            raise KeyError(f"Missing vectors for {len(missing)} nodes; first missing id: {missing[0]}")
        self._set_dimensions(self.vectors[pending[0]])
        self._ensure_index(len(self) + len(pending))
        for start in range(0, len(pending), batch_size):
            batch_ids = pending[start : start + batch_size]
            labels = np.arange(len(self), len(self) + len(batch_ids), dtype=np.int64)
            matrix = self._transform_many(self.vectors[node_id] for node_id in batch_ids)
            self._index.add_items(matrix, labels)
            for node_id, label in zip(batch_ids, labels.tolist()):
                self._node_to_label[node_id] = label
                self._label_to_node.append(node_id)

    def add(self, node_id: str, ef_construction: int | None = None) -> None:
        # Keep the former public API; construction ef belongs to the HNSW index
        # and is fixed when the index is initialized.
        if ef_construction is not None and self._index is None:
            self.ef_construction = ef_construction
        self.add_many([node_id], batch_size=1)

    def compact(self) -> None:
        """Release duplicate source vectors after hnswlib has copied them."""
        self.vectors = {}

    def distance(self, query: DualVector, node_id: str) -> float:
        if self._index is None or node_id not in self._node_to_label:
            raise KeyError(node_id)
        query_vector = self._transform_one(query)
        target = np.asarray(self._index.get_items([self._node_to_label[node_id]])[0], dtype=np.float32)
        return 1.0 - float(np.dot(query_vector, target))

    def pair_distance(self, left: str, right: str) -> float:
        if self._index is None or left not in self._node_to_label or right not in self._node_to_label:
            raise KeyError(left if left not in self._node_to_label else right)
        labels = [self._node_to_label[left], self._node_to_label[right]]
        pair = np.asarray(self._index.get_items(labels), dtype=np.float32)
        return 1.0 - float(np.dot(pair[0], pair[1]))

    def search(
        self,
        query: DualVector,
        top_k: int,
        ef: int,
        entry_points: list[str] | None = None,
        exclude: set[str] | None = None,
    ) -> list[tuple[float, str]]:
        if self._index is None or top_k <= 0 or not self._label_to_node:
            return []
        exclude = exclude or set()
        available = len(self) - sum(node_id in self._node_to_label for node_id in exclude)
        k = min(top_k, available)
        if k <= 0:
            return []

        query_vector = self._transform_one(query)[None, :]
        label_filter: Callable[[int], bool] | None = None
        if exclude:
            excluded_labels = {self._node_to_label[node_id] for node_id in exclude if node_id in self._node_to_label}
            label_filter = lambda label: label not in excluded_labels

        valid_entries = list(dict.fromkeys(
            node_id for node_id in (entry_points or []) if node_id in self._node_to_label and node_id not in exclude
        ))
        search_ef = max(k, ef)
        if entry_points and not valid_entries:
            return []
        if valid_entries or exclude:
            if not hasattr(self._index, "knn_query_from_entry_points"):
                raise RuntimeError(
                    "The hierarchy-aware hnswlib extension is not installed. "
                    "Install the bundled hnswlib-hire package in this Python environment."
                )
            if not valid_entries:
                valid_entries = [self.entry_point] if self.entry_point is not None else []
            if not valid_entries or valid_entries[0] in exclude:
                return []
            labels, distances = self._index.knn_query_from_entry_points(
                query_vector,
                [self._node_to_label[node_id] for node_id in valid_entries],
                k=k,
                ef=search_ef,
                filter=label_filter,
            )
        else:
            self._index.set_ef(search_ef)
            labels, distances = self._index.knn_query(
                query_vector, k=k, num_threads=1 if label_filter else -1, filter=label_filter
            )
        return [
            (float(distance), self._label_to_node[int(label)])
            for label, distance in zip(labels[0], distances[0])
        ]

    def upgrade_legacy(self) -> None:
        """Convert a graph loaded from an older pure-Python NSW pickle."""
        if "_index" in self.__dict__:
            return
        legacy_vectors = self.vectors
        legacy_order = list(getattr(self, "adjacency", legacy_vectors))
        self.ef_construction = 64
        self.random_seed = 100
        self._index = None
        self._node_to_label = {}
        self._label_to_node = []
        self._schema_dim = 0
        self._content_dim = 0
        self.add_many(legacy_order)
        self.compact()
        self.__dict__.pop("adjacency", None)
        self.__dict__.pop("entry_point", None)


@dataclass
class HierarchyAwareIndex:
    graphs: dict[int, NSWGraph]
    children: dict[str, list[str]]
    parent: dict[str, str]
    item_for_node: dict[str, str]

    @classmethod
    def build(
        cls,
        hierarchy: Hierarchy,
        vectors: dict[str, DualVector],
        m: int | dict[int, int] = 16,
        gamma: float = 2.0,
        ef_construction: int = 64,
    ) -> "HierarchyAwareIndex":
        nodes = {
            ITEM: [item.id for item in hierarchy.items],
            BLOCK: [block.id for item in hierarchy.items for block in item.children],
            CHUNK: [chunk.id for item in hierarchy.items for block in item.children for chunk in block.children],
        }
        graphs = {}
        for layer, node_ids in nodes.items():
            layer_m = m[layer] if isinstance(m, dict) else m
            layer_vectors = {node_id: vectors[node_id] for node_id in node_ids}
            graph = NSWGraph(layer, layer_vectors, layer_m, gamma, ef_construction)
            graph.add_many(node_ids)
            graph.compact()
            graphs[layer] = graph

        children: dict[str, list[str]] = {}
        parent: dict[str, str] = {}
        item_for_node: dict[str, str] = {}
        for item in hierarchy.items:
            item_for_node[item.id] = item.id
            children[item.id] = [block.id for block in item.children]
            for block in item.children:
                parent[block.id] = item.id
                item_for_node[block.id] = item.id
                children[block.id] = [chunk.id for chunk in block.children]
                for chunk in block.children:
                    parent[chunk.id] = block.id
                    item_for_node[chunk.id] = item.id
        return cls(graphs, children, parent, item_for_node)

    def save(self, path: str | Path) -> None:
        """Persist metadata plus one native hnswlib index file per non-empty layer."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        graph_metadata: dict[int, dict[str, object]] = {}
        for layer, graph in self.graphs.items():
            index_name: str | None = None
            index_bytes = 0
            if graph._index is not None:
                layer_name = LAYER_NAMES.get(layer, f"layer-{layer}")
                index_path = path.with_name(f"{path.stem}.{layer_name}.hnsw")
                temporary_index = index_path.with_name(f"{index_path.name}.tmp")
                graph._index.save_index(str(temporary_index))
                temporary_index.replace(index_path)
                index_name = index_path.name
                index_bytes = index_path.stat().st_size
            graph_metadata[layer] = {
                "layer": graph.layer,
                "m": graph.m,
                "gamma": graph.gamma,
                "ef_construction": graph.ef_construction,
                "random_seed": graph.random_seed,
                "label_to_node": graph._label_to_node,
                "schema_dim": graph._schema_dim,
                "content_dim": graph._content_dim,
                "index_file": index_name,
                "index_bytes": index_bytes,
            }

        payload = {
            "format": INDEX_FORMAT,
            "graphs": graph_metadata,
            "children": self.children,
            "parent": self.parent,
            "item_for_node": self.item_for_node,
        }
        temporary_metadata = path.with_name(f"{path.name}.tmp")
        with temporary_metadata.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_metadata.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "HierarchyAwareIndex":
        path = Path(path)
        with path.open("rb") as stream:
            value = pickle.load(stream)
        if isinstance(value, dict) and value.get("format") == INDEX_FORMAT:
            graphs: dict[int, NSWGraph] = {}
            for raw_layer, metadata in value["graphs"].items():
                layer = int(raw_layer)
                graph = NSWGraph(
                    layer=int(metadata["layer"]),
                    vectors={},
                    m=int(metadata["m"]),
                    gamma=float(metadata["gamma"]),
                    ef_construction=int(metadata["ef_construction"]),
                    random_seed=int(metadata["random_seed"]),
                )
                graph._label_to_node = list(metadata["label_to_node"])
                graph._node_to_label = {
                    node_id: label for label, node_id in enumerate(graph._label_to_node)
                }
                graph._schema_dim = int(metadata["schema_dim"])
                graph._content_dim = int(metadata["content_dim"])
                index_name = metadata["index_file"]
                if index_name is not None:
                    index_path = path.parent / str(index_name)
                    if not index_path.is_file():
                        raise FileNotFoundError(f"Native HNSW index file is missing: {index_path}")
                    expected_bytes = int(metadata["index_bytes"])
                    if expected_bytes and index_path.stat().st_size != expected_bytes:
                        raise ValueError(f"Native HNSW index file size does not match metadata: {index_path}")
                    graph._index = hnswlib.Index(
                        space="ip", dim=graph._schema_dim + graph._content_dim
                    )
                    graph._index.load_index(str(index_path))
                    if graph._index.get_current_count() != len(graph):
                        raise ValueError(f"Native HNSW node count does not match metadata: {index_path}")
                graphs[layer] = graph
            return cls(graphs, value["children"], value["parent"], value["item_for_node"])
        if not isinstance(value, cls):
            raise TypeError("Artifact is not a HierarchyAwareIndex")
        for graph in value.graphs.values():
            graph.upgrade_legacy()
        return value
