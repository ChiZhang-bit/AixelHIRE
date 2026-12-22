"""Online coarse-to-fine retrieval (paper Section 4.2.2).

This layer intentionally depends on ``HierarchyAwareIndex`` rather than
importing hnswlib directly. The index module owns the native backend; retrieval
only supplies query vectors, hierarchy-derived entry points, and per-layer
search widths while preserving the Item -> Block -> Chunk transition.
"""

from __future__ import annotations

from dataclasses import dataclass

from indexing.hierarchy_index import BLOCK, CHUNK, ITEM, HierarchyAwareIndex
from preprocess import Hierarchy
from vector_representation import DualVector


@dataclass
class RetrievalResult:
    item_id: str
    chunk_id: str
    distance: float
    item_content: str
    chunk_content: str
    item_aliases: list[str]
    support_score: float | None = None


class CoarseToFineRetriever:
    def __init__(self, index: HierarchyAwareIndex, hierarchy: Hierarchy,
                 top_k: int = 5, ef_block: int = 32, ef_chunk: int = 128,
                 chunk_candidate_multiplier: int = 4):
        self.index, self.hierarchy, self.top_k = index, hierarchy, top_k
        self.ef_block, self.ef_chunk = ef_block, ef_chunk
        self.chunk_candidate_multiplier = chunk_candidate_multiplier
        self.units = hierarchy.by_id()

    def retrieve(self, query: DualVector, result_k: int | None = None) -> list[RetrievalResult]:
        result_k = result_k or self.top_k
        item_graph = self.index.graphs[ITEM]
        item_hits = item_graph.search(query, result_k, len(item_graph))
        block_entries = list(dict.fromkeys(
            child for _, node in item_hits for child in self.index.children.get(node, [])
        ))
        block_hits = self.index.graphs[BLOCK].search(query, result_k, self.ef_block, block_entries)
        chunk_entries = list(dict.fromkeys(
            child for _, node in block_hits for child in self.index.children.get(node, [])
        ))
        chunk_count = max(result_k, result_k * self.chunk_candidate_multiplier)
        chunk_hits = self.index.graphs[CHUNK].search(query, chunk_count, self.ef_chunk, chunk_entries)
        output, seen = [], set()
        for distance, chunk_id in chunk_hits:
            item_id = self.index.item_for_node[chunk_id]
            if item_id in seen:
                continue
            seen.add(item_id)
            item = self.units[item_id]
            aliases = list(dict.fromkeys([item_id, *item.metadata.get("aliases", [])]))
            output.append(RetrievalResult(item_id, chunk_id, distance, item.content,
                                          self.units[chunk_id].content, aliases))
            if len(output) == result_k:
                break
        return output
