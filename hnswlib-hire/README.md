# hnswlib-hire

`hnswlib-hire` is AixelHIRE's minimal Python extension derived from official
[hnswlib 0.9.0](https://github.com/nmslib/hnswlib). It retains the upstream
HNSW implementation and adds one hierarchy-aware query operation:

```python
labels, distances = index.knn_query_from_entry_points(
    query,
    entry_points=[12, 47, 91],
    k=10,
    ef=128,
)
```

Unlike a result filter, the supplied labels initialize one shared layer-zero
search. The entry points share the visited set and `ef` budget, matching AixelHIRE's
Item -> Block -> Chunk transitions: children selected at an upper semantic
layer become entry points in the next layer.

## Install

The extension is versioned as `0.9.0+hire` so it can be distinguished from the
unmodified PyPI wheel.

```bash
python -m pip install . --no-build-isolation --force-reinstall --no-deps
```

Building requires NumPy, pybind11, setuptools, and a C++14 compiler. See the
repository-level `README.md` for Windows, Linux, and macOS setup instructions.

Verify the installation:

```bash
python -c "from importlib.metadata import version; import hnswlib; \
p=hnswlib.Index(space='ip', dim=2); \
print(version('hnswlib'), hasattr(p, 'knn_query_from_entry_points'))"
```

Expected output contains:

```text
0.9.0+hire True
```

## Persistence

The standard native methods remain available:

```python
index.save_index("layer.hnsw")

restored = hnswlib.Index(space="ip", dim=dimension)
restored.load_index("layer.hnsw")
```

AixelHIRE calls these methods through `HierarchyAwareIndex.save()` and
`HierarchyAwareIndex.load()`. Each semantic layer is stored as a native
`.hnsw` file; hierarchy mappings and file metadata are stored separately in
`hierarchy_index.pkl`.

## Retained source layout

```text
hnswlib-hire/
|-- hnswlib/                 # Required upstream C++ headers
|-- python_bindings/
|   `-- bindings.cpp         # Upstream bindings plus multi-entry query
|-- LICENSE
|-- MANIFEST.in
|-- pyproject.toml
`-- setup.py
```

Upstream examples and full upstream test suites are intentionally omitted.
Project-specific behavior is covered by `tests/test_hierarchy_hnsw.py`.
