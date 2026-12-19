"""Public helpers for working with glosa trees (stdlib only, cheap to import).

``import glosa.utils as utils`` gives the printing and lookup helpers that
notebooks use with the trees returned by
:meth:`glosa.GlosaClient.get_document_structure` and
:meth:`~glosa.GlosaClient.get_tree`::

    utils.print_tree(client.get_document_structure(doc_id))
    utils.print_wrapped(client.chat("...", doc_id=doc_id))

They are re-exported from :mod:`glosa.tree`.
"""

from __future__ import annotations

from .tree import (
    flat_outline_text,
    get_node,
    get_node_map,
    get_node_parent,
    get_node_path,
    iter_nodes,
    iter_with_depth,
    max_depth,
    node_count,
    outline_headings,
    outline_text,
    print_tree,
    print_wrapped,
    remove_fields,
    write_node_id,
)

__all__ = [
    "flat_outline_text",
    "get_node",
    "get_node_map",
    "get_node_parent",
    "get_node_path",
    "iter_nodes",
    "iter_with_depth",
    "max_depth",
    "node_count",
    "outline_headings",
    "outline_text",
    "print_tree",
    "print_wrapped",
    "remove_fields",
    "write_node_id",
]
