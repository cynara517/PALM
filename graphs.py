"""Mechanism graphs and task-specific variable alignment."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd


TaskName = Literal["soft_sensing", "forecast"]


@dataclass(frozen=True)
class MechanismGraph:
    dataset: str
    nodes: tuple[str, ...]
    adjacency: np.ndarray
    directed: bool = True

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.adjacency.astype(int), index=self.nodes, columns=self.nodes)
EP_NODES = ("X1", "X2", "X4", "X5", "X6", "X8", "X9", "X10", "X11", "X12", "X15")
EP_ADJACENCY = np.array(
    [
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=float,
)


def adjacency_from_edges(nodes: tuple[str, ...], edges: tuple[tuple[str, str], ...]) -> np.ndarray:
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=float)
    for source, target in edges:
        if source not in node_to_idx or target not in node_to_idx:
            raise ValueError(f"Invalid edge {source!r}->{target!r} for nodes {nodes}")
        adjacency[node_to_idx[source], node_to_idx[target]] = 1.0
    return adjacency
PPO_FAMILY_NODES = ("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10", "X11")
PPO_FAMILY_EDGES = (
    ("X1", "X11"),
    ("X11", "X9"),
    ("X9", "X8"),
    ("X6", "X1"),
    ("X6", "X7"),
    ("X6", "X5"),
    ("X6", "X4"),
    ("X2", "X8"),
    ("X3", "X8"),
    ("X10", "X8"),
)
PPO_FAMILY_ADJACENCY = adjacency_from_edges(PPO_FAMILY_NODES, PPO_FAMILY_EDGES)
FULL_GRAPHS = {
    "EP": MechanismGraph(dataset="EP", nodes=EP_NODES, adjacency=EP_ADJACENCY),
    "PPAPC": MechanismGraph(dataset="PPAPC", nodes=PPO_FAMILY_NODES, adjacency=PPO_FAMILY_ADJACENCY),
    "PPO": MechanismGraph(dataset="PPO", nodes=PPO_FAMILY_NODES, adjacency=PPO_FAMILY_ADJACENCY),
    "PPR": MechanismGraph(dataset="PPR", nodes=PPO_FAMILY_NODES, adjacency=PPO_FAMILY_ADJACENCY),
}


def available_graphs() -> tuple[str, ...]:
    return tuple(sorted(FULL_GRAPHS))


def get_full_graph(dataset: str) -> MechanismGraph:
    name = dataset.upper()
    if name not in FULL_GRAPHS:
        raise KeyError(f"No mechanistic graph registered for {name}. Available: {available_graphs()}")
    graph = FULL_GRAPHS[name]
    return MechanismGraph(
        dataset=graph.dataset,
        nodes=tuple(graph.nodes),
        adjacency=graph.adjacency.copy(),
        directed=graph.directed,
    )


def remove_nodes(graph: MechanismGraph, nodes_to_remove: set[str]) -> MechanismGraph:
    keep = [idx for idx, node in enumerate(graph.nodes) if node not in nodes_to_remove]
    nodes = tuple(graph.nodes[idx] for idx in keep)
    adjacency = graph.adjacency[np.ix_(keep, keep)]
    return MechanismGraph(dataset=graph.dataset, nodes=nodes, adjacency=adjacency, directed=graph.directed)


def align_graph(
    graph: MechanismGraph,
    columns: list[str] | tuple[str, ...],
    add_self_loops: bool = False,
    symmetrize: bool = False,
) -> MechanismGraph:
    """Align a compact mechanistic graph to model columns.

    Columns not present in the mechanistic graph are kept as isolated nodes.
    This keeps the graph-prior tensor compatible with models that use all input
    variables, while avoiding invented biochemical edges.
    """
    columns = tuple(columns)
    node_to_idx = {node: idx for idx, node in enumerate(graph.nodes)}
    aligned = np.zeros((len(columns), len(columns)), dtype=float)
    for row_idx, row_node in enumerate(columns):
        source = node_to_idx.get(row_node)
        if source is None:
            continue
        for col_idx, col_node in enumerate(columns):
            target = node_to_idx.get(col_node)
            if target is None:
                continue
            aligned[row_idx, col_idx] = graph.adjacency[source, target]

    if symmetrize:
        aligned = np.maximum(aligned, aligned.T)
    if add_self_loops:
        np.fill_diagonal(aligned, 1.0)
    return MechanismGraph(dataset=graph.dataset, nodes=columns, adjacency=aligned, directed=not symmetrize)


def get_task_graph(
    dataset: str,
    task: TaskName,
    model_columns: list[str] | tuple[str, ...] | None = None,
    target_col: str | None = None,
    add_self_loops: bool = False,
    symmetrize: bool = False,
) -> MechanismGraph:
    """Return the task-specific graph prior.

    Args:
        dataset: Dataset stem, e.g. EP.
        task: ``soft_sensing`` removes ``target_col``; ``forecast`` keeps it.
        model_columns: Optional column order used by the model. When provided,
            the graph is aligned to this exact order.
        target_col: Soft-sensing target column. Required when task is
            ``soft_sensing`` and the full graph contains the target node.
        add_self_loops: Optional diagonal self-loop addition for models that
            expect self messages. The raw exported graph keeps no self-loops.
        symmetrize: Optional undirected conversion by max(A, A.T).
    """
    graph = get_full_graph(dataset)
    if task == "soft_sensing":
        if target_col is None:
            raise ValueError("target_col is required for soft_sensing graphs")
        graph = remove_nodes(graph, {target_col})
    elif task != "forecast":
        raise ValueError("task must be 'soft_sensing' or 'forecast'")

    if model_columns is not None:
        graph = align_graph(
            graph,
            columns=model_columns,
            add_self_loops=add_self_loops,
            symmetrize=symmetrize,
        )
    elif add_self_loops or symmetrize:
        graph = align_graph(
            graph,
            columns=graph.nodes,
            add_self_loops=add_self_loops,
            symmetrize=symmetrize,
        )
    return graph
