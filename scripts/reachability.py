from collections import deque
from typing import Dict, Sequence, Tuple

import networkx as nx


GraphKey = Tuple[Tuple[int, ...], bytes]


def local_complementation(graph: nx.Graph, vertex: int) -> nx.Graph:
    out = graph.copy()
    neighbors = list(out.neighbors(vertex))
    for i, u in enumerate(neighbors):
        for w in neighbors[i + 1 :]:
            if out.has_edge(u, w):
                out.remove_edge(u, w)
            else:
                out.add_edge(u, w)
    return out


def pivot(graph: nx.Graph, u: int, v: int) -> nx.Graph:
    out = local_complementation(graph, v)
    out = local_complementation(out, u)
    out = local_complementation(out, v)
    return out


def pauli_measure_z(graph: nx.Graph, vertex: int) -> nx.Graph:
    out = graph.copy()
    out.remove_node(vertex)
    return out


def pauli_measure_y(graph: nx.Graph, vertex: int) -> nx.Graph:
    out = local_complementation(graph, vertex)
    out.remove_node(vertex)
    return out


def pauli_measure_x(graph: nx.Graph, vertex: int, neighbor: int | None = None) -> nx.Graph:
    if graph.degree(vertex) == 0:
        out = graph.copy()
        out.remove_node(vertex)
        return out
    if neighbor is None:
        neighbor = min(graph.neighbors(vertex))
    out = pivot(graph, neighbor, vertex)
    out.remove_node(vertex)
    return out


def pauli_measurement_children(graph: nx.Graph, vertex: int):
    children = [pauli_measure_z(graph, vertex), pauli_measure_y(graph, vertex)]
    if graph.degree(vertex) == 0:
        children.append(pauli_measure_x(graph, vertex))
    else:
        for neighbor in sorted(graph.neighbors(vertex)):
            children.append(pauli_measure_x(graph, vertex, neighbor))
    return children


def canonical_graph_key(graph: nx.Graph) -> GraphKey:
    nodes = tuple(sorted(graph.nodes()))
    relabeled = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    graph6 = nx.to_graph6_bytes(relabeled, header=False).rstrip(b"\n")
    return nodes, graph6


def exhaustive_terminal_graphs(graph: nx.Graph, terminals: Sequence[int]) -> Dict[GraphKey, nx.Graph]:
    target = set(terminals)
    queue = deque([graph.copy()])
    seen = set()
    out: Dict[GraphKey, nx.Graph] = {}
    while queue:
        current = queue.popleft()
        key = canonical_graph_key(current)
        if key in seen:
            continue
        seen.add(key)
        non_terminals = [v for v in current.nodes if v not in target]
        if not non_terminals:
            out[key] = current.copy()
            continue
        for vertex in sorted(non_terminals):
            for child in pauli_measurement_children(current, vertex):
                queue.append(child)
    return out


def has_new_terminal_edge(graph: nx.Graph, terminals: Sequence[int]) -> bool:
    original_edges = {tuple(sorted(edge)) for edge in graph.subgraph(terminals).edges()}
    for terminal_graph in exhaustive_terminal_graphs(graph, terminals).values():
        final_edges = {tuple(sorted(edge)) for edge in terminal_graph.edges()}
        if final_edges - original_edges:
            return True
    return False
