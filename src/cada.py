"""Community-aware anomaly scoring for undirected weighted graphs."""
from collections import defaultdict
import networkx as nx


def cada(G: nx.Graph, community_f, weighted: bool = False) -> dict:
    if G.is_directed() or G.is_multigraph():
        raise ValueError('Expected a simple undirected graph')
    if not G:
        return {}
    membership = {}
    for i, group in enumerate(community_f(G)):
        for node in group:
            if node in membership:
                raise ValueError('Communities overlap')
            membership[node] = i
    if set(membership) != set(G):
        raise ValueError('Communities must partition all graph nodes')
    counts = {node: defaultdict(float) for node in G}
    for u, v, data in G.edges(data=True):
        weight = float(data.get('weight', 1)) if weighted else 1
        if weight < 0:
            raise ValueError('Negative edge weight')
        counts[u][membership[v]] += weight
        counts[v][membership[u]] += weight
    return {node: sum(c.values()) / max(c.values()) if c and max(c.values()) > 0 else -1.0
            for node, c in counts.items()}


def infomap_community(G: nx.Graph, seed: int = 42, num_trials: int = 50) -> list:
    """Use explicit integer IDs and map the partition back to original labels."""
    from infomap import Infomap
    if not G:
        return []
    mapping = {node: i for i, node in enumerate(G)}
    reverse = {i: node for node, i in mapping.items()}
    im = Infomap(two_level=True, num_trials=num_trials, silent=True, seed=seed)
    for u, v, data in G.edges(data=True):
        im.add_link(mapping[u], mapping[v], float(data.get('weight', 1)))
    if G.number_of_edges() == 0:
        return [{node} for node in G]
    im.run()
    groups = defaultdict(set)
    assigned = set()
    for idx, module in im.get_modules().items():
        node = reverse[idx]
        groups[module].add(node)
        assigned.add(node)
    return list(groups.values()) + [{node} for node in G if node not in assigned]
