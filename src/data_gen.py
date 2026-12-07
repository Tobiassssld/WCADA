import networkx as nx
import random
import numpy as np
import scipy

class MaxIterationException(Exception):
    def __init__(self, message="Maxmium iteration count reached, check for infinite loop and retry"):
        self.message = message
        super().__init__(self.message)

def base_graph_gen(n, k, kmax, beta, mut, gamma1, gamma2, muw, mean_strength, max_iter=5000):
    G = nx.LFR_benchmark_graph(n, gamma1, gamma2, mut, average_degree=k, max_degree=kmax, max_iters=max_iter, seed=random.randrange(1, 2**32))
    G = G.to_undirected()

    # Extract communities + preset values
    communities = {v:G.nodes[v]["community"] for v in G}
    deg = dict(G.degree())
    mean_dist = beta / (beta + 1)    
    s = {i: scipy.stats.powerlaw.rvs(beta)* (mean_strength / mean_dist) for i in G}

    for u,v in G.edges():
        val = (s[u] / deg[u] + s[v] / deg[v]) / 2
        for c in communities[u]:
            if c in communities[v]:
                G[u][v]['weight'] = float(val) * (1-muw)
                break
        else:
            G[u][v]['weight'] = float(val) * muw
    return G

def random_anomaly(G, anom_count, k, kmax, gamma1, beta, mean_strength):
    old_nodes = list(G.nodes())
    node_c = max([int(i) for i in G.nodes()]) + 1
    G.add_nodes_from(range(node_c, node_c+anom_count))
    mean_dist= beta / (beta + 1)
    for n in range(node_c, node_c+anom_count):
        degree = min(kmax, scipy.stats.pareto.rvs(b=gamma1-1, scale=k)) # Draw from degree distrib
        degree = round(max(k, degree))
        s = scipy.stats.powerlaw.rvs(beta) * (mean_strength / mean_dist)
        for target in random.sample(old_nodes, min(degree, len(old_nodes))):
            G.add_edge(n, target, weight=s/degree) # Add way to draw from weight distrib
    return G, list(range(node_c, node_c+anom_count))

def replace_anomaly(G, anom_count, target_count, k, n):
    assert (n + anom_count - target_count) >= anom_count * 2, "Need at least 2 nodes per anomaly generated, increase n or decrease target_count"
    assert (n + anom_count - target_count) <= anom_count * 21, "There can be at most 21 nodes per anomaly generated, decrease n or increase target_count"
    node_c = max([int(i) for i in G.nodes()]) + 1
    deg = dict(G.degree())
    old_nodes = [n for n in G.nodes() if deg[n] <= 2*k]
    G.add_nodes_from(range(node_c, node_c+anom_count))
    q_count = [2 for n in range(anom_count)]
    replace_count = sum(q_count)
    max_iter = anom_count * 100

    i = 0
    while n + anom_count - target_count > replace_count:
        if i > max_iter:
            raise MaxIterationException()
        idx = i % len(q_count)
        q_count[idx] += 1
        replace_count = sum(q_count)
        i += 1
    
    if len(old_nodes) < replace_count:
        raise ValueError("Not enough low-degree nodes for replacement")
    for x in range(node_c, node_c+anom_count):
        q_c = q_count[x-node_c]
        q = []
        while len(q) < q_c:
            target = random.choice(old_nodes)
            old_nodes.remove(target)
            q.append(target)
            for neigh in list(G.neighbors(target)):
                orig_weight = G[target][neigh]["weight"]
                G.add_edge(x, neigh, weight=orig_weight)
            
            G.remove_node(target)
        
    return G, list(range(node_c, node_c+anom_count))

def heavy_anomaly(G, anom_count):
    anomalies = random.sample([node for node in G if G.degree(node) > 0], anom_count)
    for target in anomalies:
        u, v = random.choice(list(G.edges(target)))
        G[u][v]["weight"] *= 50
    return G, sorted(anomalies)

