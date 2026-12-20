"""Paired offline routing benchmark on snapshots of the project's IoT topology."""
import heapq
from collections import Counter
from functools import lru_cache

import networkx as nx
import numpy as np

from .environment import IoTEnvironment
from .routing import build_hierarchical_tree


METHODS = ("Hierarchy", "Minimum hops", "Minimum distance")
PACKET_BITS = 800
SERVICE = 0.02  # seconds per transmitting node per hop
BUFFER = 8       # waiting packets, excluding the packet in service


@lru_cache(maxsize=32)
def snapshot(size, seed):
    # The existing node/clustering code uses numpy's global RandomState.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        env = IoTEnvironment(num_nodes=size)
        env.discover_neighbors()
        env.run_clustering()
        sink, links = build_hierarchical_tree(env.controllers, env.nodes)
    finally:
        np.random.set_state(state)
    graph = nx.Graph()
    graph.add_nodes_from(range(size))
    for n in env.nodes:
        for neighbor in n.neighbors:
            if n.node_id < neighbor:
                graph.add_edge(n.node_id, neighbor, distance=n.get_distance(env.nodes[neighbor]))
    sink_id = sink.node_id
    hop_routes = nx.single_source_shortest_path(graph, sink_id)
    distance_routes = nx.single_source_dijkstra_path(graph, sink_id, weight="distance")
    routes = {m:{} for m in METHODS}
    for k, route in hop_routes.items():
        routes["Minimum hops"][k] = list(reversed(route))
        routes["Minimum distance"][k] = list(reversed(distance_routes[k]))
    # Expand each logical controller-to-controller link into actual radio hops.
    parent = dict(links)
    for cluster, head in zip(env.clusters, env.controllers):
        tail = [head.node_id]
        while tail[-1] != sink_id and tail[-1] in parent:
            try:
                segment = nx.shortest_path(graph, tail[-1], parent[tail[-1]])
            except nx.NetworkXNoPath:
                break
            tail.extend(segment[1:])
        if tail[-1] != sink_id:
            continue
        paths_to_head = nx.single_source_shortest_path(graph, head.node_id)
        for n in cluster:
            if n.node_id in paths_to_head:
                lead = list(reversed(paths_to_head[n.node_id]))
                routes["Hierarchy"][n.node_id] = lead + tail[1:]
    return graph, sink_id, routes


def measure(graph, routes, senders, rate):
    """Process radio events in timestamp order. Offered packets include unroutable senders."""
    events = [(i / rate, i, 0) for i in range(len(senders)) if senders[i] in routes]
    heapq.heapify(events)
    free = Counter()
    forwards = Counter()
    energy_mj = total_delay = 0.0
    delivered = path_drops = 0
    while events:
        arrival, packet, hop = heapq.heappop(events)
        path = routes[senders[packet]]
        node = path[hop]
        if hop == len(path) - 1:
            delivered += 1
            total_delay += arrival - packet / rate
            continue
        start = max(arrival, free[node])
        if start - arrival > BUFFER * SERVICE + 1e-12:
            path_drops += 1
            continue
        finish = start + SERVICE
        free[node] = finish
        forwards[node] += 1
        distance = graph[node][path[hop + 1]]["distance"]
        energy_mj += PACKET_BITS * (50e-9 + 100e-12 * distance**2) * 1000
        heapq.heappush(events, (finish, packet, hop + 1))
    return {"offered": len(senders), "delivered": delivered, "queue_drops": path_drops,
            "unroutable": sum(n not in routes for n in senders),
            "transmissions": sum(forwards.values()), "total_delay_s": total_delay,
            "energy_mj": energy_mj, "forward_count_variance": float(np.var([forwards[n] for n in graph]))}


def run_trial(nodes, rate, seed, seconds=5):
    graph, sink, routes = snapshot(nodes, seed)
    rng = np.random.default_rng(seed)
    sources = [n for n in graph if n != sink]
    senders = rng.choice(sources, size=seconds * rate).tolist()
    return [{"nodes":nodes, "rate":rate, "seed":seed, "method":m,
             **measure(graph, routes[m], senders, rate)} for m in METHODS]
