"""
Dynamic Small-World Graph topology for the UAV swarm.
Handles graph construction, rewiring, cluster management, and topology metrics.
"""
import numpy as np
import networkx as nx
from typing import List, Dict, Tuple, Optional
import config as cfg


class SmallWorldGraph:
    """
    Manages the P2P topology of the drone swarm.
    - Initializes as clustered k-regular graph
    - Applies Watts-Strogatz rewiring for small-world shortcuts
    - Tracks clustering coefficient and average path length
    - Supports dynamic rewiring when nodes fail
    """

    def __init__(self, positions: np.ndarray, num_clusters: int = cfg.NUM_CLUSTERS):
        self.N = len(positions)
        self.positions = positions
        self.num_clusters = num_clusters
        self.graph = nx.Graph()
        self.cluster_assignments = np.zeros(self.N, dtype=int)

        # Topology metrics
        self.clustering_coeff = 0.0
        self.avg_path_length = float('inf')
        self.algebraic_connectivity = 0.0

        # Build initial topology
        self._assign_clusters()
        self._build_graph()

    def _assign_clusters(self):
        """Assign drones to clusters based on spatial proximity using k-means."""
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=self.num_clusters, random_state=cfg.SEED, n_init=10)
        self.cluster_assignments = km.fit_predict(self.positions)

    def _build_graph(self):
        """Build small-world graph: intra-cluster dense + inter-cluster shortcuts."""
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(self.N))

        # Step 1: Intra-cluster connections (high clustering)
        for c in range(self.num_clusters):
            members = np.where(self.cluster_assignments == c)[0]
            if len(members) < 2:
                continue

            # Connect each member to k nearest within cluster
            k = min(cfg.K_NEIGHBORS, len(members) - 1)
            for i in members:
                dists = np.linalg.norm(
                    self.positions[members] - self.positions[i], axis=1
                )
                nearest = members[np.argsort(dists)[1:k + 1]]  # skip self
                for j in nearest:
                    if np.linalg.norm(self.positions[i] - self.positions[j]) <= cfg.COMM_RANGE:
                        self.graph.add_edge(i, j)

        # Step 2: Small-world rewiring (shortcuts across clusters)
        edges_to_add = []
        for i in range(self.N):
            if np.random.random() < cfg.REWIRING_PROB:
                # Find a random node in a different cluster
                other_clusters = np.where(self.cluster_assignments != self.cluster_assignments[i])[0]
                if len(other_clusters) > 0:
                    j = np.random.choice(other_clusters)
                    dist = np.linalg.norm(self.positions[i] - self.positions[j])
                    # Shortcuts can be longer range but not unlimited
                    if dist <= cfg.COMM_RANGE * 2.0:
                        edges_to_add.append((i, j))

        self.graph.add_edges_from(edges_to_add)

        # Ensure connectivity — add minimal edges if needed
        self._ensure_connectivity()

        # Compute initial metrics
        self.update_metrics()

    def _ensure_connectivity(self):
        """Add edges to ensure graph is connected."""
        components = list(nx.connected_components(self.graph))
        while len(components) > 1:
            # Connect two closest nodes from different components
            c1, c2 = list(components[0]), list(components[1])
            best_dist = float('inf')
            best_pair = (c1[0], c2[0])
            for i in c1[:10]:  # sample for speed
                for j in c2[:10]:
                    d = np.linalg.norm(self.positions[i] - self.positions[j])
                    if d < best_dist:
                        best_dist = d
                        best_pair = (i, j)
            self.graph.add_edge(*best_pair)
            components = list(nx.connected_components(self.graph))

    def update_metrics(self):
        """Compute small-world metrics: C, L, algebraic connectivity."""
        if not nx.is_connected(self.graph):
            self._ensure_connectivity()

        self.clustering_coeff = nx.average_clustering(self.graph)

        try:
            self.avg_path_length = nx.average_shortest_path_length(self.graph)
        except nx.NetworkXError:
            self.avg_path_length = float('inf')

        # Algebraic connectivity (Fiedler value) — measures robustness
        try:
            self.algebraic_connectivity = nx.algebraic_connectivity(self.graph)
        except Exception:
            self.algebraic_connectivity = 0.0

    def compute_vtop(self) -> float:
        """Lyapunov function Vtop (Eq. 6): deviation from target topology."""
        c_err = (self.clustering_coeff - cfg.TARGET_CLUSTERING) ** 2
        l_err = (self.avg_path_length - cfg.TARGET_PATH_LENGTH) ** 2
        return 0.5 * c_err + 0.5 * l_err

    def compute_vtop_derivative(self, prev_vtop: float, current_vtop: float) -> float:
        """Approximate dVtop/dt using finite difference."""
        return current_vtop - prev_vtop

    def get_neighbors(self, node_id: int) -> List[int]:
        """Get neighbor list for a drone."""
        if node_id in self.graph:
            return list(self.graph.neighbors(node_id))
        return []

    def remove_node_edges(self, node_id: int):
        """Remove all edges for a dead/jammed node."""
        if node_id in self.graph:
            edges = list(self.graph.edges(node_id))
            self.graph.remove_edges_from(edges)

    def rewire_after_failure(self, failed_node: int, alive_nodes: List[int]) -> List[Tuple[int, int]]:
        """
        Rewire neighbors of failed node using utility score (Eq. 11).
        Returns list of new edges added.
        """
        affected = self.get_neighbors(failed_node)
        self.remove_node_edges(failed_node)
        new_edges = []

        prev_vtop = self.compute_vtop()

        for i in affected:
            if i not in alive_nodes:
                continue
            # Find best candidate from alive nodes
            best_k = None
            best_utility = -float('inf')

            candidates = [n for n in alive_nodes if n != i and
                          not self.graph.has_edge(i, n) and n != failed_node]

            for k in candidates[:20]:  # limit search for speed
                dist = np.linalg.norm(self.positions[i] - self.positions[k])
                if dist > cfg.COMM_RANGE * 1.5:
                    continue

                # Utility score (Eq. 11)
                ni = set(self.get_neighbors(i))
                nk = set(self.get_neighbors(k))
                jaccard = len(ni & nk) / max(len(ni | nk), 1)

                try:
                    hops = nx.shortest_path_length(self.graph, k, 0)  # hops to BS proxy
                except nx.NetworkXNoPath:
                    hops = self.N

                tx_energy = dist / cfg.COMM_RANGE  # normalized

                utility = (cfg.REWIRING_ALPHA * jaccard +
                           cfg.REWIRING_BETA * (1.0 / max(hops, 1)) -
                           cfg.REWIRING_GAMMA * tx_energy)

                if utility > best_utility:
                    best_utility = utility
                    best_k = k

            if best_k is not None:
                # Check Lyapunov condition before accepting
                self.graph.add_edge(i, best_k)
                self.update_metrics()
                new_vtop = self.compute_vtop()

                delta_vtop = new_vtop - prev_vtop
                if delta_vtop > -eta * prev_vtop:  # would worsen topology
                    self.graph.remove_edge(i, best_k)
                    self.update_metrics()
                else:
                    new_edges.append((i, best_k))
                    prev_vtop = new_vtop

        return new_edges# In topology.py
    def rewire_after_failure(self, failed_node: int, alive_nodes: List[int], eta: float) -> List[Tuple[int, int]]:
        """
        Rewire neighbors of failed node using utility score (Eq. 11).
        Returns list of new edges added.
        """
        affected = self.get_neighbors(failed_node)
        self.remove_node_edges(failed_node)
        new_edges = []

        prev_vtop = self.compute_vtop()

        for i in affected:
            if i not in alive_nodes:
                continue
            # Find best candidate from alive nodes
            best_k = None
            best_utility = -float('inf')

            candidates = [n for n in alive_nodes if n != i and
                          not self.graph.has_edge(i, n) and n != failed_node]

            for k in candidates[:20]:  # limit search for speed
                dist = np.linalg.norm(self.positions[i] - self.positions[k])
                if dist > cfg.COMM_RANGE * 1.5:
                    continue

                # Utility score (Eq. 11)
                ni = set(self.get_neighbors(i))
                nk = set(self.get_neighbors(k))
                jaccard = len(ni & nk) / max(len(ni | nk), 1)

                try:
                    hops = nx.shortest_path_length(self.graph, k, 0)  # hops to BS proxy
                except nx.NetworkXNoPath:
                    hops = self.N

                tx_energy = dist / cfg.COMM_RANGE  # normalized

                utility = (cfg.REWIRING_ALPHA * jaccard +
                           cfg.REWIRING_BETA * (1.0 / max(hops, 1)) -
                           cfg.REWIRING_GAMMA * tx_energy)

                if utility > best_utility:
                    best_utility = utility
                    best_k = k

            if best_k is not None:
                # Check Lyapunov condition before accepting
                self.graph.add_edge(i, best_k)
                self.update_metrics()
                new_vtop = self.compute_vtop()

                delta_vtop = new_vtop - prev_vtop
                
                # MATHEMATICAL FIX: Use the passed eta for the stability check
                if delta_vtop > -eta * prev_vtop:  
                    self.graph.remove_edge(i, best_k)
                    self.update_metrics()
                else:
                    new_edges.append((i, best_k))
                    prev_vtop = new_vtop

        return new_edges

    def update_positions(self, new_positions: np.ndarray):
        """Update positions and recheck edges based on comm range."""
        self.positions = new_positions

        # Remove edges that are now out of range
        edges_to_remove = []
        for u, v in self.graph.edges():
            dist = np.linalg.norm(self.positions[u] - self.positions[v])
            if dist > cfg.COMM_RANGE * 1.2:  # slight hysteresis
                edges_to_remove.append((u, v))

        self.graph.remove_edges_from(edges_to_remove)

        # Re-assign clusters if significant movement
        self._assign_clusters()
        self._ensure_connectivity()
        self.update_metrics()

    def get_shortest_path_to_bs(self, node_id: int, bs_neighbors: List[int]) -> Optional[List[int]]:
        """Find shortest path from node to any BS-connected drone."""
        best_path = None
        best_len = float('inf')

        for bs_n in bs_neighbors:
            try:
                path = nx.shortest_path(self.graph, node_id, bs_n)
                if len(path) < best_len:
                    best_len = len(path)
                    best_path = path
            except nx.NetworkXNoPath:
                continue

        return best_path
