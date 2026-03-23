import networkx as nx
import time
from typing import Dict, List, Tuple, Callable, Optional, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict
import logging
import math
import numpy as np
import numba

# --- Configuration ---
EPSILON = 1e-9
MAX_MCS_DEPTH = 1000
MAX_PATH_NODES = 10000
MAX_REFINE_SUB_ITER = 5
MAX_NEW_PAS_PER_ITER = 10000
MU_PAS_MATCH = 0.5        # cost effective factor μ (Procedure 1, Step 1.3.1 condition 1)
NU_FLOW_EFFECTIVE = 0.25  # flow effective factor ν (Procedure 1, Step 1.3.1 condition 2)

# --- Logging Setup ---
logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')

# --- Data Structures ---


@dataclass(frozen=True, eq=True)
class PAS:
    """
    Paired Alternative Segments (PAS) structure.
    Stores paths as tuples of original node pairs.
    Origin is stored in its original type.
    Includes cost difference for potential sorting.
    """
    e1: Tuple[Tuple[Any, Any], ...] = field(
        default_factory=tuple)  # Shortest path segment edges
    e2: Tuple[Tuple[Any, Any], ...] = field(
        default_factory=tuple)  # Alternative path segment edges
    o: Any = None  # Origin node (original type)
    conn_node: Any = None  # Node where MCS connected to SPT (original type)
    cost_diff: float = 0.0  # Store initial cost difference |cost(e2)-cost(e1)|

    def __post_init__(self):
        if not isinstance(self.e1, tuple):
            object.__setattr__(self, 'e1', tuple(self.e1))
        if not isinstance(self.e2, tuple):
            object.__setattr__(self, 'e2', tuple(self.e2))

    def __str__(self) -> str:
        o_str = str(self.o)
        conn_str = str(self.conn_node)
        e1_len = len(self.e1)
        e2_len = len(self.e2)
        return f"PAS(o={o_str}, conn={conn_str}, |e1|={e1_len}, |e2|={e2_len}, diff={self.cost_diff:.2f})"

# --- Numba Helper Functions ---


@numba.jit(nopython=True)
def _calculate_path_cost_numba(costs: np.ndarray) -> float:
    """Numba-optimized function to sum costs."""
    cost_sum = 0.0
    for c in costs:
        if c == np.inf:
            return np.inf
        cost_sum += c
    return cost_sum


@numba.jit(nopython=True)
def _calculate_path_derivative_numba(derivs: np.ndarray) -> float:
    """Numba-optimized function to sum derivatives."""
    deriv_sum = 0.0
    for d in derivs:
        if d == np.inf:  # Should ideally not happen for derivatives, but check
            return np.inf
        deriv_sum += d
    return deriv_sum

# --- Core Algorithm Class ---


class TAPASAlgorithm:
    """
    Implements the TAPAS (Traffic Assignment by Paired Alternative Segments) algorithm.
    Correctly uses the path dictionary output from nx.single_source_dijkstra.
    Includes node validation during initialization.
    Uses standardized node IDs for internal dictionary lookups and set operations.
    Corrected flow shift logic. Limited PAS addition and multi-pass refinement.
    Refined PAS refinement logic for better convergence.
    """

    def __init__(self,
                 graph: nx.DiGraph,
                 demand: Dict[Tuple[Any, Any], float],
                 from_cent: Dict[Any, Any],
                 to_cent: Dict[Any, Any],
                 cost_function: Callable[[Dict, float], Tuple[float, float]],
                 max_iter: int = 100,
                 accuracy: float = 0.001,
                 verbose: bool = False,
                 proportions: bool = False):
        """Initializes TAPAS and validates graph nodes."""
        if not isinstance(graph, nx.DiGraph):
            raise TypeError("Input graph must be a NetworkX DiGraph.")
        if not callable(cost_function):
            raise TypeError("cost_function must be callable.")

        self.graph = graph
        self.demand = demand
        self.from_cent = from_cent
        self.to_cent = to_cent
        self.cost_function = cost_function
        self.max_iter = max_iter
        self.accuracy = accuracy
        self.verbose = verbose
        self.proportions = proportions
        self.pas_set: Set[PAS] = set()
        # Index: head node (j, shared endpoint of e1/e2) → set of PASs ending there.
        # Avoids O(|PAS|) linear scan during PAS match (Step 1.3.1).
        self._pas_by_head: Dict[Any, Set[PAS]] = defaultdict(set)
        self.tstt: float = float('inf')
        self.sptt: float = float('inf')
        self.gap: float = float('inf')
        self.iterations: int = 0
        self.sp_edges: Dict[Tuple[Any, Any], Tuple[Tuple[Any, Any], ...]] = {}
        self.eodtt: Dict[Tuple[Any, Any], float] = {}

        if verbose:
            logger.setLevel(logging.INFO)
        else:
            logger.setLevel(logging.WARNING)

    # --- Initialization ---
    def _initialize_graph_costs(self):
        """Calculates initial costs and derivatives based on current flows."""
        for u, v, data in self.graph.edges(data=True):
            try:
                flow = max(0.0, data.get('flow', 0.0))
                data['cost'], data['dcost'] = self.cost_function(data, flow)
                if data['cost'] == float('inf') or math.isnan(data['cost']):
                    data['cost'] = float('inf')
                    data['dcost'] = 0.0
            except Exception as e:
                logger.error(f"Error calculating cost for edge ({u}, {v}): {e}",
                             exc_info=self.verbose)
                data['cost'], data['dcost'] = float('inf'), 0.0

    def _run_all_or_nothing(self) -> None:
        """Performs an initial All-or-Nothing assignment, updating graph flows."""
        for u, v, data in self.graph.edges(data=True):
            data['flow'] = 0.0
            data['obflow'] = defaultdict(float)
            if self.proportions:
                data['od_flow'] = {}  # Track exact OD flows
        self._initialize_graph_costs()

        for origin_zone, origin_node in self.from_cent.items():
            if origin_node not in self.graph:
                continue
            try:
                cost_dict, path_dict = nx.single_source_dijkstra(
                    self.graph, origin_node, weight='cost')
                for dest_zone, dest_node in self.to_cent.items():
                    od_pair = (origin_zone, dest_zone)
                    demand_val = self.demand.get(od_pair, 0.0)
                    if demand_val > EPSILON:
                        path_nodes = path_dict.get(dest_node)
                        if path_nodes and len(path_nodes) >= 2:
                            path_edges = tuple(
                                zip(path_nodes[:-1], path_nodes[1:]))
                            for u, v in path_edges:
                                try:
                                    edge_data = self.graph.edges[u, v]
                                    edge_data['flow'] += demand_val
                                    edge_data['obflow'][origin_node] += demand_val
                                    
                                    # Track exact OD flows if proportions enabled
                                    if self.proportions:
                                        if od_pair not in edge_data['od_flow']:
                                            edge_data['od_flow'][od_pair] = 0.0
                                        edge_data['od_flow'][od_pair] += demand_val
                                        
                                except KeyError:
                                    logger.error(
                                        f"AON Error: Edge ({u}, {v}) from SP path not found.")
                        elif dest_node in cost_dict and cost_dict[dest_node] != float('inf') and origin_node != dest_node:
                            logger.warning(
                                f"AON Warning: Dest {dest_node} reachable for OD {od_pair} but no path list found or path too short.")
            except nx.NodeNotFound as e:
                logger.warning(
                    f"AON Error: Node not found during Dijkstra for origin {origin_node}: {e}")
            except Exception as e:
                logger.exception(
                    f"AON Error during Dijkstra/path assignment for origin {origin_node}: {e}")

        for u, v, data in self.graph.edges(data=True):
            data['flow'] = sum(data.get('obflow', {}).values())

    # --- Shortest Path and Gap Calculation ---
    def _calculate_sp_and_gap(self) -> Tuple[float, float, float, Dict, Dict]:
        """Calculates SPT for all origins, TSTT, SPTT, and Gap. Returns path_dict."""
        logger.debug("Calculating shortest paths and gap...")
        self._initialize_graph_costs()
        tstt = sum(max(0.0, data.get('flow', 0.0)) * data['cost'] for _, _, data in self.graph.edges(
            data=True) if data.get('cost', float('inf')) != float('inf'))
        sptt = 0.0
        all_sp_paths: Dict[Any, Dict[Any, List[Any]]] = {}
        all_sp_cost: Dict[Any, Dict[Any, float]] = {}
        for origin_zone, origin_node in self.from_cent.items():
            if origin_node not in self.graph:
                continue
            try:
                cost_dict_std_keys, path_dict_std_keys = nx.single_source_dijkstra(
                    self.graph, origin_node, weight='cost')
                all_sp_paths[origin_node] = path_dict_std_keys
                all_sp_cost[origin_node] = cost_dict_std_keys
                for dest_zone, dest_node in self.to_cent.items():
                    od_pair = (origin_zone, dest_zone)
                    demand_val = self.demand.get(od_pair, 0.0)
                    if demand_val > EPSILON:
                        path_cost = cost_dict_std_keys.get(
                            dest_node, float('inf'))
                        if path_cost != float('inf'):
                            sptt += demand_val * path_cost
            except nx.NodeNotFound as e:
                logger.warning(
                    f"SP Error: Node not found during Dijkstra for origin {origin_node}: {e}")
            except Exception as e:
                logger.exception(
                    f"SP Error during Dijkstra for origin {origin_node}: {e}")
                sptt = EPSILON
        gap = max(0.0, (tstt / sptt) - 1.0) if sptt > EPSILON else (float('inf')
                                                                    if tstt > EPSILON else 0.0)
        logger.debug(f"TSTT={tstt:.4f}, SPTT={sptt:.4f}, Gap={gap:.6f}")
        return tstt, sptt, gap, all_sp_paths, all_sp_cost

    # --- PAS Finding ---
    def _is_potential_edge(self, edge: Tuple[Any, Any], origin_node_orig: Any, sp_cost_dict: Dict[Any, float]) -> bool:
        u_std, v_std = edge
        try:
            edge_data = self.graph.edges[u_std, v_std]
            origin_flow = edge_data.get(
                'obflow', {}).get(origin_node_orig, 0.0)
            if origin_flow <= EPSILON:
                return False
            cost_u = sp_cost_dict.get(u_std, float('inf'))
            cost_v = sp_cost_dict.get(v_std, float('inf'))
            edge_cost = edge_data.get('cost', float('inf'))
            if cost_u == float('inf') or edge_cost == float('inf'):
                return False
            improvement_potential = cost_u + edge_cost - cost_v
            return improvement_potential > EPSILON
        except KeyError:
            return False
        except Exception as e:
            logger.error(
                f"Error checking potential edge {edge} for origin {origin_node_orig}: {e}", exc_info=self.verbose)
            return False

    def _extract_mcs_path_nodes(self, mcs_pred_dict: Dict[Any, Optional[Any]], start_node: Any, end_node: Any) -> List[Any]:
        """Helper to extract path nodes from MCS predecessors. Uses standardized keys for lookup."""
        path = []
        curr_orig = end_node
        nodes_visited_std = set()

        std_start_node = start_node

        while curr_orig is not None:
            try:
                std_curr = curr_orig
            except TypeError:
                logger.error(
                    f"MCS Path Error: Node {curr_orig} became unhashable.")
                return []
            if std_curr in nodes_visited_std or len(path) > MAX_PATH_NODES:
                logger.error(
                    f"MCS Path Error: Cycle or max length detected from {start_node} to {end_node} at {curr_orig}.")
                return []
            nodes_visited_std.add(std_curr)
            path.append(curr_orig)
            if std_curr == std_start_node:
                break
            try:
                pred_orig = mcs_pred_dict.get(std_curr)
                if pred_orig is None:
                    if std_curr not in mcs_pred_dict:
                        logger.error(
                            f"MCS Path Error: Standardized node {std_curr} (from {curr_orig}) not found in mcs_pred_dict.")
                    else:
                        logger.error(
                            f"MCS Path Error: Path broken from {start_node} to {end_node}. Predecessor for {curr_orig} (std: {std_curr}) is None.")
                    return []
            except TypeError:
                logger.error(
                    f"FATAL: Standardized node {std_curr} (from {curr_orig}) is unhashable key.")
                return []
            curr_orig = pred_orig
        if not path or path[-1] != std_start_node:
            logger.error(
                f"MCS Path Error: Failed to trace path back to {start_node} from {end_node}. Final path: {path}")
            return []
        return list(reversed(path))

    def _find_pas_mfs(self,
                      potential_edge: Tuple[Any, Any],
                      origin_node_orig: Any,
                      sp_path_dict: Dict[Any, List[Any]]
                      ) -> Optional[PAS]:
        """
        Finds a PAS using MFS (Maximum Flow First Search) - Procedure 4 from Xie & Xie (2016).

        Key differences from BFS/MCS:
        - Selects the backward link by maximum origin-based flow (not max cost).
        - Uses a three-state node label: 0 = unvisited, -1 = on SPT path j→r, 1 = visited in Step 2.
        - Tracks Q[k] (foregoing node of k in e2) to reconstruct the higher-cost segment.
        - Detects and removes directed cycle flow before retrying (Step 2.3).
        - Shifts flow immediately and retries if the potential link is not yet equilibrated (Step 2.2).
        """
        i_node, j_node = potential_edge

        # SPT path from origin to j: [origin, ..., j]
        spt_path_to_j = sp_path_dict.get(j_node)
        if not spt_path_to_j or len(spt_path_to_j) < 2:
            return None

        # Allow up to 3 retries (Step 2.2 → Step 1 feedback loop)
        MAX_MFS_RETRIES = 3

        for _attempt in range(MAX_MFS_RETRIES):
            # l[k]: node scan status  0=unvisited, -1=on SPT j→r, 1=visited in Step 2
            l: Dict[Any, int] = {}
            # Q[k]: foregoing node of k in the higher-cost segment e2
            Q: Dict[Any, Any] = {}

            # Step 1: mark all nodes on the SPT path from j back to origin as -1
            for node in spt_path_to_j:
                l[node] = -1

            n = i_node  # next scanning node

            depth = 0
            while depth < MAX_MCS_DEPTH:
                depth += 1

                # Step 2: m̂ = argmax{ x^r_{mn} : m ∈ I(n) } (max origin-based flow)
                best_m: Optional[Any] = None
                best_flow = -1.0
                try:
                    for pred in self.graph.predecessors(n):
                        try:
                            flow = self.graph.edges[pred, n].get(
                                'obflow', {}).get(origin_node_orig, 0.0)
                            if flow > EPSILON and flow > best_flow:
                                best_flow = flow
                                best_m = pred
                        except KeyError:
                            continue
                except nx.NetworkXError:
                    break

                if best_m is None:
                    break  # no usable predecessor; cannot form a PAS

                m_hat = best_m
                Q[m_hat] = n          # set Q_{m̂} = n
                l_mhat = l.get(m_hat, 0)

                if l_mhat == -1:
                    # ── Step 2.1: m̂ is on the SPT path → connection node found ──
                    p_tilde = m_hat   # connection node (shared start of e1 and e2)

                    # e1: SPT segment from p̃_t to j  (spt_path_to_j already in order origin→j)
                    try:
                        idx = spt_path_to_j.index(p_tilde)
                    except ValueError:
                        break
                    e1_nodes = spt_path_to_j[idx:]   # [p̃_t, ..., j]
                    if len(e1_nodes) < 2:
                        break
                    e1_edges = tuple(zip(e1_nodes[:-1], e1_nodes[1:]))

                    # e2: higher-cost segment traced via Q pointers from p̃_t to i, then potential link
                    # Q[p̃_t]=next → Q[next]=... → i → j
                    e2_nodes: List[Any] = [p_tilde]
                    curr = p_tilde
                    visited_e2: Set[Any] = {p_tilde}
                    reached_i = False
                    while True:
                        nxt = Q.get(curr)
                        if nxt is None or nxt in visited_e2:
                            break
                        e2_nodes.append(nxt)
                        visited_e2.add(nxt)
                        if nxt == i_node:
                            reached_i = True
                            break
                        curr = nxt

                    if not reached_i:
                        break
                    e2_nodes.append(j_node)           # potential link i → j
                    e2_edges = tuple(zip(e2_nodes[:-1], e2_nodes[1:]))

                    cost_e1 = self._calculate_path_cost(e1_edges)
                    cost_e2 = self._calculate_path_cost(e2_edges)
                    if cost_e1 == float('inf') or cost_e2 == float('inf'):
                        break

                    cost_diff = abs(cost_e2 - cost_e1)
                    pas = PAS(e1=e1_edges, e2=e2_edges, o=origin_node_orig,
                              conn_node=p_tilde, cost_diff=cost_diff)

                    # ── Step 2.2: shift flow immediately ("shift-first") ──
                    shift = self._calculate_shift_value(pas)
                    if abs(shift) > EPSILON:
                        self._shift_flow(pas, shift)
                        self._update_affected_edge_costs(set(e1_edges) | set(e2_edges))
                        # If origin flow on (i,j) dropped to 0 the link is equilibrated → done
                        try:
                            ij_flow = self.graph.edges[i_node, j_node].get(
                                'obflow', {}).get(origin_node_orig, 0.0)
                        except KeyError:
                            ij_flow = 0.0
                        if ij_flow <= EPSILON:
                            return pas   # potential link satisfied
                        # else retry (Step 2.2 → Step 1): outer loop increments _attempt
                        break
                    else:
                        return pas       # already equilibrated, no shift needed

                elif l_mhat == 1:
                    # ── Step 2.3: directed cycle detected; remove minimum cycle flow ──
                    # Trace cycle from m̂ via Q pointers until we revisit m̂
                    cycle_nodes: List[Any] = []
                    cur_c = m_hat
                    seen_c: Set[Any] = set()
                    while cur_c not in seen_c:
                        seen_c.add(cur_c)
                        cycle_nodes.append(cur_c)
                        nxt_c = Q.get(cur_c)
                        if nxt_c is None:
                            break
                        cur_c = nxt_c

                    # Build cycle edges (directed ring)
                    cycle_edges: List[Tuple[Any, Any]] = list(
                        zip(cycle_nodes[:-1], cycle_nodes[1:]))
                    if cycle_nodes and Q.get(cycle_nodes[-1]) == cycle_nodes[0]:
                        cycle_edges.append((cycle_nodes[-1], cycle_nodes[0]))

                    if cycle_edges:
                        delta = min(
                            (self.graph.edges[u, v].get('obflow', {}).get(origin_node_orig, 0.0)
                             for u, v in cycle_edges if self.graph.has_edge(u, v)),
                            default=0.0
                        )
                        if delta > EPSILON:
                            affected: Set[Tuple[Any, Any]] = set()
                            for u, v in cycle_edges:
                                if self.graph.has_edge(u, v):
                                    data = self.graph.edges[u, v]
                                    data.setdefault('obflow', defaultdict(float))
                                    data['obflow'][origin_node_orig] = max(
                                        0.0, data['obflow'].get(origin_node_orig, 0.0) - delta)
                                    affected.add((u, v))
                            for u, v in affected:
                                d = self.graph.edges[u, v]
                                d['flow'] = sum(d.get('obflow', {}).values())
                            self._update_affected_edge_costs(affected)

                    # Go to Step 1: restart with fresh labels
                    break  # exits inner while → outer _attempt loop resets l and Q

                else:
                    # l_mhat == 0: unvisited; continue searching backward
                    l[m_hat] = 1
                    n = m_hat

        return None

    # --- PAS set index helpers ---

    def _pas_head(self, pas: PAS) -> Optional[Any]:
        """Returns the shared head node (j) of a PAS — last node of e2."""
        return pas.e2[-1][1] if pas.e2 else None

    def _add_to_pas_set(self, pas: PAS) -> bool:
        """Adds a PAS to pas_set and the head-node index. Returns True if newly added."""
        if pas in self.pas_set:
            return False
        self.pas_set.add(pas)
        h = self._pas_head(pas)
        if h is not None:
            self._pas_by_head[h].add(pas)
        return True

    def _remove_from_pas_set(self, pas: PAS) -> None:
        """Removes a PAS from pas_set and the head-node index."""
        self.pas_set.discard(pas)
        h = self._pas_head(pas)
        if h is not None:
            self._pas_by_head[h].discard(pas)

    # --- PAS match (Step 1.3.1 / iTAPAS Step 1.2.1) ---

    def _try_pas_match(self,
                       potential_edge: Tuple[Any, Any],
                       origin_node_orig: Any,
                       sp_cost_dict: Dict[Any, float]) -> bool:
        """
        PAS match step (Procedure 1, Step 1.3.1 / iTAPAS Step 1.2.1).

        Before running the expensive MFS backward search for a potential link (i, j),
        checks whether any existing PAS already covers (i, j) in its e2 segment and
        satisfies the match conditions. If found, shifts flow for the PAS's origin r_0
        and returns True so the caller can skip MFS for this link.

        Conditions checked (Xie & Xie 2016, Step 1.3.1):
          (1)  t_e2 - t_e1 ≥ μ · π^r_{ij}          (cost effective factor μ = 0.5)
          (2)  f^{r_0}_{e2} ≥ ν · x^r_{ij}           (flow effective factor ν = 0.25)
          (3)  (i, j) ∈ e2  — enforced by head-node index (j is the last node of e2)
               and confirmed by checking e2[-1] == (i, j)
        """
        i_node, j_node = potential_edge

        # Candidates: only PASs whose head node equals j  (condition 3, O(1) lookup)
        candidates = self._pas_by_head.get(j_node)
        if not candidates:
            return False

        try:
            ij_data = self.graph.edges[i_node, j_node]
        except KeyError:
            return False

        # π^r_{ij} = u^r_i + t_{ij} − u^r_j  (reduced cost of the potential link for origin r)
        sp_cost_i = sp_cost_dict.get(i_node, float('inf'))
        sp_cost_j = sp_cost_dict.get(j_node, float('inf'))
        t_ij = ij_data.get('cost', float('inf'))
        if sp_cost_i == float('inf') or t_ij == float('inf'):
            return False
        reduced_cost = sp_cost_i + t_ij - sp_cost_j   # π^r_{ij}

        # x^r_{ij}: origin-r flow on the potential link
        x_r_ij = ij_data.get('obflow', {}).get(origin_node_orig, 0.0)

        for pas in list(candidates):
            if pas not in self.pas_set or not pas.e2:
                continue

            # Confirm (i, j) is the last edge of e2 (not merely the head node)
            if pas.e2[-1] != potential_edge:
                continue

            cost_e1 = self._calculate_path_cost(pas.e1)
            cost_e2 = self._calculate_path_cost(pas.e2)
            if cost_e1 == float('inf') or cost_e2 == float('inf'):
                continue

            # Condition (1): t_e2 − t_e1 ≥ μ · π^r_{ij}
            if (cost_e2 - cost_e1) < MU_PAS_MATCH * reduced_cost:
                continue

            # Condition (2): f^{r_0}_{e2} ≥ ν · x^r_{ij}
            # Uses the PAS's own origin r_0 (iTAPAS: one origin per PAS).
            f_r0_e2 = self._get_min_origin_flow(pas.e2, pas.o)
            if f_r0_e2 < NU_FLOW_EFFECTIVE * x_r_ij:
                continue

            # Match found — shift flow for r_0 (iTAPAS: equalise cost for the PAS's origin)
            shift = self._calculate_shift_value(pas)
            if abs(shift) > EPSILON:
                self._shift_flow(pas, shift)
                self._update_affected_edge_costs(set(pas.e1) | set(pas.e2))
                return True  # shift made → skip MFS for this potential link
            # shift ≈ 0: PAS already equilibrated; don't block MFS from finding a better one

        return False

    def _identify_potential_edges_and_find_pas(self, all_sp_paths, all_sp_cost) -> int:
        """Iterates through edges and origins to find potential edges and new PAS. Limits PAS added."""
        logger.debug("Identifying potential edges and finding PAS...")
        potential_edges_checked = 0
        pas_candidates_this_iter: List[PAS] = []
        for origin_node_orig, sp_cost_dict_std_keys in all_sp_cost.items():
            sp_path_dict = all_sp_paths.get(origin_node_orig)
            if sp_path_dict is None:
                continue
            sp_tree_edges = set()
            for path_list in sp_path_dict.values():
                if len(path_list) >= 2:
                    for i in range(len(path_list) - 1):
                        sp_tree_edges.add((path_list[i], path_list[i+1]))
            for u, v, _ in self.graph.edges(data=True):
                edge = (u, v)
                if edge in sp_tree_edges:
                    continue
                potential_edges_checked += 1
                if not self._is_potential_edge(edge, origin_node_orig, sp_cost_dict_std_keys):
                    continue
                # Step 1.3.1 PAS match: reuse an existing PAS if one covers this link
                if self._try_pas_match(edge, origin_node_orig, sp_cost_dict_std_keys):
                    continue   # matched and shifted — skip MFS for this link
                # Step 1.3.2 PAS identification: run MFS backward search
                pas = self._find_pas_mfs(edge, origin_node_orig, sp_path_dict)
                if pas and pas not in self.pas_set:
                    pas_candidates_this_iter.append(pas)

        new_pas_count_total = len(pas_candidates_this_iter)
        if new_pas_count_total > MAX_NEW_PAS_PER_ITER:
            logger.debug(
                f"Found {new_pas_count_total} PAS candidates, limiting to {MAX_NEW_PAS_PER_ITER}.")
            pas_candidates_this_iter.sort(
                key=lambda p: p.cost_diff, reverse=True)
            pas_to_add = pas_candidates_this_iter[:MAX_NEW_PAS_PER_ITER]
        else:
            pas_to_add = pas_candidates_this_iter
        newly_added_count = sum(self._add_to_pas_set(p) for p in pas_to_add)
        logger.debug(
            f"Checked {potential_edges_checked} potential edges, found {new_pas_count_total} candidates, added {newly_added_count} unique. Total PAS: {len(self.pas_set)}")
        return newly_added_count

    # --- PAS Refinement and Flow Shifting ---

    def _calculate_path_cost(self, path: Tuple[Tuple[Any, Any], ...]) -> float:
        """Calculates the total cost of a path using Numba for summation."""
        if not path:
            return 0.0
        try:
            # Extract costs into a NumPy array
            costs = np.array([self.graph.edges[u, v].get('cost', np.inf)
                              for u, v in path], dtype=np.float64)
            # Call the Numba-optimized function
            return _calculate_path_cost_numba(costs)
        except KeyError as e:
            logger.warning(f"Edge {e} not found during path cost calculation for path {path}. Returning inf.")
            return float('inf')
        except Exception as e:
            logger.error(
                f"Unexpected error in _calculate_path_cost for path {path}: {e}", exc_info=self.verbose)
            return float('inf')

    def _calculate_path_derivative(self, path: Tuple[Tuple[Any, Any], ...]) -> float:
        """Calculates the total derivative of cost along a path using Numba."""
        if not path:
            return 0.0
        try:
            # Extract derivatives into a NumPy array
            derivs = np.array([self.graph.edges[u, v].get('dcost', 0.0)
                               for u, v in path], dtype=np.float64)
            # Call the Numba-optimized function
            result = _calculate_path_derivative_numba(derivs)
            # Numba might return np.inf if an input was inf, ensure Python float inf
            return float(result) if result == np.inf else result
        except KeyError as e:
            logger.warning(f"Edge {e} not found during path derivative calculation for path {path}. Returning inf.")
            return float('inf')
        except Exception as e:
            logger.error(
                f"Unexpected error in _calculate_path_derivative for path {path}: {e}", exc_info=self.verbose)
            return float('inf')

    # --- _get_min_origin_flow ---

    def _get_min_origin_flow(self, path: Tuple[Tuple[Any, Any], ...], origin_node: Any) -> float:
        """Finds the minimum flow attributed to 'origin_node' along the 'path'."""
        if not path:
            return 0.0

        # Initialize before loop
        min_flow_on_path = float('inf')

        for u, v in path:
            try:
                edge_data = self.graph.edges[u, v]
                # Use original origin_node as key for obflow lookup
                flow_on_this_edge = edge_data.get(
                    'obflow', {}).get(origin_node, 0.0)
                # Explicitly compare and update
                if flow_on_this_edge < min_flow_on_path:
                    min_flow_on_path = flow_on_this_edge
            except KeyError:
                logger.error(
                    f"Edge ({u}, {v}) not found during min origin flow calculation for origin {origin_node}.")
                return 0.0  # Path invalid - return immediately

        # Return the result after the loop
        if min_flow_on_path == float('inf'):
            # Path existed but had no flow for this origin on any edge, or path was empty
            return 0.0
        else:
            # Return the non-negative minimum flow found
            return max(0.0, min_flow_on_path)  # Ensure non-negative
    # --- End Corrected _get_min_origin_flow ---

    # --- _calculate_shift_value ---
    def _calculate_shift_value(self, pas: PAS) -> float:
        """
        Full Newton step that completely equalizes travel times between the two segments.
        δ = (t_e2 - t_e1) / (Σ t'_{ij,e1} + Σ t'_{ij,e2}), clamped by available origin flow.
        """
        cost1 = self._calculate_path_cost(pas.e1)
        cost2 = self._calculate_path_cost(pas.e2)
        if abs(cost1 - cost2) < EPSILON or cost1 == float('inf') or cost2 == float('inf'):
            return 0.0
        deriv1 = self._calculate_path_derivative(pas.e1)
        deriv2 = self._calculate_path_derivative(pas.e2)
        denominator = deriv1 + deriv2
        if abs(denominator) < EPSILON or deriv1 == float('inf') or deriv2 == float('inf'):
            return 0.0

        # Full Newton step: equalizes costs in one step
        shift = (cost2 - cost1) / denominator

        # Clamp by available origin flow on the segment being reduced
        if shift > 0:
            max_shift = self._get_min_origin_flow(pas.e2, pas.o)
            return min(shift, max_shift)
        elif shift < 0:
            max_shift = self._get_min_origin_flow(pas.e1, pas.o)
            return max(shift, -max_shift)
        else:
            return 0.0
    # --- End _calculate_shift_value ---

    # --- _shift_flow (Corrected v11) ---
    def _shift_flow(self, pas: PAS, shift_value: float) -> bool:
        """Applies the flow shift to the graph for a given PAS."""
        if abs(shift_value) < EPSILON:
            return False
        if pas.o is None:
            logger.error(f"Shift Flow Error: PAS has None origin: {pas}")
            return False
        origin_node = pas.o
        shifted = False
        affected_edges = set(pas.e1) | set(pas.e2)
        
        try:
            flow_change_e1 = shift_value
            flow_change_e2 = -shift_value
            
            for u, v in pas.e1:
                data = self.graph.edges[u, v]
                if 'obflow' not in data:
                    data['obflow'] = defaultdict(float)
                data['obflow'][origin_node] = max(
                    0.0, data['obflow'].get(origin_node, 0.0) + flow_change_e1)
                
                # Skip OD flow updates during shifts to avoid bloat and slowness
                        
            for u, v in pas.e2:
                data = self.graph.edges[u, v]
                if 'obflow' not in data:
                    data['obflow'] = defaultdict(float)
                data['obflow'][origin_node] = max(
                    0.0, data['obflow'].get(origin_node, 0.0) + flow_change_e2)
                
                # Skip OD flow updates during shifts to avoid bloat and slowness
                    
            for u, v in affected_edges:
                data = self.graph.edges[u, v]
                data['flow'] = sum(data.get('obflow', {}).values())
            shifted = True
        except KeyError as e:
            logger.error(
                f"Shift Flow Error: Edge not found for PAS {pas}: {e}")
            return False
        except Exception as e:
            logger.exception(
                f"Shift Flow Error: Unexpected error for PAS {pas}: {e}")
            return False
        return shifted
    # --- End Corrected _shift_flow ---


    # --- _update_affected_edge_costs ---
    def _update_affected_edge_costs(self, affected_edges: Set[Tuple[Any, Any]]):
        """Recalculates costs only for edges affected by a flow shift."""
        # logger.debug(f"Updating costs for {len(affected_edges)} affected edges...") # Optional: Verbose logging
        for u, v in affected_edges:
            try:
                data = self.graph.edges[u, v]
                flow = max(0.0, data.get('flow', 0.0))
                data['cost'], data['dcost'] = self.cost_function(data, flow)
                if data['cost'] == float('inf') or math.isnan(data['cost']):
                    data['cost'] = float('inf')
                    data['dcost'] = 0.0
            except KeyError:
                logger.error(
                    f"Error updating cost: Edge ({u}, {v}) not found.")
            except Exception as e:
                logger.error(f"Error calculating cost for edge ({u}, {v}): {e}",
                             exc_info=self.verbose)
                data['cost'], data['dcost'] = float('inf'), 0.0

    # --- _refine_pas_list ---
    def _get_min_total_flow(self, path: Tuple[Tuple[Any, Any], ...]) -> float:
        """Returns the minimum *total* flow (all origins) along path — f_e from the paper."""
        if not path:
            return 0.0
        min_flow = float('inf')
        for u, v in path:
            try:
                flow = self.graph.edges[u, v].get('flow', 0.0)
                if flow < min_flow:
                    min_flow = flow
            except KeyError:
                return 0.0
        return max(0.0, min_flow) if min_flow != float('inf') else 0.0

    def _refine_pas_list(self):
        """
        Repeats flow-shifting over the PAS set 20 times per major iteration,
        matching Step 2 of Procedure 1 (TAPAS / iTAPAS) in Xie & Xie (2016).

        Each inner pass:
          2.1  Prune PASs where f_e1=0 or f_e2=0 and t_e1 ≠ t_e2
               (segment has no total flow but costs still differ → stale, eliminate).
          2.2  Full Newton flow shift from the higher-cost to the lower-cost segment.
        """
        if not self.pas_set:
            return

        PAS_REFINEMENT_ITERATIONS = 20
        logger.debug(
            f"Refining {len(self.pas_set)} PAS over {PAS_REFINEMENT_ITERATIONS} inner iterations...")

        for inner_iter in range(PAS_REFINEMENT_ITERATIONS):
            if not self.pas_set:
                break

            pas_changed_count = 0
            to_remove: Set[PAS] = set()

            for pas in list(self.pas_set):
                if pas not in self.pas_set:
                    continue

                # Step 2.1: prune stale PASs
                f_e1 = self._get_min_total_flow(pas.e1)
                f_e2 = self._get_min_total_flow(pas.e2)
                cost_e1 = self._calculate_path_cost(pas.e1)
                cost_e2 = self._calculate_path_cost(pas.e2)
                if (f_e1 <= EPSILON or f_e2 <= EPSILON) and abs(cost_e1 - cost_e2) > EPSILON:
                    to_remove.add(pas)
                    continue

                # Step 2.2: full Newton shift
                shift = self._calculate_shift_value(pas)
                if abs(shift) > EPSILON:
                    if self._shift_flow(pas, shift):
                        pas_changed_count += 1
                        self._update_affected_edge_costs(set(pas.e1) | set(pas.e2))

            for p in to_remove:
                self._remove_from_pas_set(p)
            logger.debug(
                f"  Inner iter {inner_iter + 1}/{PAS_REFINEMENT_ITERATIONS}: "
                f"{pas_changed_count} shifted, {len(to_remove)} pruned, "
                f"{len(self.pas_set)} PAS remaining.")
    # --- End _refine_pas_list ---

    # --- Proportions Extraction ---
    def _extract_proportions(self) -> Dict[Tuple[Any, Any], Dict[Tuple[Any, Any], float]]:
        """Extracts OD link proportions from directly tracked od_flow data."""
        od_link_prop = {}
        
        # Simply extract the directly tracked OD flows
        for edge_key, edge_data in self.graph.edges.items():
            od_flows = edge_data.get('od_flow', {})
            
            if od_flows:
                # Convert to clean Python floats and filter out very small flows
                clean_od_flows = {}
                for od_pair, flow_val in od_flows.items():
                    clean_flow = float(flow_val)
                    if clean_flow > EPSILON:
                        clean_od_flows[od_pair] = clean_flow
                
                if clean_od_flows:
                    od_link_prop[edge_key] = clean_od_flows
        
        return od_link_prop

    # --- Main Execution Method ---

    def run(self) -> Tuple[nx.DiGraph, float, Dict, Dict, float, int]:
        """Executes the TAPAS algorithm."""
        start_time = time.perf_counter()  # Overall start time
        logger.info("--- Starting TAPAS Algorithm ---")
        try:
            _ = self._run_all_or_nothing()  # Initial AON and cost calculation
            while self.iterations < self.max_iter:
                self.iterations += 1

                # 1. Calculate SP, TSTT, SPTT, Gap based on current costs
                # _calculate_sp_and_gap also calls _initialize_graph_costs internally
                self.tstt, self.sptt, self.gap, all_sp_paths, all_sp_cost = self._calculate_sp_and_gap()

                # Calculate total elapsed time
                elapsed_time = time.perf_counter() - start_time

                # Update log message format
                logger.info(
                    f"Iteration: {self.iterations}; Current gap: {self.gap:.6f}; TSTT: {self.tstt:.2f}; SPTT: {self.sptt:.2f} ; Elapsed: {elapsed_time:.2f}s"
                )

                # 2. Check convergence
                if self.gap <= self.accuracy:
                    logger.info(
                        f"Convergence criteria met (Gap {self.gap:.6f} <= {self.accuracy}).")
                    break

                # 3. Identify potential edges and find new PAS
                new_pas_count = self._identify_potential_edges_and_find_pas(
                    all_sp_paths, all_sp_cost)

                # 4. Check for stagnation (no new PAS and empty set)
                if new_pas_count == 0 and not self.pas_set:
                    logger.info(
                        f"Iter {self.iterations}: No new PAS found and PAS set empty. Stopping.")
                    # Re-calculate final gap based on current state before exiting
                    self.tstt, self.sptt, self.gap, _, _ = self._calculate_sp_and_gap()
                    break

                # 5. Refine PAS list (shift flows and update costs)
                if self.pas_set:
                    # Costs are already updated from _calculate_sp_and_gap before this step
                    self._refine_pas_list()  # Calls the revised single-pass refinement
                else:
                    logger.info(
                        f"Iter {self.iterations}: PAS set empty, skipping refinement.")

            # --- Loop End ---

            if self.iterations >= self.max_iter and self.gap > self.accuracy:
                logger.warning(
                    f"TAPAS reached max iterations ({self.max_iter}). Final Gap: {self.gap:.6f}")
            elif self.gap <= self.accuracy:
                logger.info(
                    f"TAPAS converged in {self.iterations} iterations.")

            logger.info("Calculating final shortest paths for output...")
            self._initialize_graph_costs()
            final_sptt = 0.0
            self.sp_edges.clear()
            self.eodtt.clear()
            for origin_zone, origin_node in self.from_cent.items():
                if origin_node not in self.graph:
                    continue
                try:
                    cost_dict_final, path_dict_final = nx.single_source_dijkstra(
                        self.graph, origin_node, weight='cost')
                    for dest_zone, dest_node in self.to_cent.items():
                        od_pair = (origin_zone, dest_zone)
                        demand_val = self.demand.get(od_pair, 0.0)
                        if origin_zone == dest_zone or demand_val < EPSILON:
                            if od_pair in self.demand:
                                self.sp_edges[od_pair] = []
                                self.eodtt[od_pair] = 0.0 if origin_zone == dest_zone else float(
                                    'inf')
                            continue

                        path_cost = cost_dict_final.get(
                            dest_node, float('inf'))

                        if od_pair in self.demand:
                            if path_cost != float('inf'):
                                path_nodes = path_dict_final.get(dest_node)
                                self.sp_edges[od_pair] = path_nodes if path_nodes else [
                                ]
                                self.eodtt[od_pair] = path_cost
                                final_sptt += demand_val * path_cost
                            else:
                                self.sp_edges[od_pair] = []
                                self.eodtt[od_pair] = float('inf')
                except Exception as e:
                    logger.exception(
                        f"Error during final SP calculation for origin {origin_node}: {e}")
                    # Attempt to fill remaining ODs for this origin with error state
                    for dest_zone, dest_node_orig in self.to_cent.items():
                        od_pair = (origin_zone, dest_zone)
                        if od_pair in self.demand and od_pair not in self.sp_edges:
                            self.sp_edges[od_pair] = []
                            self.eodtt[od_pair] = float('inf')

            self.tstt = sum(max(0.0, data.get('flow', 0.0)) * data['cost'] for _, _, data in self.graph.edges(
                data=True) if data.get('cost', float('inf')) != float('inf'))
            self.gap = max(0.0, (self.tstt / final_sptt) - 1.0) if final_sptt > EPSILON else (
                float('inf') if self.tstt > EPSILON else 0.0)

            total_time = time.perf_counter() - start_time
            logger.info("--- TAPAS Algorithm Finished ---")
            logger.info(
                f"Iterations: {self.iterations}, Final Gap: {self.gap:.6f}, Final TSTT: {self.tstt:.2f}, Total Time: {total_time:.2f}s")
            
            # Extract proportions if requested
            if self.proportions:
                od_link_prop = self._extract_proportions()
                return self.graph, self.tstt, self.sp_edges, self.eodtt, self.gap, self.iterations, od_link_prop
            else:
                return self.graph, self.tstt, self.sp_edges, self.eodtt, self.gap, self.iterations
        except TypeError as e:
            logger.error(
                f"TAPAS run failed due to unhashable node type: {e}", exc_info=True)
            if self.proportions:
                return self.graph, float('inf'), {}, {}, float('inf'), self.iterations, {}
            else:
                return self.graph, float('inf'), {}, {}, float('inf'), self.iterations
        except Exception as e:
            logger.exception(f"Fatal error during TAPAS run: {e}")
            if self.proportions:
                return self.graph, self.tstt, self.sp_edges, self.eodtt, self.gap, self.iterations, {}
            else:
                return self.graph, self.tstt, self.sp_edges, self.eodtt, self.gap, self.iterations


# --- Wrapper Function ---
def TAPAS(graph: nx.DiGraph,
          from_cent: Dict[Any, Any],
          to_cent: Dict[Any, Any],
          demand: Dict[Tuple[Any, Any], float],
          cost_function: Callable,
          max_iter: int = 100,
          accuracy: float = 0.001,
          x_bar: Optional[Dict[Tuple[Any, Any], float]] = None,
          ob_flow: Optional[Dict[Tuple[Any, Any], Dict[Any, float]]] = None,
          start_time: Optional[float] = None,
          verbose: bool = False,
          proportions: bool = False
          ):
    """Wrapper function to execute the TAPAS algorithm."""
    if start_time is None:
        start_time = time.perf_counter()
    try:
        solver = TAPASAlgorithm(
            graph=graph, demand=demand, from_cent=from_cent, to_cent=to_cent,
            cost_function=cost_function, max_iter=max_iter, accuracy=accuracy, verbose=verbose, proportions=proportions
        )
        result = solver.run()
        
        if proportions:
            graph_result, tstt, sp_edges, eodtt, gap, iterations, od_link_prop = result
            if not isinstance(graph_result, nx.DiGraph) or not isinstance(sp_edges, dict) or not isinstance(eodtt, dict):
                logger.error("TAPAS run method did not return expected data types.")
                return graph, float('inf'), {}, {}, {}
            return graph_result, tstt, sp_edges, eodtt, od_link_prop
        else:
            graph_result, tstt, sp_edges, eodtt, gap, iterations = result
            if not isinstance(graph_result, nx.DiGraph) or not isinstance(sp_edges, dict) or not isinstance(eodtt, dict):
                logger.error("TAPAS run method did not return expected data types.")
                return graph, float('inf'), {}, {}, float('inf'), 0
            return graph_result, tstt, sp_edges, eodtt, gap, iterations
    except TypeError as e:  # Catch validation errors from __init__
        logger.error(
            f"TAPAS failed initialization due to graph node validation error: {e}", exc_info=True)
        if proportions:
            return graph, float('inf'), {}, {}, {}
        else:
            return graph, float('inf'), {}, {}, float('inf'), 0
    except Exception as e:
        logger.exception(
            f"Unexpected error during TAPAS wrapper execution: {e}")
        if proportions:
            return graph, float('inf'), {}, {}, {}
        else:
            return graph, float('inf'), {}, {}, float('inf'), 0
