#!/usr/bin/env python3
"""
Chicago Sketch benchmark test for the iTAPAS implementation (Xie & Xie, 2016).

Parameters match Section 7 / Procedure 5 of the paper (same as SiouxFalls):
  - Convergence criterion : relative gap ≤ 1e-6
  - μ (cost effective)    : 0.5   (MU_PAS_MATCH)
  - ν (flow effective)    : 0.25  (NU_FLOW_EFFECTIVE)
  - Inner refinement      : 20 iterations per major iteration (Step 2)
  - BPR                   : t(v) = FFT × (1 + 0.15 × (v/cap)⁴)
  - Chicago Sketch        : 387 zones, 933 nodes, 2950 links

Network structure: zones 1–387 are centroid nodes; nodes 388–933 are
non-centroid.  Connector links (link_type=3, FFT=0) join zone centroids
to the physical network.

Maximum-entropy path flows use the same two-phase normalised DFS as the
SiouxFalls test (Bar-Gera 2010, Eq. 24 proportional routing).
"""

import sys
import os
import time
import math
import csv
import networkx as nx
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from rapidxpy.scripts.core.tapas import TAPAS

# ── Paper parameters ─────────────────────────────────────────────────────────
ACCURACY  = 1e-6    # relative gap convergence criterion (Section 7)
MAX_ITER  = 500     # iteration budget (large network; paper shows fast convergence)
VERBOSE   = True    # log each iteration

MIN_PATH_FLOW = 1e-4   # minimum path flow to record (larger threshold for big network)
MAX_PATH_DEPTH = 50    # DFS depth limit per path (safety guard for large network)


# ── Network parsing ───────────────────────────────────────────────────────────

def parse_network(net_file: str) -> Tuple[List[Dict], int, int]:
    """
    Parse a TNTP network file.
    Returns (links, num_zones, num_nodes) extracted from metadata.
    """
    links: List[Dict] = []
    num_zones = 0
    num_nodes = 0
    in_data = False

    with open(net_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith('<NUMBER OF ZONES>'):
                try:
                    num_zones = int(line.split('>')[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass
            elif line.startswith('<NUMBER OF NODES>'):
                try:
                    num_nodes = int(line.split('>')[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass
            if '<END OF METADATA>' in line:
                in_data = True
                continue
            if not in_data or not line or line.startswith('~') or line.startswith('<'):
                continue
            parts = line.rstrip(';').split()
            if len(parts) < 7:
                continue
            try:
                links.append({
                    'from'     : int(parts[0]),
                    'to'       : int(parts[1]),
                    'capacity' : float(parts[2]),
                    'length'   : float(parts[3]),
                    'FFT'      : float(parts[4]),
                    'alpha'    : float(parts[5]),
                    'beta'     : float(parts[6]),
                    'link_type': int(parts[9]) if len(parts) > 9 else 1,
                    'flow'     : 0.0,
                    'cost'     : max(float(parts[4]), 0.0),
                    'dcost'    : 0.0,
                })
            except (ValueError, IndexError):
                continue

    return links, num_zones, num_nodes


def parse_trips(trips_file: str) -> Dict[Tuple[int, int], float]:
    """Parse a TNTP OD demand file."""
    demand: Dict[Tuple[int, int], float] = {}
    origin: Optional[int] = None

    with open(trips_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('<') or line.startswith('~'):
                continue
            if line.startswith('Origin'):
                try:
                    origin = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
                continue
            if origin is not None and ':' in line:
                for entry in line.split(';'):
                    entry = entry.strip()
                    if ':' not in entry:
                        continue
                    dest_s, flow_s = entry.split(':', 1)
                    try:
                        dest = int(dest_s.strip())
                        flow = float(flow_s.strip())
                        if flow > 0.0:
                            demand[(origin, dest)] = flow
                    except ValueError:
                        pass

    return demand


# ── BPR cost function ─────────────────────────────────────────────────────────

def bpr_cost(data: Dict, flow: float) -> Tuple[float, float]:
    """
    BPR: t(v) = FFT × (1 + α × (v/cap)^β),  t'(v) = FFT × α × β × v^(β-1)/cap^β.
    Connector links with FFT=0 always return (0, 0).
    """
    fft      = data.get('FFT', 0.0)
    alpha    = data.get('alpha', 0.15)
    beta     = data.get('beta', 4.0)
    capacity = data.get('capacity', 1.0)

    if fft <= 0.0:
        return 0.0, 0.0
    if capacity <= 0.0 or flow < 0.0:
        return fft, 0.0
    try:
        ratio = flow / capacity
        cost  = fft * (1.0 + alpha * math.pow(ratio, beta))
        if beta >= 1.0 and flow > 0.0:
            dcost = fft * alpha * beta * math.pow(flow, beta - 1.0) / math.pow(capacity, beta)
        else:
            dcost = 0.0
        return cost, dcost
    except (ValueError, OverflowError):
        return fft, 0.0


# ── Graph construction ────────────────────────────────────────────────────────

def build_graph(links: List[Dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for lk in links:
        attrs = {k: v for k, v in lk.items() if k not in ('from', 'to')}
        G.add_edge(lk['from'], lk['to'], **attrs)
    return G


# ── Maximum-entropy path flow extraction ─────────────────────────────────────

def extract_max_entropy_paths(
    graph: nx.DiGraph,
    demand: Dict[Tuple[int, int], float],
    from_cent: Dict[int, int],
    to_cent: Dict[int, int],
) -> List[Dict]:
    """
    Extract maximum-entropy path flows from equilibrium origin-based link flows.

    Two-phase normalised DFS (Bar-Gera 2010, Eq. 24):
      Phase 1 — DFS collects unnormalised path weights
                 (products of proportional split ratios p(n→k|r) = x^r_{nk}/Σ x^r_{nk}).
      Phase 2 — normalise so that Σ h_p = q_{rs} for every OD pair.

    MAX_PATH_DEPTH caps the DFS to avoid exponential blowup on large networks.
    """
    records: List[Dict] = []
    path_id = 0

    for (orig_zone, dest_zone), demand_val in sorted(demand.items()):
        if demand_val <= MIN_PATH_FLOW:
            continue
        orig_node = from_cent.get(orig_zone)
        dest_node = to_cent.get(dest_zone)
        if orig_node is None or dest_node is None or orig_node == dest_node:
            continue

        # ── Phase 1: DFS collecting unnormalised path weights ─────────────
        unnorm: List[Tuple[List[int], float]] = []
        stack = [(orig_node, [orig_node], 1.0, frozenset([orig_node]))]

        while stack:
            node, path_nodes, weight, visited = stack.pop()

            if node == dest_node:
                if weight > 0.0:
                    unnorm.append((path_nodes, weight))
                continue

            if len(path_nodes) >= MAX_PATH_DEPTH:
                continue   # depth limit: discard this branch

            out: List[Tuple[int, float]] = []
            total = 0.0
            for succ in graph.successors(node):
                if succ in visited:
                    continue
                try:
                    f = graph.edges[node, succ].get('obflow', {}).get(orig_node, 0.0)
                except KeyError:
                    continue
                if f > MIN_PATH_FLOW:
                    out.append((succ, f))
                    total += f

            if not out or total <= MIN_PATH_FLOW:
                continue

            for succ, f in out:
                child_weight = weight * (f / total)
                if child_weight > 0.0:
                    stack.append((succ, path_nodes + [succ], child_weight, visited | {succ}))

        if not unnorm:
            continue

        # ── Phase 2: normalise → Σ h_p = demand_val ──────────────────────
        weight_sum = sum(w for _, w in unnorm)
        if weight_sum <= 0.0:
            continue
        scale = demand_val / weight_sum

        for path_nodes, w in unnorm:
            path_flow = w * scale
            if path_flow > MIN_PATH_FLOW:
                path_id += 1
                records.append({
                    'path_id'    : path_id,
                    'origin'     : orig_zone,
                    'destination': dest_zone,
                    'nodes'      : ' -> '.join(str(n) for n in path_nodes),
                    'flow'       : round(path_flow, 4),
                })

    return records


# ── Benchmark comparison ──────────────────────────────────────────────────────

def compare_benchmark(graph: nx.DiGraph, flow_file: str) -> Dict:
    """Compare modelled link volumes against ChicagoSketch_flow.tntp reference."""
    ref: Dict[Tuple[int, int], float] = {}
    with open(flow_file) as f:
        next(f)   # skip header
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    ref[(int(parts[0]), int(parts[1]))] = float(parts[2])
                except ValueError:
                    pass

    rel_errors = []
    for (u, v), ref_vol in ref.items():
        if graph.has_edge(u, v):
            model_vol = graph.edges[u, v].get('flow', 0.0)
            rel_errors.append(abs(model_vol - ref_vol) / max(abs(ref_vol), 1.0))

    return {
        'links'         : len(rel_errors),
        'mean_rel_error': sum(rel_errors) / len(rel_errors) if rel_errors else float('inf'),
        'max_rel_error' : max(rel_errors) if rel_errors else float('inf'),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    base    = os.path.dirname(os.path.abspath(__file__))
    cs_dir  = os.path.join(base, 'ChicagoSketch')

    net_file     = os.path.join(cs_dir, 'ChicagoSketch_net.tntp')
    trips_file   = os.path.join(cs_dir, 'ChicagoSketch_trips.tntp')
    flow_file    = os.path.join(cs_dir, 'ChicagoSketch_flow.tntp')
    out_csv      = os.path.join(base, 'chicago_sketch_path_flows.csv')
    out_link_csv = os.path.join(base, 'chicago_sketch_ue_link_flows.csv')
    out_entropy  = os.path.join(base, 'chicago_sketch_entropy.txt')

    sep = '=' * 62
    print(sep)
    print('  Chicago Sketch iTAPAS Benchmark  (Xie & Xie, 2016)')
    print(sep)

    # ── 1. Parse ──────────────────────────────────────────────
    print('\n[1/5] Parsing network and OD demand...')
    links, num_zones, num_nodes = parse_network(net_file)
    demand = parse_trips(trips_file)
    graph  = build_graph(links)

    # Centroid nodes are zones 1..num_zones
    from_cent = {z: z for z in range(1, num_zones + 1)}
    to_cent   = {z: z for z in range(1, num_zones + 1)}

    print(f'      Zones     : {num_zones}')
    print(f'      Nodes     : {graph.number_of_nodes()}  (metadata: {num_nodes})')
    print(f'      Links     : {graph.number_of_edges()}')
    print(f'      OD pairs  : {len(demand)}')
    print(f'      Total dem : {sum(demand.values()):.1f}')

    # ── 2. Run iTAPAS ─────────────────────────────────────────
    print(f'\n[2/5] Running iTAPAS  (accuracy={ACCURACY:.0e}, max_iter={MAX_ITER})')
    print(f'      Parameters from Xie & Xie (2016):')
    print(f'        μ (cost effective) = 0.5,  ν (flow effective) = 0.25')
    print(f'        Inner refinement   = 20 passes per major iteration')
    print()

    wall_start = time.perf_counter()

    result = TAPAS(
        graph         = graph,
        from_cent     = from_cent,
        to_cent       = to_cent,
        demand        = demand,
        cost_function = bpr_cost,
        max_iter      = MAX_ITER,
        accuracy      = ACCURACY,
        verbose       = VERBOSE,
        proportions   = False,
    )

    wall_time = time.perf_counter() - wall_start
    solved_graph, tstt, sp_edges, eodtt, gap, iterations = result

    # ── 3. Convergence summary ────────────────────────────────
    entropy  = solved_graph.graph.get('entropy',  0.0)
    prop_gap = solved_graph.graph.get('prop_gap', 0.0)
    print(f'\n[3/6] Convergence summary')
    print(f'      Iterations  : {iterations}')
    print(f'      Final gap   : {gap:.4e}')
    print(f'      TSTT        : {tstt:.4f}')
    print(f'      Entropy     : {entropy:.4f}')
    print(f'      Prop gap Gp : {prop_gap:.4e}')
    print(f'      Wall-clock  : {wall_time:.3f} s')

    # ── 4. Benchmark comparison ───────────────────────────────
    print(f'\n[4/6] Comparing link volumes against ChicagoSketch_flow.tntp...')
    stats = compare_benchmark(solved_graph, flow_file)
    print(f'      Links checked     : {stats["links"]}')
    print(f'      Mean relative err : {stats["mean_rel_error"]:.4%}')
    print(f'      Max  relative err : {stats["max_rel_error"]:.4%}')

    # ── 5. Save UE link flows ─────────────────────────────────
    print(f'\n[5/6] Saving UE link flows...')
    with open(out_link_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['from_node', 'to_node', 'flow', 'cost', 'FFT', 'capacity'])
        for u, v, data in sorted(solved_graph.edges(data=True)):
            writer.writerow([
                u, v,
                round(data.get('flow', 0.0), 6),
                round(data.get('cost', 0.0), 8),
                data.get('FFT', 0.0),
                data.get('capacity', 0.0),
            ])
    print(f'      Saved to      : {out_link_csv}')

    # Save entropy summary
    with open(out_entropy, 'w') as f:
        f.write('Network         : ChicagoSketch\n')
        f.write('Algorithm       : iTAPAS (Xie & Xie, 2016)\n')
        f.write(f'Iterations      : {iterations}\n')
        f.write(f'Final gap       : {gap:.6e}\n')
        f.write(f'TSTT            : {tstt:.4f}\n')
        f.write(f'Entropy (Eq.24) : {entropy:.6f}\n')
        f.write(f'Prop gap Gp     : {prop_gap:.6e}\n')
        f.write(f'Wall-clock (s)  : {wall_time:.3f}\n')
    print(f'      Entropy txt   : {out_entropy}')

    # ── 6. Maximum-entropy path flows ─────────────────────────
    print(f'\n[6/6] Extracting maximum-entropy path flows...')
    t_path = time.perf_counter()
    path_records = extract_max_entropy_paths(solved_graph, demand, from_cent, to_cent)
    t_path = time.perf_counter() - t_path

    total_demand  = sum(demand.values())
    assigned_flow = sum(r['flow'] for r in path_records)
    print(f'      Paths found   : {len(path_records)}')
    print(f'      Total demand  : {total_demand:.1f}')
    print(f'      Assigned flow : {assigned_flow:.1f}')
    print(f'      Coverage      : {assigned_flow / total_demand:.4%}')
    print(f'      Extraction    : {t_path:.3f} s')

    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['path_id', 'origin', 'destination', 'nodes', 'flow'])
        writer.writeheader()
        writer.writerows(path_records)
    print(f'      Saved to      : {out_csv}')

    # ── Final summary ─────────────────────────────────────────
    print(f'\n{sep}')
    print(f'  Total wall-clock time  : {wall_time + t_path:.3f} s')
    print(f'  Relative gap achieved  : {gap:.4e}  (target: {ACCURACY:.0e})')
    print(f'  Entropy (Eq. 24)       : {entropy:.4f}')
    print(sep)


if __name__ == '__main__':
    main()
