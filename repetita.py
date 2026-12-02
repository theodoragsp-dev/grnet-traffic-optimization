"""Load real networks and traffic matrices from REPETITA.

REPETITA: Gay, Schaus, Vissicchio, "REPETITA: Repeatable Experiments for Performance
Evaluation of Traffic-Engineering Algorithms", arXiv:1710.08665.
Files are downloaded from https://github.com/svissicchio/Repetita into ./data_cache.

    G = load_network("Grnet")     # directed graph
    D = load_demands("Grnet", 0)  # {(source, target): Mbps}

Link attributes: cap (Mbps), w (OSPF weight), delay.   Node attributes: lon, lat.
"""
import json
import os
import urllib.request

import networkx as nx

DATASET = "2016TopologyZooUCL_inverseCapacity"
RAW = "https://raw.githubusercontent.com/svissicchio/Repetita/master/data/" + DATASET
API = "https://api.github.com/repos/svissicchio/Repetita/contents/data/" + DATASET
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")


def _fetch(url, fname):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, fname)
    if not os.path.exists(path):                      # download only the first time
        with urllib.request.urlopen(url, timeout=60) as r:
            open(path, "wb").write(r.read())
    return open(path, encoding="utf-8").read()


def list_networks():
    files = json.loads(_fetch(API, "_index.json"))
    return sorted(f["name"][:-6] for f in files if f["name"].endswith(".graph"))


def load_network(name):
    lines = _fetch(f"{RAW}/{name}.graph", f"{name}.graph").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("NODES"))
    G = nx.DiGraph(name=name)
    ids = {}
    for k in range(int(lines[i].split()[1])):
        label, x, y = lines[i + 2 + k].split()[:3]
        node = label.split("_", 1)[1] if "_" in label else label
        node = label if node in G else node                # keep names unique
        ids[k] = node
        G.add_node(node, lon=float(x), lat=float(y))
    j = next(k for k, l in enumerate(lines) if l.startswith("EDGES"))
    for l in lines[j + 2: j + 2 + int(lines[j].split()[1])]:
        _, s, d, w, bw, delay = l.split()[:6]
        u, v, cap = ids[int(s)], ids[int(d)], int(bw) / 1000          # kbps -> Mbps
        if G.has_edge(u, v):                               # parallel links: add capacity
            G[u][v]["cap"] += cap
            G[u][v]["w"] = min(G[u][v]["w"], int(w))
        else:
            G.add_edge(u, v, cap=cap, w=int(w), delay=float(delay))
    return G


def load_demands(name, tm=0):
    ids = list(load_network(name).nodes)
    lines = _fetch(f"{RAW}/{name}.{tm:04d}.demands", f"{name}.{tm:04d}.demands").splitlines()
    k = next(q for q, l in enumerate(lines) if l.startswith("DEMANDS"))
    D = {}
    for l in lines[k + 2: k + 2 + int(lines[k].split()[1])]:
        _, s, t, bw = l.split()[:4]
        key = (ids[int(s)], ids[int(t)])
        D[key] = D.get(key, 0) + int(bw) / 1000
    return D


def check_result(G, res):
    """The common format every method must return, so the final app can use it."""
    for key in ("loads", "util", "max_util", "worst", "info"):
        assert key in res, f"missing key: {key}"
    assert set(res["loads"]) == set(G.edges), "loads must have one value per directed link"
    assert abs(res["max_util"] - max(res["util"].values())) < 1e-9, "max_util must be the largest util"
    assert res["worst"] in G.edges, "worst must be a link (u, v)"
    return True
