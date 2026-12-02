# Project 1: Πόσες διαδρομές χρειάζεται ένα δίκτυο;
# Εγκατάσταση: python -m pip install "pulp<4" networkx matplotlib

import sys
from itertools import islice

import matplotlib.pyplot as plt
import networkx as nx
import pulp

from repetita import load_network, load_demands, check_result

sys.stdout.reconfigure(encoding="utf-8")

NAME, KMAX = "Grnet", 10

# Βήμα 3: ψευδοκώδικας
#
# link_path(G, D, k):
#   για κάθε ζήτηση d: P_d = οι k συντομότερες απλές διαδρομές (αντί για όλες)
#   μεταβλητές x_dp >= 0, r >= 0 ·  ελαχιστοποίησε r
#   για κάθε d:       sum_p x_dp = h_d
#   για κάθε ζεύξη e: sum_{d,p: e in p} x_dp <= r * c_e
#
# node_link(G, D):
#   μεταβλητές f_se >= 0 (ροή με αφετηρία s στη ζεύξη e), r >= 0 ·  ελαχιστοποίησε r
#   για κάθε αφετηρία s και κόμβο v:
#       out(v) - in(v) = sum_t h_st  αν v = s,  αλλιώς -h_sv
#   για κάθε ζεύξη e: sum_s f_se <= r * c_e
#   (ομαδοποίηση ανά αφετηρία: ίδιο βέλτιστο, πολύ μικρότερο LP)


def result(G, loads, info):
    # Κοινό format για κάθε μέθοδο
    util = {e: loads[e] / G.edges[e]["cap"] for e in G.edges}
    worst = max(util, key=util.get)
    res = {"loads": loads, "util": util, "max_util": util[worst],
           "worst": worst, "info": info}
    check_result(G, res)
    return res


def link_path(G, D, k, paths=None):
    if paths is None:
        paths = {d: list(islice(nx.shortest_simple_paths(G, d[0], d[1], weight="w"), k))
                 for d in D}

    prob = pulp.LpProblem("link_path", pulp.LpMinimize)
    r = pulp.LpVariable("r", lowBound=0)
    prob += r

    x = {}
    on = {e: [] for e in G.edges}            # ζεύξη -> μεταβλητές που τη διασχίζουν
    for i, d in enumerate(D):
        P = paths[d][:k]
        for j, p in enumerate(P):
            x[d, j] = pulp.LpVariable(f"x{i}_{j}", lowBound=0)
            for e in zip(p, p[1:]):
                on[e].append(x[d, j])
        # Το άθροισμα των ροών κάθε ζήτησης πρέπει να ισούται με h
        prob += pulp.lpSum(x[d, j] for j in range(len(P))) == D[d], f"demand_{i}"

    # Το φορτίο κάθε ζεύξης δεν ξεπερνά r * χωρητικότητα
    for n, e in enumerate(G.edges):
        if on[e]:
            prob += pulp.lpSum(on[e]) <= r * G.edges[e]["cap"], f"link_{n}"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    loads = {e: sum(v.value() or 0 for v in on[e]) for e in G.edges}
    used = sum(1 for v in x.values() if (v.value() or 0) > 1e-9)
    return result(G, loads, {"method": "link_path", "k": k, "paths_used": used,
                             "status": pulp.LpStatus[prob.status]})


def node_link(G, D):
    srcs = sorted({s for s, t in D})
    idx = {v: i for i, v in enumerate(G.nodes)}
    out_total = {s: sum(h for (a, t), h in D.items() if a == s) for s in srcs}

    prob = pulp.LpProblem("node_link", pulp.LpMinimize)
    r = pulp.LpVariable("r", lowBound=0)
    prob += r

    f = {(s, a, b): pulp.LpVariable(f"f{idx[s]}_{idx[a]}_{idx[b]}", lowBound=0)
         for s in srcs for a, b in G.edges}

    # Διατήρηση ροής σε κάθε κόμβο, για κάθε αφετηρία
    for s in srcs:
        for v in G.nodes:
            out_ = pulp.lpSum(f[s, a, b] for a, b in G.out_edges(v))
            in_ = pulp.lpSum(f[s, a, b] for a, b in G.in_edges(v))
            rhs = out_total[s] if v == s else -D.get((s, v), 0)
            prob += out_ - in_ == rhs, f"node{idx[s]}_{idx[v]}"

    for a, b in G.edges:
        prob += (pulp.lpSum(f[s, a, b] for s in srcs) <= r * G.edges[a, b]["cap"],
                 f"arc{idx[a]}_{idx[b]}")

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    loads = {(a, b): sum(f[s, a, b].value() or 0 for s in srcs) for a, b in G.edges}
    return result(G, loads, {"method": "node_link", "status": pulp.LpStatus[prob.status]})


def draw(res, title, vmax):
    # Χρώμα και πάχος ζεύξης = χρησιμοποίηση
    pos = {v: (d["lon"], d["lat"]) for v, d in G.nodes(data=True) if d["lon"] or d["lat"]}
    H = G.subgraph(pos).to_undirected()
    u = [max(res["util"].get((a, b), 0), res["util"].get((b, a), 0)) for a, b in H.edges]
    nx.draw_networkx_nodes(H, pos, node_size=40, node_color="navy")
    nx.draw_networkx_edges(H, pos, edge_color=u, edge_cmap=plt.cm.RdYlGn_r,
                           edge_vmin=0, edge_vmax=vmax, width=[1 + 5 * x / vmax for x in u])
    plt.title(f"{title}: μέγιστη χρησιμοποίηση = {res['max_util']:.3f}")
    plt.axis("equal")


# Βήμα 1: Εξερεύνηση
G = load_network(NAME)
D = {d: h for d, h in load_demands(NAME, 0).items() if h > 0 and d[0] != d[1]}
print(G.number_of_nodes(), "κόμβοι,", G.number_of_edges(), "κατευθυνόμενες ζεύξεις,",
      len(D), "ζητήσεις")

V = sum(D.values()) / 1000          # Mbps -> Gbps
print(f"Συνολικός όγκος V = {V:.2f} Gbps")

pos = {v: (d["lon"], d["lat"]) for v, d in G.nodes(data=True) if d["lon"] or d["lat"]}
H = G.subgraph(pos).to_undirected()
nx.draw_networkx(H, pos, node_size=60, font_size=7, edge_color="grey")
plt.title(f"{NAME}: {G.number_of_nodes()} κόμβοι, {G.number_of_edges()} ζεύξεις, {len(D)} ζητήσεις")
plt.axis("equal")
plt.show()

# Βήμα 2: Πρόβλεψη
# Η μέγιστη χρησιμοποίηση πέφτει όσο αυξάνεται το k, με φθίνουσα απόδοση,
# και πλησιάζει από πάνω τη βέλτιστη τιμή του node-link.

# Βήμα 4-5: Πειραματισμός k = 1..10 και σύγκριση με το βέλτιστο (node-link)
paths = {d: list(islice(nx.shortest_simple_paths(G, d[0], d[1], weight="w"), KMAX))
         for d in D}
opt = node_link(G, D)
print("node-link (βέλτιστο):", round(opt["max_util"], 4), "στη ζεύξη", opt["worst"])

res = {}
for k in range(1, KMAX + 1):
    res[k] = link_path(G, D, k, paths)
    gap = 100 * (res[k]["max_util"] / opt["max_util"] - 1)
    print(f"k = {k:2d}  max_util = {res[k]['max_util']:.4f}  "
          f"απόκλιση = {gap:.2f}%  διαδρομές σε χρήση = {res[k]['info']['paths_used']}")

for tol in (0.05, 0.01):
    ok = [k for k in res if res[k]["max_util"] <= (1 + tol) * opt["max_util"]]
    print(f"μικρότερο k με απόκλιση <= {tol:.0%}:", min(ok) if ok else f"> {KMAX}")

# Βήμα 6: Οπτικοποίηση
plt.plot(list(res), [r_["max_util"] for r_ in res.values()], "o-", label="link-path (k διαδρομές)")
plt.axhline(opt["max_util"], color="tab:red", ls="--", label="node-link (βέλτιστο)")
plt.xlabel("k")
plt.ylabel("μέγιστη χρησιμοποίηση")
plt.legend()
plt.show()

vmax = max(res[1]["max_util"], opt["max_util"])
plt.figure(figsize=(8, 7))
draw(res[1], "k = 1", vmax)
plt.show()
plt.figure(figsize=(8, 7))
draw(opt, "Βέλτιστο (node-link)", vmax)
plt.show()