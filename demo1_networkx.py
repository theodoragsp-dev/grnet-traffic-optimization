# Demo 1: NetworkX on a real network (GRNET)
import matplotlib.pyplot as plt
import networkx as nx

from repetita import load_network

G = load_network("Grnet")
print(G.number_of_nodes(), "nodes,", G.number_of_edges(), "directed links")
print("Patra -> Athens:", G["Patra"]["Athens"])            # link attributes

# Shortest path: by hops (like RIP) and by OSPF weight
p_hops = nx.shortest_path(G, "Ermoupoli", "Athens")          # unweighted
p_w = nx.shortest_path(G, "Ermoupoli", "Kavala", weight="w")
print("hops:  ", p_hops, "cost", nx.path_weight(G, p_hops, "w"))
print("weight:", p_w, "cost", nx.path_weight(G, p_w, "w"))

# All shortest paths by OSPF weight (ties -> ECMP splits the traffic)
print("ties:  ", list(nx.all_shortest_paths(G, "Mytilini", "Ioannina", weight="w")))

# Draw with real coordinates (nodes without coordinates are skipped)
pos = {v: (d["lon"], d["lat"]) for v, d in G.nodes(data=True) if d["lon"] or d["lat"]}
H = G.subgraph(pos).to_undirected()
nx.draw_networkx(H, pos, node_size=60, font_size=7, edge_color="lightgrey")

# Highlight the two paths: thick blue = by OSPF weight, thin red on top = by hops
def path_edges(p):
    return [(u, v) for u, v in zip(p, p[1:]) if u in pos and v in pos]

nx.draw_networkx_edges(H, pos, edgelist=path_edges(p_w), width=5, edge_color="tab:blue",
                       label=f"weight: cost {nx.path_weight(G, p_w, 'w')}")
nx.draw_networkx_edges(H, pos, edgelist=path_edges(p_hops), width=2, edge_color="tab:red",
                       label=f"hops: cost {nx.path_weight(G, p_hops, 'w')}")
plt.legend()
plt.axis("equal")
plt.show()
