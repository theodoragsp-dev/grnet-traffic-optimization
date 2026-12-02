# Παράδειγμα τριγώνου, Pióro, Michal, and Deep Medhi. Routing, flow, and capacity design in communication and computer networks. Elsevier, 2004., §2.1–2.3
# Εγκατάσταση: python -m pip install "pulp<4" networkx

import sys
import networkx as nx
import pulp

sys.stdout.reconfigure(encoding="utf-8")

# Ζεύξεις και χωρητικότητες
g = nx.Graph()
g.add_edge(1, 2, capacity=10)
g.add_edge(1, 3, capacity=10)
g.add_edge(2, 3, capacity=15)

DEMANDS = {(1, 2): 5, (1, 3): 7, (2, 3): 8}


def links_of(path):
    # Π.χ. [1, 3, 2] -> [(1, 3), (2, 3)]
    return [
        tuple(sorted(e))
        for e in zip(path, path[1:])
    ]


def link_path(demands, cost=None, minmax=False):
    paths = {
        d: sorted(nx.all_simple_paths(g, d[0], d[1]), key=len)
        for d in demands
    }

    prob = pulp.LpProblem("link_path", pulp.LpMinimize)

    x = {
        tuple(p): pulp.LpVariable(
            "x" + "".join(map(str, p)),
            lowBound=0
        )
        for d in demands
        for p in paths[d]
    }

    if minmax:
        r = pulp.LpVariable("r", lowBound=0)
        prob += r
    else:
        prob += pulp.lpSum(cost(p) * x[p] for p in x)

    # Το άθροισμα των ροών κάθε ζήτησης πρέπει να ισούται με h
    for d, h in demands.items():
        prob += (
            pulp.lpSum(x[tuple(p)] for p in paths[d]) == h,
            f"demand_{d[0]}{d[1]}"
        )

    # Το φορτίο κάθε ζεύξης δεν ξεπερνά τη χωρητικότητά της
    for a, b in g.edges:
        load = pulp.lpSum(
            x[p] for p in x
            if (a, b) in links_of(p)
        )

        c = g[a][b]["capacity"]

        if minmax:
            prob += load <= r * c, f"link_{a}{b}"
        else:
            prob += load <= c, f"link_{a}{b}"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    flows = {p: v.value() for p, v in x.items()}

    return (
        pulp.LpStatus[prob.status],
        pulp.value(prob.objective),
        flows
    )


def loads(flows):
    edges = sorted(tuple(sorted(e)) for e in g.edges)

    return {
        e: sum(
            f for p, f in flows.items()
            if e in links_of(p)
        )
        for e in edges
    }


def show(title, status, F, flows):
    print(f"\n{title}")
    print(f"  κατάσταση: {status}, F* = {F:g}")

    print(
        "  ροές:",
        ", ".join(
            f"x{''.join(map(str, p))} = {v:g}"
            for p, v in flows.items()
        )
    )

    print(
        "  φορτία:",
        ", ".join(
            f"{a}-{b}: {load:g}/{g[a][b]['capacity']}"
            for (a, b), load in loads(flows).items()
        )
    )


def hops(path):
    # Κόστος 1 ανά ζεύξη
    return len(path) - 1


def odd(path):
    # Κόστος (2.1.3): απευθείας 2, μέσω τρίτου κόμβου 1
    return 2 if len(path) == 2 else 1


# §2.1: link-path

print("\n§2.1 Διατύπωση link-path")

show(
    "Πρόβλημα (2.1.2), κόστος (2.1.1b) — F* = 20",
    *link_path(DEMANDS, hops)
)

show(
    "Κόστος (2.1.3) — F* = 25",
    *link_path(DEMANDS, odd)
)


# §2.2: node-link

print("\n§2.2 Διατύπωση node-link")

dg = g.to_directed()
dd = {(1, 2): 5, (1, 3): 7, (2, 3): 8}

prob = pulp.LpProblem("node_link", pulp.LpMinimize)

f = {
    (a, b, d): pulp.LpVariable(
        f"x{a}{b}_{d[0]}{d[1]}",
        lowBound=0
    )
    for a, b in dg.edges
    for d in dd
}

prob += pulp.lpSum(f.values())

# Διατήρηση ροής σε κάθε κόμβο, για κάθε ζήτηση
for v in dg.nodes:
    for d, h in dd.items():
        out_ = pulp.lpSum(
            f[a, b, d]
            for a, b in dg.out_edges(v)
        )

        in_ = pulp.lpSum(
            f[a, b, d]
            for a, b in dg.in_edges(v)
        )

        if v == d[0]:
            rhs = h
        elif v == d[1]:
            rhs = -h
        else:
            rhs = 0

        prob += out_ - in_ == rhs, f"node{v}_{d[0]}{d[1]}"

for a, b in dg.edges:
    prob += (
        pulp.lpSum(f[a, b, d] for d in dd)
        <= dg[a][b]["capacity"],
        f"arc{a}{b}"
    )

prob.solve(pulp.PULP_CBC_CMD(msg=False))

print(
    f"  μεταβλητές: {len(f)}, "
    f"περιορισμοί: {len(prob.constraints)}"
)

print(
    f"  κατάσταση: {pulp.LpStatus[prob.status]}, "
    f"F* = {pulp.value(prob.objective):g}"
)

print(
    "  μη μηδενικές ροές:",
    ", ".join(
        f"{v.name} = {v.value():g}"
        for v in f.values()
        if v.value() > 1e-9
    )
)


# §2.3: συμβολισμός x_dp

print("\n§2.3 Συμβολισμός x_dp")

paths = {
    d: sorted(nx.all_simple_paths(g, d[0], d[1]), key=len)
    for d in DEMANDS
}

link_id = {
    e: i + 1
    for i, e in enumerate(
        sorted(tuple(sorted(e)) for e in g.edges)
    )
}

for d_id, d in enumerate(DEMANDS, start=1):
    for p_id, p in enumerate(paths[d], start=1):
        name = "x" + "".join(map(str, p))
        links = ", ".join(
            str(link_id[e]) for e in links_of(p)
        )

        print(
            f"  {name:4s} -> x{d_id}{p_id}, "
            f"ζεύξεις: {{{links}}}"
        )


# Άσκηση 2.1

print("\nΆσκηση 2.1: χωρίς ζήτηση <1,3>")

st, F, fl = link_path(
    {(1, 2): 5, (2, 3): 8},
    hops
)

show(
    "x12 -> x11, x132 -> x12, x23 -> x21, x213 -> x22",
    st, F, fl
)


# Άσκηση 2.2

def feasible(flows):
    dem = {
        (1, 2): flows[1, 2] + flows[1, 3, 2],
        (1, 3): flows[1, 3] + flows[1, 2, 3],
        (2, 3): flows[2, 3] + flows[2, 1, 3]
    }

    ok_d = all(
        abs(dem[d] - DEMANDS[d]) < 1e-9
        for d in DEMANDS
    )

    ok_c = all(
        load <= g[a][b]["capacity"] + 1e-9
        for (a, b), load in loads(flows).items()
    )

    return ok_d and ok_c and min(flows.values()) >= 0


print("\nΆσκηση 2.2: άλλες εφικτές λύσεις του (2.1.1a)")

CANDIDATES = {
    "Α (λύση του 2.1.3)": {
        (1, 2): 0,
        (1, 3, 2): 5,
        (1, 3): 1,
        (1, 2, 3): 6,
        (2, 3): 4,
        (2, 1, 3): 4
    },
    "Β (2 μονάδες <1,3> μέσω 2)": {
        (1, 2): 5,
        (1, 3, 2): 0,
        (1, 3): 5,
        (1, 2, 3): 2,
        (2, 3): 8,
        (2, 1, 3): 0
    },
    "Γ (όλα μέσω του τρίτου)": {
        (1, 2): 0,
        (1, 3, 2): 5,
        (1, 3): 0,
        (1, 2, 3): 7,
        (2, 3): 0,
        (2, 1, 3): 8
    }
}

for name, fl in CANDIDATES.items():
    F = sum(hops(p) * v for p, v in fl.items())

    print(f"\n  {name}")
    print(f"  εφικτή: {feasible(fl)}")
    print(f"  φορτία: {loads(fl)}")
    print(f"  F(2.1.1b) = {F}")


# Άσκηση 2.3

print("\nΆσκηση 2.3: ελάχιστη μέγιστη χρησιμοποίηση ζεύξης")

st, r, fl = link_path(DEMANDS, minmax=True)

show(
    "min r, φορτίο(e) <= r * c(e)",
    st, r, fl
)

print(
    "  χρησιμοποιήσεις:",
    {
        e: round(load / g[e[0]][e[1]]["capacity"], 3)
        for e, load in loads(fl).items()
    }
)

direct_flows = link_path(DEMANDS, hops)[2]

print(
    "  όλα απευθείας:",
    {
        e: round(load / g[e[0]][e[1]]["capacity"], 3)
        for e, load in loads(direct_flows).items()
    }
)