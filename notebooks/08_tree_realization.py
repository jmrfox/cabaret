# %% [markdown]
# # 08 · Tree realization, step by step
#
# How cabaret turns a 3D spine into a small resistor tree (plan 005). Each
# step is shown on toy shapes whose answer is known, then on TS1.
#
# A spine is electrically small: inside it, the membrane leak is tiny
# compared with the resistance of the cytoplasm. So what a simulator sees at
# the **ports** (the neck and the synapses) is set mostly by the resistances
# between them. If those resistances add up along paths, as they do in a
# tree, a tree with one leaf per port reproduces them exactly. The steps:
#
# 1. **Distances:** the resistance between every pair of ports, from the FEM;
# 2. **Topology:** which ports branch off together, by neighbor-joining;
# 3. **Branch resistances:** the best non-negative fit to all distances;
# 4. **Membrane:** each patch of membrane goes to the port it behaves like;
# 5. **Check:** the small network against the FEM.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import cabaret as cb
from cabaret import graft, ports, reduce, shapes, toric, viz

pv.set_jupyter_backend("static")
viz.use_style()

MEMBRANE = cb.Passive(r_L=100.0, c_m=1.0, g_pas=2.63e-4)  # as in notebooks 02–04
CACHE = Path("../data/cache")  # meshes are cached here (about 30 s each the first time)
SCALE = 0.00503  # µm per pixel of the TS1 data

# %% [markdown]
# **The pipeline at a glance.** Each box is one step, with its method or
# size underneath.

# %%
steps = [
    ("FEM network", "~10⁴ nodes"),
    ("port distances", "P × P"),
    ("topology", "neighbor-joining"),
    ("resistances", "NNLS"),
    ("membrane", "fingerprints"),
    ("reduced network", "~2P nodes"),
]
fig, ax = plt.subplots(figsize=(12.5, 1.6))
for k, (title, sub) in enumerate(steps):
    x = 1.9 * k
    ax.add_patch(
        FancyBboxPatch(
            (x, 0),
            1.5,
            1,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            fc="#f0efec",
            ec="#c3c2b7",
            lw=1,
        )
    )
    ax.text(x + 0.75, 0.62, title, ha="center", va="center", fontsize=9.5)
    ax.text(
        x + 0.75, 0.3, sub, ha="center", va="center", fontsize=8, color=viz.INK["muted"]
    )
    if k:
        ax.add_patch(
            FancyArrowPatch(
                (x - 0.38, 0.5),
                (x - 0.02, 0.5),
                arrowstyle="-|>",
                mutation_scale=12,
                color=viz.INK["secondary"],
            )
        )
ax.set_xlim(-0.1, 1.9 * len(steps) - 0.3)
ax.set_ylim(-0.1, 1.1)
ax.axis("off")
plt.show()

# %% [markdown]
# ## 1. Three toy shapes
#
# Spine-sized shapes (`cabaret.shapes`), each with a neck (black, the flat
# base of the stem, tied into one electrode) and round heads carrying one
# synapse patch each:
# - **branched:** tubes that branch twice. No loops, so its distances
#   should form an exact tree;
# - **ring:** four heads on a loop. Current between two heads can go either
#   way round, which no tree can copy;
# - **two lobes:** two rings on one stem, a cartoon of TS1.

# %%
toys = {
    "branched": shapes.branched(),
    "ring": shapes.ring(),
    "two lobes": shapes.two_lobes(),
}
refs = {name: s.reference(cache_dir=CACHE) for name, s in toys.items()}
head_names = {
    "branched": ["A", "B1", "B2", "B3"],
    "ring": ["H1", "H2", "H3", "H4"],
    "two lobes": ["L1", "L2", "L3", "R1", "R2", "R3"],
}
names = {k: ["neck", *v] for k, v in head_names.items()}
port_colors = {
    k: [viz.INK["primary"], *viz.PALETTE[: len(v)]] for k, v in head_names.items()
}


def port_positions(ref: cb.ReferenceModel) -> np.ndarray:
    """Neck contact centroid, then the head site points (µm)."""
    neck = ref.tets.points[ref.attachment_contacts[0]].mean(axis=0)
    return np.vstack([neck, ref.sites.table[["x", "y", "z"]].to_numpy()])


xyz = {k: port_positions(r) for k, r in refs.items()}
for k, r in refs.items():
    print(f"{k:9s}: {len(r.tets.points):5d} FEM nodes, {len(r.sites)} heads")

pl = pv.Plotter(shape=(1, 3), window_size=(1200, 420))
for col, (k, r) in enumerate(refs.items()):
    pl.subplot(0, col)
    pl.add_text(k, font_size=11, color=viz.INK["primary"])
    viz.plot_surface(r.tets, opacity=0.35, plotter=pl)
    for p, c in zip(xyz[k], port_colors[k], strict=True):
        pl.add_mesh(pv.Sphere(radius=0.07, center=p), color=c)
    pl.view_xz()
pl.show()

# %% [markdown]
# ## 2. Distances between ports
#
# The **resistance distance** between two ports is the resistance between
# their patches with the membrane removed: inject a current at one, take it
# out at the other, divide the voltage difference by the current. It obeys
# the triangle inequality, so it behaves like a distance.
#
# **What to look for:** in a tree, distances add along paths. B1, B2 and B3
# share the route from the neck to junction B, so their distances to the
# neck differ only by their own arms.

# %%
dist = {}
for k, r in refs.items():
    neck = r.attachment_ports[0]
    dist[k] = ports.ResistanceMetric(r.network, MEMBRANE, ground=neck).distances(
        r.sites.patches
    )

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, k in zip(axs, ["branched", "ring"], strict=True):
    viz.plot_matrix(dist[k] / 1e6, names[k], ax=ax, fmt="{:.0f}", colorbar="MΩ")
    ax.set_title(f"{k}: resistance distance")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Topology by neighbor-joining
#
# Neighbor-joining (Saitou & Nei 1987, the standard way to build
# phylogenetic trees from distances) repeatedly joins the two clusters that
# minimize
#
# $$Q_{ij} = (n-2)\,d_{ij} - \textstyle\sum_k d_{ik} - \sum_k d_{jk},$$
#
# which picks pairs that are close to each other *and* far from everything
# else. The joined pair becomes one cluster, with distance
# $(d_{ik} + d_{jk} - d_{ij})/2$ to every other. The panels show Q at the
# first three steps on the two-lobe toy, with the chosen pair outlined.
# (With four clusters left, Q ties in pairs and the last joins are forced.)
#
# **What to look for:** the right ring's heads join among themselves first,
# then the neck joins that group. What is left is the left ring: the two
# lobes only meet at the neck.

# %%
steps_nj = reduce.join_steps(dist["two lobes"], names["two lobes"])[:3]
fig, axs = plt.subplots(1, len(steps_nj), figsize=(4.6 * len(steps_nj), 4.6))
for k, (ax, s) in enumerate(zip(np.atleast_1d(axs), steps_nj, strict=True)):
    viz.plot_matrix(
        s.q / 1e6, s.labels, ax=ax, fmt="{:.0f}", highlight=s.pair, cmap="Blues_r"
    )
    a, b = (s.labels[i] for i in s.pair)
    ax.set_title(f"step {k + 1}: join {a} + {b}", fontsize=10)
fig.suptitle("Q (MΩ); lowest = joined", color=viz.INK["secondary"])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Branch resistances by non-negative least squares
#
# The topology fixes which branches lie on the path between each pair of
# ports. Every port-pair distance is then a sum of branch resistances:
# $d = A\,r$, where row $(i, j)$ of $A$ marks the branches on that path
# (left). `fit_tree` solves for $r \ge 0$ by NNLS (`scipy.optimize.nnls`),
# since a negative resistor is unphysical.
#
# **Right:** the fitted tree's distances against the FEM's, for all three
# toys. On a tree metric they fall on the line.

# %%
trees = {k: reduce.fit_tree(d) for k, d in dist.items()}

t = trees["branched"]
g = t.graph()
pairs = [
    (i, j) for i in range(len(t.port_node)) for j in range(i + 1, len(t.port_node))
]
edge_index = {frozenset(map(int, e)): n for n, e in enumerate(t.edges)}
incidence = np.zeros((len(pairs), len(t.edges)))
for row, (i, j) in enumerate(pairs):
    path = nx.shortest_path(g, int(t.port_node[i]), int(t.port_node[j]))
    for a, b in zip(path[:-1], path[1:], strict=True):
        incidence[row, edge_index[frozenset((a, b))]] = 1

fig, axs = plt.subplots(
    1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1, 1]}
)
ax = axs[0]
ax.imshow(incidence, cmap=ListedColormap(["#f0efec", viz.PALETTE[0]]), aspect="auto")
ax.set_yticks(
    range(len(pairs)),
    [f"{names['branched'][i]}–{names['branched'][j]}" for i, j in pairs],
    fontsize=7,
)
ax.set_xticks(range(len(t.edges)), [f"r{n}" for n in range(len(t.edges))], fontsize=7)
ax.set_title("branched: A (paths × branches)")
ax.tick_params(length=0)
for ax, (k, tr) in zip(axs[1:], trees.items(), strict=True):
    iu = np.triu_indices(len(dist[k]), 1)
    fem, fit = dist[k][iu] / 1e6, tr.distances()[iu] / 1e6
    lim = [0, 1.05 * max(fem.max(), fit.max())]
    ax.plot(lim, lim, color=viz.GRID, lw=1, zorder=0)
    ax.plot(fem, fit, "o", color=viz.PALETTE[0], ms=6, mec="#fcfcfb", mew=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("FEM distance (MΩ)")
    ax.set_ylabel("tree distance (MΩ)")
    ax.set_title(f"{k}: fit error {100 * tr.fit_error:.2f}%")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. The tree inside the shape
#
# Left: each tree drawn radially, with the neck at the centre and every
# node's distance from it equal to its resistance from the neck. Right: the
# same tree inside its shape. Ports sit at their patches, and each branch
# point is placed between its neighbours, closer to those it is joined to by
# small resistances (`viz.tree_layout_3d`).
#
# **What to look for:** on the branched toy the branch points land on the
# real junctions. On the ring, the tree has to invent a hub inside the hole.

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
for ax, (k, tr) in zip(axs, trees.items(), strict=True):
    viz.plot_port_tree(tr, names[k], colors=[-1, *range(len(head_names[k]))], ax=ax)
    ax.set_title(k)
plt.tight_layout()
plt.show()

pl = pv.Plotter(shape=(1, 3), window_size=(1200, 420))
for col, (k, tr) in enumerate(trees.items()):
    pl.subplot(0, col)
    pl.add_text(k, font_size=11, color=viz.INK["primary"])
    viz.plot_tree_3d(
        refs[k].tets,
        tr,
        viz.tree_layout_3d(tr, xyz[k]),
        port_colors[k],
        radius=0.07,
        plotter=pl,
    )
    pl.view_xz()
pl.show()

# %% [markdown]
# ## 6. Putting the membrane on the tree
#
# The tree fixes resistances; each node also needs membrane (capacitance and
# leak). With the neck held at rest, inject a current at each head in turn
# and record the voltage at every membrane vertex. A vertex's **fingerprint**
# is its list of voltages, one per injection. Each head's own fingerprint is
# its row of the port matrix, and the neck's is all zeros. Every vertex goes
# to the port with the nearest fingerprint (`reduce.assign_membrane`).
#
# **Top:** the fingerprints of each lobe of the two-lobe toy, using that
# lobe's three injections and projected onto their two main directions. Each
# small dot is a membrane vertex, coloured by the port it was given to; the
# large labelled dots are the ports. **Below:** the result on the surface
# (grey = the neck contact, which has no membrane).

# %%
k = "two lobes"
r = refs[k]
neck = r.attachment_ports[0]
v, finger = reduce.membrane_fingerprints(
    r.network, MEMBRANE, r.sites.patches, ground=neck
)
owner = reduce.assign_membrane(r.network, MEMBRANE, r.sites.patches, ground=neck)
has_membrane = owner >= 0
cols = np.array(port_colors[k])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (title, heads) in zip(
    axs, {"left lobe": [0, 1, 2], "right lobe": [3, 4, 5]}.items(), strict=True
):
    here = [0, *(h + 1 for h in heads)]  # the neck and this lobe's heads
    sel = has_membrane & np.isin(owner, here)
    sub = v[:, heads]  # responses to this lobe's three injections
    _, _, basis = np.linalg.svd(sub[sel], full_matrices=False)  # uncentred: neck at 0
    pts = sub[sel] @ basis[:2].T / 1e6
    fp = finger[np.ix_(here, heads)] @ basis[:2].T / 1e6
    ax.scatter(pts[:, 0], pts[:, 1], s=5, c=cols[owner[sel]], alpha=0.5, lw=0)
    ax.scatter(fp[:, 0], fp[:, 1], s=130, c=cols[here], ec="#fcfcfb", lw=2, zorder=3)
    for (x, y), i in zip(fp, here, strict=True):
        ax.annotate(names[k][i], (x, y), xytext=(7, 5), textcoords="offset points")
    ax.set_xlabel("fingerprint direction 1 (MΩ)")
    ax.set_ylabel("fingerprint direction 2 (MΩ)")
    ax.set_title(f"membrane fingerprints, {title}")
plt.tight_layout()
plt.show()

surface_colors = ListedColormap(["#c3c2b7", *port_colors[k]])
n_mesh = len(r.tets.points)
pl = viz.plot_surface(
    r.tets, owner[:n_mesh] + 1.0, name="port", cmap=surface_colors, categories=True
)
pl.remove_scalar_bar()
pl.view_xz()
pl.show()

# %% [markdown]
# **Reading:** the neck's fingerprint is zero (it is held at rest) and each
# head sits at its own corner. Stem vertices lie on the line from the neck
# to the ring's junction, and ring vertices lie on the lines between
# neighbouring heads, since each is a mix of the two heads it sits between.
# Every vertex goes to the nearest corner. On the surface that splits each
# ring into arcs, one per head, with the stem going to the neck. Total
# membrane is conserved exactly.

# %% [markdown]
# ## 7. The reduced network against the FEM
#
# Tree plus membrane gives a small network (`reduce.tree_to_graph`). Its
# port matrix with the neck clamped, the spine's internal structure, is
# compared entry by entry with the FEM's.


# %%
def node_areas(ref: cb.ReferenceModel, tree: reduce.PortTree) -> np.ndarray:
    """Membrane per tree node from the fingerprint assignment (µm²)."""
    neck = ref.attachment_ports[0]
    own = reduce.assign_membrane(ref.network, MEMBRANE, ref.sites.patches, ground=neck)
    m = own >= 0
    per_port = np.bincount(
        own[m], weights=ref.network.area[m], minlength=len(tree.port_node)
    )
    area = np.zeros(tree.n_nodes)
    np.add.at(area, tree.port_node, per_port)
    return area


def clamped_matrices(ref: cb.ReferenceModel, tree: reduce.PortTree) -> tuple:
    """Neck-clamped DC port matrices of the FEM and of the tree (Ω)."""
    neck = ref.attachment_ports[0]
    z_fem = cb.port_impedance(ref.network, MEMBRANE, [neck, *ref.sites.patches], [0.0])
    graph = reduce.tree_to_graph(tree, MEMBRANE, node_areas(ref, tree))
    pp = [cb.point_port(graph, int(n)) for n in tree.port_node]
    z_tree = cb.port_impedance(graph, MEMBRANE, pp, [0.0])
    return ports.clamp_port(z_fem[0].real, 0), ports.clamp_port(z_tree[0].real, 0)


zc = {k: clamped_matrices(refs[k], trees[k]) for k in refs}
fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for ax, (k, (zf, zt)) in zip(axs[:3], zc.items(), strict=True):
    lim = [0, 1.08 * max(zf.max(), zt.max()) / 1e6]
    ax.plot(lim, lim, color=viz.GRID, lw=1, zorder=0)
    off = ~np.eye(len(zf), dtype=bool)
    ax.plot(
        zf[off] / 1e6,
        zt[off] / 1e6,
        "o",
        ms=5,
        color=viz.PALETTE[0],
        mec="#fcfcfb",
        label="transfer",
    )
    ax.plot(
        np.diag(zf) / 1e6,
        np.diag(zt) / 1e6,
        "s",
        ms=6,
        color=viz.PALETTE[1],
        mec="#fcfcfb",
        label="input",
    )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("FEM (MΩ)")
    ax.set_ylabel("tree (MΩ)")
    ax.set_title(f"{k}: error {100 * reduce.port_matrix_error(zt, zf):.2f}%")
    ax.legend(loc="upper left", fontsize=8)
zf, zt = zc["ring"]
viz.plot_matrix(
    100 * (zt / zf - 1),
    names["ring"][1:],
    ax=axs[3],
    cmap="RdBu_r",
    center=0.0,
    fmt="{:+.1f}",
    colorbar="%",
)
axs[3].set_title("ring: tree error per entry")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Reading:** on the branched toy the tree is almost exact. On the ring
# it is visibly off: a tree must route current between neighbouring heads
# through a hub, and over- or under-states how strongly they couple. That is
# the electrical cost of a loop, and the four-point condition (notebook 07)
# predicts it from the distances alone.

# %% [markdown]
# ## 8. Smaller trees by merging short branches
#
# Merging every branch below a threshold resistance into one node
# (`reduce.contract_tree`) gives smaller models: heads on a merged node
# share a compartment. Shown on the two-lobe toy: the full tree and two
# merge thresholds, then the error against size.

# %%
k = "two lobes"
tr = trees[k]
area = node_areas(refs[k], tr)
zf, _ = zc[k]
positive = tr.resistance[tr.resistance > 0]
sizes, errors, panels = [], [], []
for q in [0.0, 0.3, 0.5, 0.7, 0.85]:
    small = tr if q == 0 else reduce.contract_tree(tr, np.quantile(positive, q))
    small_area = np.zeros(small.n_nodes)
    np.add.at(small_area, small.port_node, area[tr.port_node])
    graph = reduce.tree_to_graph(small, MEMBRANE, small_area)
    pp = [cb.point_port(graph, int(n)) for n in small.port_node]
    zs = ports.clamp_port(cb.port_impedance(graph, MEMBRANE, pp, [0.0])[0].real, 0)
    sizes.append(small.n_nodes)
    errors.append(reduce.port_matrix_error(zs, zf))
    panels.append(small)

fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for ax, small, n, e in zip(axs[:3], panels[:3], sizes[:3], errors[:3], strict=True):
    viz.plot_port_tree(small, names[k], colors=[-1, *range(6)], ax=ax)
    ax.set_title(f"{n} compartments, error {100 * e:.1f}%")
axs[3].plot(sizes, 100 * np.array(errors), "o-", color=viz.PALETTE[0])
axs[3].set_xlabel("compartments")
axs[3].set_ylabel("neck-clamped error (%)")
axs[3].set_title("error against size")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. The same steps on TS1
#
# TS1 has 25 synapses and two lobes (notebook 02). Everything above, in one
# row: distances (ports ordered by lobe), the tree, its fit, and the
# reduced model against the FEM. Notebook 03 goes through TS1 in detail.

# %%
parts = graft.load_parts("../data/neuromesh/parts", scale=SCALE)
ts1 = toric.load_toric_spine("TS1", "../data", parts, scale=SCALE)
neck = ts1.attachment_ports[0]
d_ts1 = ports.ResistanceMetric(ts1.network, MEMBRANE, ground=neck).distances(
    ts1.sites.patches
)
tree_ts1 = reduce.fit_tree(d_ts1)
zf_ts1, zt_ts1 = clamped_matrices(ts1, tree_ts1)
lobe = ports.electrical_groups(zf_ts1, n_groups=2)  # zf is already neck-free
order = np.r_[0, 1 + np.argsort(lobe, kind="stable")]
ts1_names = ["neck"] + [f"AZ {i}" for i in range(len(ts1.sites))]

fig, axs = plt.subplots(
    1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1.1, 1.2, 1]}
)
viz.plot_matrix(
    d_ts1[np.ix_(order, order)] / 1e6,
    [ts1_names[i] for i in order],
    ax=axs[0],
    annotate=False,
    colorbar="MΩ",
)
axs[0].tick_params(labelsize=6)
axs[0].set_title("distances, ordered by lobe")
viz.plot_port_tree(tree_ts1, ts1_names, colors=[-1, *lobe], ax=axs[1])
axs[1].set_title(f"tree: {tree_ts1.n_nodes} nodes, fit {100 * tree_ts1.fit_error:.2f}%")
lim = [0.9 * zf_ts1.min() / 1e6, 1.1 * zf_ts1.max() / 1e6]
axs[2].plot(lim, lim, color=viz.GRID, lw=1, zorder=0)
off = ~np.eye(len(zf_ts1), dtype=bool)
axs[2].plot(
    zf_ts1[off] / 1e6,
    zt_ts1[off] / 1e6,
    "o",
    ms=3,
    color=viz.PALETTE[0],
    alpha=0.6,
    label="transfer",
)
axs[2].plot(
    np.diag(zf_ts1) / 1e6,
    np.diag(zt_ts1) / 1e6,
    "s",
    ms=5,
    color=viz.PALETTE[1],
    mec="#fcfcfb",
    label="input",
)
ticks = [0.2, 0.5, 1, 2, 5, 10, 20]  # log axes: entries span two decades
for set_scale, set_ticks in [
    (axs[2].set_xscale, axs[2].set_xticks),
    (axs[2].set_yscale, axs[2].set_yticks),
]:
    set_scale("log")
    set_ticks(ticks, [f"{t:g}" for t in ticks], minor=False)
    set_ticks([], minor=True)
axs[2].set_xlabel("FEM (MΩ)")
axs[2].set_ylabel("tree (MΩ)")
axs[2].set_title(
    f"reduced vs FEM: {100 * reduce.port_matrix_error(zt_ts1, zf_ts1):.2f}%"
)
axs[2].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
#
# - Tree realization needs only the **port distances**: neighbor-joining
#   gives the branching, NNLS the branch resistances, and electrical
#   fingerprints put the membrane on the nodes.
# - When the shape has no loops, the tree is **essentially exact**
#   (branched toy). A loop between ports costs accuracy that no tree can
#   recover (ring toy); TS1's loops cost about 3% on the neck-clamped matrix.
# - Merging short branches shrinks the model but quickly costs accuracy.
#   Notebook 04 shows how fitting recovers much of it.
