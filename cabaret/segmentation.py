"""Parts of a segmented whole-cell surface, and components built from them.

A segmentation (e.g. from neuromesh-cgal) labels every face of a cell's
closed surface with a **part**. This module turns it into what the
whole-cell model needs:

- the **part graph**: one node per part, one edge per **interface**, a loop
  of mesh edges where two parts meet. Two parts can share several
  interfaces (a spine with two necks on the same dendrite);
- a **kind** per part (soma, dendrite, spine, axon) from a thickness
  measure (the shape diameter function, SDF) and connectivity. Connected
  thin parts form one **unit**, usually one spine;
- a **partition**: a grouping of parts into connected **components**, each
  of which is reduced on its own;
- a closed **component surface**: the component's faces with each open
  interface loop capped. The caps are where the component's attachments go
  (see :func:`cap_attachments` and :func:`cabaret.build_reference`).

Two inputs are supported:

- a neuromesh-cgal segmentation (:func:`load_segmentation`): one mesh with
  per-face labels and SDF. Interfaces are found from the labels, so any
  grouping can be capped, not only the cuts the segmenter made;
- a Python neuromesh run (:func:`cabaret.neuromesh.load_neuromesh`): closed
  parts with flat caps and junction records (attachments form a tree rooted
  at the soma, contacts are extra edges). :func:`part_graph` and
  :func:`component_surface` accept it in place of a :class:`Segmentation`.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray

from cabaret.tet import TetMesh

if TYPE_CHECKING:
    from cabaret.neuromesh import NeuromeshParts

KINDS = ("soma", "dendrite", "spine", "axon")


@dataclass
class Segmentation:
    """A closed cell surface with a part label and an SDF value per face.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Closed surface, in µm.
    labels : (F,) ndarray of int
        Part of each face, 0 … P−1.
    sdf : (F,) ndarray of float
        Shape diameter function per face, normalized to [0, 1] by the
        segmenter (a relative thickness).
    params : dict
        Segmenter settings read from its log (e.g. ``soma_id``).
    source : pathlib.Path or None
        Folder the segmentation was read from.
    """

    mesh: trimesh.Trimesh
    labels: NDArray[np.int64]
    sdf: NDArray[np.float64]
    params: dict = field(default_factory=dict)
    source: Path | None = None

    @property
    def n_parts(self) -> int:
        """Number of parts."""
        return int(self.labels.max()) + 1


def _read_face_values(path: Path, dtype: type) -> NDArray:
    lines = path.read_text().splitlines()
    n = int(lines[1].split()[1])
    values = np.array(lines[2 : 2 + n], dtype=dtype)
    if values.size != n:
        raise ValueError(f"{path.name}: expected {n} values, found {values.size}")
    return values


def _read_log(path: Path) -> dict:
    params: dict = {}
    for line in path.read_text().splitlines()[1:]:
        if not line.strip():
            break
        key, value = line.split(maxsplit=1)
        try:
            params[key] = int(value)
        except ValueError:
            try:
                params[key] = float(value)
            except ValueError:
                params[key] = value
    return params


def load_segmentation(directory: Path, scale: float = 1.0) -> Segmentation:
    """Read a neuromesh-cgal segmentation.

    Parameters
    ----------
    directory : pathlib.Path
        Folder with ``*_segmented.obj``, ``*_segmented.seg`` (part per
        face), ``*.sdf`` (SDF per face) and optionally
        ``*_segmented_merge_log.txt`` (settings, including ``soma_id``).
    scale : float
        Factor converting file units to µm (0.00503 for the owl data).

    Returns
    -------
    Segmentation

    Raises
    ------
    ValueError
        If the label or SDF count doesn't match the face count.
    """
    directory = Path(directory)
    (obj,) = directory.glob("*_segmented.obj")
    (seg,) = directory.glob("*_segmented.seg")
    (sdf,) = directory.glob("*.sdf")
    mesh = trimesh.load(obj, force="mesh", process=False)
    if scale != 1.0:
        mesh.apply_scale(scale)
    labels = _read_face_values(seg, int)
    values = _read_face_values(sdf, float)
    if labels.size != len(mesh.faces) or values.size != len(mesh.faces):
        raise ValueError("label and SDF counts must match the number of faces")
    logs = list(directory.glob("*_merge_log.txt"))
    params = _read_log(logs[0]) if logs else {}
    return Segmentation(mesh, labels, values, params, directory)


def _oriented(faces: NDArray[np.int64], f: NDArray, e: NDArray) -> NDArray[np.int64]:
    """Edges ``e`` (E, 2) directed as they run in faces ``f`` (E,)."""
    tri = faces[f]
    nxt = np.roll(tri, -1, axis=1)
    forward = np.any((tri == e[:, :1]) & (nxt == e[:, 1:]), axis=1)
    return np.where(forward[:, None], e, e[:, ::-1])


def _loops(directed: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Split directed boundary edges (E, 2) into closed or open vertex chains.

    Each edge is used once. Where several edges leave one vertex (a pinch),
    the walk takes any unused one, so pinched loops come out as separate
    simple loops.
    """
    out: dict[int, list[int]] = {}
    for u, w in directed.tolist():
        out.setdefault(u, []).append(w)
    starts = set(directed[:, 0].tolist()) - set(directed[:, 1].tolist())
    chains = []
    # Open chains (three parts meeting) start where no edge arrives.
    for s in list(starts) + list(out):
        while out.get(s):
            chain, v = [s], s
            while out.get(v):
                v = out[v].pop()
                if v == s:
                    break
                chain.append(v)
            chains.append(np.array(chain, dtype=np.int64))
    return chains


def _vector_area(points: NDArray[np.float64], closed: bool) -> NDArray[np.float64]:
    nxt = np.roll(points, -1, axis=0) if closed else points[1:]
    cur = points if closed else points[:-1]
    return 0.5 * np.cross(cur, nxt).sum(axis=0)


def part_graph(seg: "Segmentation | NeuromeshParts") -> nx.MultiGraph:
    """Graph of parts and the interfaces between them.

    Parameters
    ----------
    seg : Segmentation or cabaret.neuromesh.NeuromeshParts
        For a neuromesh run, the graph is built from its junction records
        instead (see Returns).

    Returns
    -------
    networkx.MultiGraph
        Node per part, with ``area`` (membrane, µm²), ``n_faces``, ``sdf``
        (median SDF) and ``centroid`` ((3,) µm). Edge per interface loop,
        with ``vertices`` (loop vertex indices of ``seg.mesh``), ``closed``
        (False if the interface ends where a third part meets),
        ``centroid`` ((3,) µm), ``normal`` (unit vector from the lower to
        the higher part number) and ``area`` (µm², the area of a flat cap
        spanning the loop). Graph attributes: ``soma`` (the segmenter's
        ``soma_id``, or None) and ``n_loops``.

        For a :class:`~cabaret.neuromesh.NeuromeshParts` run: nodes have
        ``area`` (membrane only; neuromesh's ``parts.json`` area includes
        the caps), ``n_faces`` (membrane faces), ``sdf`` (neuromesh's mean
        SDF), ``centroid``, ``volume`` (µm³), ``kind`` (neuromesh's label),
        ``unit`` (spine number, −1 otherwise; each neuromesh spine is one
        part), ``section`` and ``has_points``. There is one edge per
        junction, keyed by junction id, with ``junction``, ``kind``
        (``"attachment"`` or ``"contact"``), ``parent``, ``child``,
        ``closed`` (always True), ``centroid``, ``normal`` (unit, from
        **parent into child**), ``area``, ``equivalent_radius``,
        ``perimeter`` and ``mode``; no ``vertices``. ``soma`` is the root of
        the attachment tree (see :func:`cabaret.neuromesh.attachment_tree`).
    """
    if not isinstance(seg, Segmentation):
        from cabaret.neuromesh import _part_graph

        return _part_graph(seg)
    mesh, labels = seg.mesh, seg.labels
    faces = np.asarray(mesh.faces)
    face_area = mesh.area_faces
    centers = mesh.triangles_center
    g = nx.MultiGraph(soma=seg.params.get("soma_id"))
    for p in range(seg.n_parts):
        m = labels == p
        a = face_area[m]
        g.add_node(
            p,
            area=float(a.sum()),
            n_faces=int(m.sum()),
            sdf=float(np.median(seg.sdf[m])) if m.any() else 0.0,
            centroid=(centers[m] * a[:, None]).sum(axis=0) / max(a.sum(), 1e-300),
        )
    fa = mesh.face_adjacency
    la, lb = labels[fa[:, 0]], labels[fa[:, 1]]
    cut = la != lb
    lo_side = np.where(la[cut] < lb[cut], fa[cut, 0], fa[cut, 1])
    hi_label = np.maximum(la[cut], lb[cut])
    directed = _oriented(faces, lo_side, mesh.face_adjacency_edges[cut])
    pair = np.c_[labels[lo_side], hi_label]
    n_loops = 0
    for a, b in np.unique(pair, axis=0):
        sel = np.all(pair == (a, b), axis=1)
        for chain in _loops(directed[sel]):
            pts = mesh.vertices[chain]
            closed = bool(np.isin(chain[0], directed[sel][:, 1]))
            # Edges run as in part a's faces, so the right-hand normal points
            # into a; flip it to point from a into b.
            va = -_vector_area(pts, closed)
            area = float(np.linalg.norm(va))
            g.add_edge(
                int(a),
                int(b),
                vertices=chain,
                closed=closed,
                centroid=pts.mean(axis=0),
                normal=va / area if area > 0 else np.zeros(3),
                area=area,
            )
            n_loops += 1
    g.graph["n_loops"] = n_loops
    return g


def label_parts(
    graph: nx.MultiGraph,
    soma: int | None = None,
    thick_sdf: float = 0.1,
    soma_piece_area: float = 10.0,
    axon: ArrayLike = (),
) -> nx.MultiGraph:
    """Give each part a kind and group thin parts into units.

    Rules, in order:
    1. ``soma`` is the soma; parts in ``axon`` are the axon;
    2. a thick part (median SDF above ``thick_sdf``) is a soma piece if it
       touches the soma and is smaller than ``soma_piece_area``, otherwise a
       dendrite;
    3. every other part is thin. Connected thin parts form a **unit**, and
       units are spines.

    The rules are heuristics for spiny cells; check the result (e.g. against
    separately traced spines) before relying on it.

    Parameters
    ----------
    graph : networkx.MultiGraph
        From :func:`part_graph`.
    soma : int, optional
        Soma part. Defaults to the graph's ``soma`` attribute.
    thick_sdf : float
        Median SDF above which a part counts as thick (SDF is normalized by
        the segmenter, so this is relative to the cell's thickest part).
    soma_piece_area : float, in µm²
    axon : array_like of int
        Parts chosen as the axon (see :func:`axon_candidates`).

    Returns
    -------
    networkx.MultiGraph
        A copy with node attributes ``kind`` (one of :data:`KINDS`) and
        ``unit`` (unit number for spine parts, −1 otherwise).

    Raises
    ------
    ValueError
        If no soma is given or known.
    """
    soma = graph.graph.get("soma") if soma is None else soma
    if soma is None:
        raise ValueError("no soma part given")
    g = graph.copy()
    axon = {int(p) for p in np.atleast_1d(axon)}
    for p, d in g.nodes(data=True):
        if p == soma:
            kind = "soma"
        elif p in axon:
            kind = "axon"
        elif d["sdf"] > thick_sdf:
            small = d["area"] < soma_piece_area
            kind = "soma" if small and g.has_edge(p, soma) else "dendrite"
        else:
            kind = "spine"
        d["kind"], d["unit"] = kind, -1
    thin = g.subgraph(p for p, d in g.nodes(data=True) if d["kind"] == "spine")
    units = sorted(nx.connected_components(thin), key=min)
    for u, parts in enumerate(units):
        for p in parts:
            g.nodes[p]["unit"] = u
    return g


@dataclass
class AxonCandidate:
    """A primary process (thick parts reaching the soma) as a possible axon.

    Parameters
    ----------
    parts : list of int
        The process's thick parts.
    area : float, in µm²
        Membrane area of those parts (spines not included).
    length : float, in µm
        Extent along its main axis.
    sdf : float
        Median SDF of its faces.
    n_spines : int
        Spine units attached to it.
    spine_density : float, per 100 µm²
        ``n_spines`` per 100 µm² of ``area``.
    """

    parts: list[int]
    area: float
    length: float
    sdf: float
    n_spines: int
    spine_density: float


def axon_candidates(seg: Segmentation, labelled: nx.MultiGraph) -> list[AxonCandidate]:
    """Primary processes, fewest spines per membrane area first.

    An axon carries few or no spines, while the dendrites of a spiny cell
    carry many, so spine density is the ranking. A primary process is a
    connected group of dendrite parts with the soma removed. This is a
    shortlist for a person to check, not a classifier; in the owl cell, thin
    spine-free processes turned out to be spines, so thin units are not
    candidates.

    Parameters
    ----------
    seg : Segmentation
    labelled : networkx.MultiGraph
        From :func:`label_parts`.

    Returns
    -------
    list of AxonCandidate
        Lowest spine density first.
    """
    kinds = nx.get_node_attributes(labelled, "kind")
    units = nx.get_node_attributes(labelled, "unit")
    thick = labelled.subgraph(p for p, k in kinds.items() if k in ("dendrite", "axon"))
    out = []
    for group in nx.connected_components(thick):
        parts = sorted(group)
        m = np.isin(seg.labels, parts)
        centers = seg.mesh.triangles_center[m]
        centered = centers - centers.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        spines = {units[q] for p in parts for q in labelled[p] if kinds[q] == "spine"}
        area = float(seg.mesh.area_faces[m].sum())
        out.append(
            AxonCandidate(
                parts=parts,
                area=area,
                length=float(np.ptp(centered @ vt[0])),
                sdf=float(np.median(seg.sdf[m])),
                n_spines=len(spines),
                spine_density=100.0 * len(spines) / area,
            )
        )
    return sorted(out, key=lambda c: c.spine_density)


@dataclass
class Partition:
    """Parts grouped into connected components.

    Parameters
    ----------
    component : (P,) ndarray of int
        Component of each part, 0 … C−1.
    recipe : dict
        How it was made (function name and arguments), saved with outputs.
    """

    component: NDArray[np.int64]
    recipe: dict = field(default_factory=dict)

    @property
    def n_components(self) -> int:
        """Number of components."""
        return int(self.component.max()) + 1

    def parts(self, c: int) -> NDArray[np.int64]:
        """Parts of component ``c``."""
        return np.flatnonzero(self.component == c)


def _relabel(groups: NDArray[np.int64]) -> NDArray[np.int64]:
    _, first = np.unique(groups, return_index=True)
    order = np.argsort(np.argsort(first))
    return order[np.unique(groups, return_inverse=True)[1]]


def links(graph: nx.MultiGraph) -> nx.MultiGraph:
    """Return the graph of edges that may hold a component together.

    For a neuromesh part graph (``graph.graph["source"] == "neuromesh"``)
    these are the attachments only: a contact never joins two parts into one
    component. Each component is then a connected piece of the attachment
    tree, entered by exactly one attachment (none for the soma's), so it has
    one parent and one root cap, and the component-level model stays a tree
    with contacts as extra cycle-break edges (decisions.md, 2026-12-18). For
    other part graphs every interface counts.

    Parameters
    ----------
    graph : networkx.MultiGraph
        A part graph.

    Returns
    -------
    networkx.MultiGraph
        ``graph`` itself, or a copy holding all its nodes and only its
        attachment edges.
    """
    if graph.graph.get("source") != "neuromesh":
        return graph
    h = nx.MultiGraph(**graph.graph)
    h.add_nodes_from(graph.nodes(data=True))
    h.add_edges_from(
        (a, b, k, d)
        for a, b, k, d in graph.edges(keys=True, data=True)
        if d.get("kind") == "attachment"
    )
    return h


def check_partition(graph: nx.MultiGraph, partition: Partition) -> None:
    """Raise ``ValueError`` if a component is not connected in ``graph``.

    Connected means through :func:`links`: for a neuromesh part graph,
    through attachments only.
    """
    g = links(graph)
    for c in range(partition.n_components):
        parts = partition.parts(c).tolist()
        if not parts or not nx.is_connected(g.subgraph(parts)):
            raise ValueError(f"component {c} is not connected: parts {parts}")


def per_part(graph: nx.MultiGraph) -> Partition:
    """One component per part."""
    return Partition(np.arange(graph.number_of_nodes()), {"name": "per_part"})


def per_unit(labelled: nx.MultiGraph) -> Partition:
    """Soma pieces merged into the soma, each spine unit and the axon whole.

    Dendrite parts stay separate.

    Parameters
    ----------
    labelled : networkx.MultiGraph
        From :func:`label_parts`.

    Returns
    -------
    Partition
    """
    key = []
    for p in range(labelled.number_of_nodes()):
        d = labelled.nodes[p]
        if d["kind"] == "spine":
            key.append(-3 - d["unit"])
        else:
            key.append({"soma": -1, "axon": -2}.get(d["kind"], p + 1))
    axon = sorted(p for p, d in labelled.nodes(data=True) if d["kind"] == "axon")
    part = Partition(_relabel(np.array(key)), {"name": "per_unit", "axon": axon})
    check_partition(labelled, part)
    return part


def merge_by_area(
    labelled: nx.MultiGraph,
    max_area: float,
    start: Partition | None = None,
    keep: tuple[str, ...] = ("soma", "axon"),
) -> Partition:
    """Merge adjacent components greedily up to a membrane-area budget.

    Repeatedly takes the smallest component that can still grow and merges
    it into its smallest neighbour, if their combined membrane stays within
    ``max_area``. Components containing a part of a kind in ``keep`` are
    never merged. Neighbours are taken through :func:`links`, so in a
    neuromesh part graph a contact never makes two components neighbours.

    Parameters
    ----------
    labelled : networkx.MultiGraph
        From :func:`label_parts`.
    max_area : float, in µm²
    start : Partition, optional
        Defaults to :func:`per_unit`.
    keep : tuple of str

    Returns
    -------
    Partition
    """
    part = per_unit(labelled) if start is None else start
    comp = part.component.copy()
    area = np.array([labelled.nodes[p]["area"] for p in range(len(comp))])
    kinds = [labelled.nodes[p]["kind"] for p in range(len(comp))]
    fixed = {comp[p] for p in range(len(comp)) if kinds[p] in keep}
    adjacent = links(labelled)
    while True:
        sizes = Counter()
        for p, c in enumerate(comp):
            sizes[c] += area[p]
        best = None
        for c in sorted(sizes, key=sizes.get):
            if c in fixed:
                continue
            nbrs = {
                comp[q]
                for p in np.flatnonzero(comp == c)
                for q in adjacent[p]
                if comp[q] != c and comp[q] not in fixed
            }
            fits = [n for n in nbrs if sizes[c] + sizes[n] <= max_area]
            if fits:
                best = (c, min(fits, key=sizes.get))
                break
        if best is None:
            break
        comp[comp == best[0]] = best[1]
    recipe = {
        "name": "merge_by_area",
        "max_area": max_area,
        "start": part.recipe,
        "keep": list(keep),
    }
    out = Partition(_relabel(comp), recipe)
    check_partition(labelled, out)
    return out


@dataclass
class ComponentSurface:
    """A component's closed surface with its interface caps.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Closed surface, in µm: the component's faces plus one fan cap per
        interface loop.
    caps : list of trimesh.Trimesh
        Each cap on its own, in µm.
    neighbors : list of int
        For each cap, the component on its other side.
    parts : (K,) ndarray of int
        The component's parts.
    cap_faces : list of (M,) ndarray of int
        For each cap, its faces in ``mesh`` (the electrode's surface).
    junctions : list of int
        For each cap, its neuromesh junction id (empty for a neuromesh-cgal
        segmentation, which has no junction records).
    root : int or None
        Index of the cap on the component's attachment toward the soma,
        where its tree model is rooted; None for the soma's component and
        for neuromesh-cgal segmentations.
    """

    mesh: trimesh.Trimesh
    caps: list[trimesh.Trimesh]
    neighbors: list[int]
    parts: NDArray[np.int64]
    cap_faces: list[NDArray[np.int64]] = field(default_factory=list)
    junctions: list[int] = field(default_factory=list)
    root: int | None = None


def component_surface(
    seg: "Segmentation | NeuromeshParts", partition: Partition, c: int
) -> ComponentSurface:
    """Close component ``c`` by capping each loop where it meets the cell.

    For a :class:`Segmentation`, each boundary loop is closed by a fan of
    triangles around the loop's centroid, oriented outward. The fan is flat
    only for flat loops; it is meant as input to a robust tetrahedralizer
    (fTetWild), not as a final surface.

    For a neuromesh run, the component's part meshes are joined: caps
    between two of its parts are dropped and the rest are welded where
    their vertices coincide (neuromesh writes shared caps exactly). The
    remaining neuromesh caps are the component's caps, so a single part's
    surface is its OBJ as written.

    Parameters
    ----------
    seg : Segmentation or cabaret.neuromesh.NeuromeshParts
    partition : Partition
    c : int

    Returns
    -------
    ComponentSurface
        Membrane faces first, then the caps.

    Raises
    ------
    ValueError
        For a neuromesh run, if more than one attachment enters the
        component (it is not one connected piece of the attachment tree,
        see :func:`links`), since its root cap would be ambiguous.
    """
    if not isinstance(seg, Segmentation):
        from cabaret.neuromesh import _component_surface

        return _component_surface(seg, partition, c)
    faces = np.asarray(seg.mesh.faces)
    comp_of_face = partition.component[seg.labels]
    own = np.flatnonzero(comp_of_face == c)
    sub = faces[own]
    # Directed edges of the component; a boundary edge has no reverse twin.
    e = np.c_[sub.ravel(), np.roll(sub, -1, axis=1).ravel()]
    key = e[:, 0] * len(seg.mesh.vertices) + e[:, 1]
    rkey = e[:, 1] * len(seg.mesh.vertices) + e[:, 0]
    boundary = e[~np.isin(key, rkey)]
    # Face across each boundary edge, for the neighbouring component.
    ea = seg.mesh.face_adjacency_edges
    fa = seg.mesh.face_adjacency
    ekey = np.minimum(ea[:, 0], ea[:, 1]) * len(seg.mesh.vertices) + np.maximum(
        ea[:, 0], ea[:, 1]
    )
    order = np.argsort(ekey)
    bkey = np.minimum(boundary[:, 0], boundary[:, 1]) * len(
        seg.mesh.vertices
    ) + np.maximum(boundary[:, 0], boundary[:, 1])
    hit = order[np.searchsorted(ekey[order], bkey)]
    pair = fa[hit]
    other = np.where(comp_of_face[pair[:, 0]] == c, pair[:, 1], pair[:, 0])
    across = {
        (int(u), int(w)): int(comp_of_face[f])
        for (u, w), f in zip(boundary, other, strict=True)
    }
    verts = list(seg.mesh.vertices)
    new_faces = [sub]
    caps, neighbors = [], []
    for chain in _loops(boundary):
        tip = len(verts)
        verts.append(seg.mesh.vertices[chain].mean(axis=0))
        rim = np.r_[chain, chain[:1]]
        # The component's faces run u→w along the rim, so the cap runs w→u.
        tri = np.c_[rim[1:], rim[:-1], np.full(len(chain), tip)]
        new_faces.append(tri)
        votes = Counter(
            across.get((int(u), int(w)), -1)
            for u, w in zip(rim[:-1], rim[1:], strict=True)
        )
        neighbors.append(votes.most_common(1)[0][0])
        caps.append(tri)
    verts = np.asarray(verts)
    mesh = trimesh.Trimesh(verts, np.vstack(new_faces), process=False)
    used = np.unique(mesh.faces)
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(used.size)
    mesh = trimesh.Trimesh(verts[used], remap[mesh.faces], process=False)
    cap_meshes = [trimesh.Trimesh(verts, t, process=False).copy() for t in caps]
    for cm in cap_meshes:
        cm.remove_unreferenced_vertices()
    ends = len(sub) + np.cumsum([0] + [len(t) for t in caps])
    cap_faces = [np.arange(a, b) for a, b in zip(ends[:-1], ends[1:], strict=True)]
    return ComponentSurface(
        mesh, cap_meshes, neighbors, partition.parts(c), cap_faces=cap_faces
    )


def cap_attachments(
    tets: TetMesh, surface: ComponentSurface, tolerance: float = 0.02
) -> list[NDArray[np.int64]]:
    """FEM nodes on each interface cap, one node set per cap.

    Use as the ``attachments`` callable of :func:`cabaret.build_reference`:
    ``lambda t: cap_attachments(t, surface)``. Each set is tied into one
    equipotential electrode, which assumes the cut is equipotential.

    Parameters
    ----------
    tets : TetMesh
        Tetrahedral mesh of the component surface, in µm.
    surface : ComponentSurface
    tolerance : float, in µm
        Distance from a cap within which a node counts (meshing moves the
        surface by up to the fTetWild envelope).

    Returns
    -------
    list of (K,) ndarray of int
        Node indices per cap, in the order of ``surface.caps``. A node close
        to two caps goes to the nearer one.
    """
    pts = tets.points
    dist = np.full((len(surface.caps), len(pts)), np.inf)
    for k, cap in enumerate(surface.caps):
        lo, hi = cap.bounds
        near = np.flatnonzero(
            np.all((pts > lo - tolerance) & (pts < hi + tolerance), axis=1)
        )
        if near.size:
            _, d, _ = trimesh.proximity.closest_point(cap, pts[near])
            dist[k, near] = d
    owner = dist.argmin(axis=0)
    close = dist.min(axis=0) <= tolerance
    return [np.flatnonzero(close & (owner == k)) for k in range(len(surface.caps))]


def component_graph(labelled: nx.MultiGraph, partition: Partition) -> nx.MultiGraph:
    """Graph of components, with one edge per interface between them.

    Parameters
    ----------
    labelled : networkx.MultiGraph
        A part graph (labelled or not).
    partition : Partition

    Returns
    -------
    networkx.MultiGraph
        Node per component, with ``parts``, ``area`` (µm²) and ``kinds``
        (Counter of part kinds, if labelled). Edges carry the interface
        attributes of :func:`part_graph` plus ``parts`` (the two parts).
    """
    comp = partition.component
    g = nx.MultiGraph(**labelled.graph)
    for c in range(partition.n_components):
        parts = partition.parts(c)
        g.add_node(
            c,
            parts=parts,
            area=float(sum(labelled.nodes[p]["area"] for p in parts)),
            kinds=Counter(labelled.nodes[p].get("kind") for p in parts),
        )
    for a, b, d in labelled.edges(data=True):
        if comp[a] != comp[b]:
            g.add_edge(int(comp[a]), int(comp[b]), parts=(a, b), **d)
    return g
