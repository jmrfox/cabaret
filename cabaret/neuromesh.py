"""Read the output of the Python neuromesh partitioner.

neuromesh (https://github.com/jmrfox/neuromesh) cuts a closed cell surface
into closed **parts** labelled soma, dendrite or spine, and writes one
folder per run:

- ``parts.json``: per part its id, label, annotated section, whether it
  holds annotated points, OBJ file, area, volume, mean SDF and its **caps**
  (for each junction the part touches, the range of the part's faces that
  form the flat lid on the cut);
- ``junctions.json``: one record per cut between two parts:
  ``parts = [parent, child]`` (the parent is nearer the soma), ``kind``
  (``"attachment"``: the child's one link toward the soma, so the
  attachments form a tree rooted at the soma; ``"contact"``: any other
  place two parts touch, an extra edge that closes a loop), the cap's
  area centroid ``point``, its unit ``normal`` from parent into child, its
  ``area``, ``equivalent_radius`` and ``perimeter``;
- ``parts/part_NNN_<label>.obj``: each part's closed surface, with its
  input-surface faces first and its caps after them;
- ``points.json`` (runs guided by labelled points only): where each point
  landed.

Everything neuromesh writes is in the input mesh's units. For the owl data
that is **pixels**, so :func:`load_neuromesh` takes the conversion to µm
as a required argument (0.00503 µm per pixel, see ``data/README.md``) and
converts every length, area and volume once, on reading.

The result plugs into the part-graph tools of :mod:`cabaret.segmentation`:
:func:`cabaret.segmentation.part_graph`,
:func:`cabaret.segmentation.component_surface` and
:func:`cabaret.segmentation.cap_attachments` accept it in place of a
:class:`~cabaret.segmentation.Segmentation`.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import trimesh
from numpy.typing import NDArray

LABELS = ("soma", "dendrite", "spine")
JUNCTION_KINDS = ("attachment", "contact")


@dataclass
class Junction:
    """One cut between two neuromesh parts, in µm.

    Parameters
    ----------
    id : int
        Junction id (as in ``junctions.json`` and the parts' caps).
    parent, child : int
        The two parts; the parent is nearer the soma.
    kind : str
        ``"attachment"`` (the child's link toward the soma) or ``"contact"``
        (an extra link that closes a loop).
    point : (3,) ndarray of float, in µm
        Area centroid of the cap.
    normal : (3,) ndarray of float
        Unit normal of the cap, from the parent into the child.
    area : float, in µm²
        Cap area.
    equivalent_radius : float, in µm
        ``sqrt(area / π)``.
    perimeter : float, in µm
        Length of the cap's boundary loop.
    mode : str
        ``"plane"`` (a flat cut) or ``"edge"`` (the cut follows mesh edges).
    planarity_rms : float, in µm
        RMS distance of the boundary loop from its best-fit plane.
    """

    id: int
    parent: int
    child: int
    kind: str
    point: NDArray[np.float64]
    normal: NDArray[np.float64]
    area: float
    equivalent_radius: float
    perimeter: float
    mode: str
    planarity_rms: float

    @property
    def parts(self) -> tuple[int, int]:
        """``(parent, child)``."""
        return self.parent, self.child


@dataclass
class NeuromeshPart:
    """One closed neuromesh part, in µm.

    Parameters
    ----------
    id : int
    label : str
        ``"soma"``, ``"dendrite"`` or ``"spine"``.
    mesh : trimesh.Trimesh
        Closed surface, in µm. Faces ``0 … surface_faces − 1`` are cell
        membrane; the caps follow.
    surface_faces : int
        Number of membrane faces.
    caps : dict of int to (int, int)
        Junction id → (first face, face count) of that junction's cap in
        ``mesh.faces``.
    area : float, in µm²
        Area of the closed surface, **caps included**, as in ``parts.json``.
        The membrane area is :attr:`membrane_area`.
    volume : float, in µm³
        Enclosed volume (caps included).
    mean_sdf : float
        Area-weighted mean shape diameter function (relative thickness,
        normalized to [0, 1] by neuromesh).
    section : str or None
        Annotated section (e.g. ``"spine TS28"``, ``"spine NP3"`` for a
        spine without points); None in runs without points.
    has_points : bool or None
        Whether the part holds an annotated point; None in runs without
        points.
    file : str
        OBJ path relative to the run folder.
    """

    id: int
    label: str
    mesh: trimesh.Trimesh
    surface_faces: int
    caps: dict[int, tuple[int, int]]
    area: float
    volume: float
    mean_sdf: float
    section: str | None = None
    has_points: bool | None = None
    file: str = ""

    def cap_faces(self, junction: int) -> NDArray[np.int64]:
        """Return the indices into ``mesh.faces`` of the cap on ``junction``."""
        start, count = self.caps[junction]
        return np.arange(start, start + count)

    def cap_mesh(self, junction: int) -> trimesh.Trimesh:
        """Return the cap on ``junction`` as its own mesh, in µm, facing outward."""
        return self.mesh.submesh([self.cap_faces(junction)], append=True)

    @property
    def membrane_area(self) -> float:
        """Membrane area, in µm²: the part's surface without its caps."""
        return float(self.mesh.area_faces[: self.surface_faces].sum())

    def membrane(self) -> trimesh.Trimesh:
        """Return the membrane faces only (the part without its caps), in µm."""
        return self.mesh.submesh([np.arange(self.surface_faces)], append=True)


@dataclass
class NeuromeshParts:
    """A neuromesh run: closed parts and the junctions between them, in µm.

    Parameters
    ----------
    parts : list of NeuromeshPart
        ``parts[i].id == i``.
    junctions : list of Junction
        ``junctions[j].id == j``.
    scale : float
        µm per file unit used when reading.
    input_volume : float, in µm³
        Volume of the partitioned input surface.
    points : list of dict or None
        ``points.json`` records, with ``position`` (µm), ``distance`` and
        ``distance_to_section`` (µm) converted, and ``distance_nm``
        recomputed from the converted ``distance`` (neuromesh writes it with
        its own pixel size); None if the run had no points.
    source : pathlib.Path or None
        Folder read.
    log : dict of str to str
        neuromesh's options from ``partition_log.txt`` (``option`` lines),
        as written: strings, with lengths in **file units**, not µm.
    """

    parts: list[NeuromeshPart]
    junctions: list[Junction]
    scale: float
    input_volume: float
    points: list[dict] | None = None
    source: Path | None = None
    log: dict = field(default_factory=dict)

    @property
    def n_parts(self) -> int:
        """Number of parts."""
        return len(self.parts)

    @property
    def soma(self) -> int:
        """The root part: the soma part that no attachment has as its child."""
        children = {j.child for j in self.junctions if j.kind == "attachment"}
        roots = [p.id for p in self.parts if p.id not in children]
        if len(roots) != 1:
            raise ValueError(f"expected one root part, found {roots}")
        return roots[0]


def _vector(values: list[float], scale: float = 1.0) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64) * scale


def load_neuromesh(directory: Path, *, scale: float) -> NeuromeshParts:
    """Read a neuromesh output folder and convert it to µm.

    Parameters
    ----------
    directory : pathlib.Path
        Folder written by ``neuromesh-partition`` (``parts.json``,
        ``junctions.json``, ``parts/``, optionally ``points.json``).
    scale : float
        µm per file unit. Required, so that pixels and µm are never mixed
        silently: 0.00503 for the owl data (5.03 nm SBEM pixels, see
        ``data/README.md``), 1.0 for meshes already in µm.

    Returns
    -------
    NeuromeshParts
        Meshes and every length scaled by ``scale``, areas by ``scale²``,
        volumes by ``scale³``.

    Raises
    ------
    ValueError
        If part or junction ids are not ``0 … n − 1`` in order, a label or
        kind is unknown, or a cap's face range lies outside its mesh.

    Examples
    --------
    >>> run = load_neuromesh(Path("out"), scale=0.00503)  # doctest: +SKIP
    >>> g = segmentation.part_graph(run)  # doctest: +SKIP
    """
    directory = Path(directory)
    if not scale > 0:
        raise ValueError(f"scale must be positive, got {scale}")
    meta = json.loads((directory / "parts.json").read_text())
    jmeta = json.loads((directory / "junctions.json").read_text())["junctions"]
    junctions = []
    for k, r in enumerate(jmeta):
        if r["id"] != k:
            raise ValueError(
                f"junction ids must be 0 … n−1 in order; got {r['id']} at {k}"
            )
        if r["kind"] not in JUNCTION_KINDS:
            raise ValueError(f"junction {k}: unknown kind {r['kind']!r}")
        parent, child = r["parts"]
        junctions.append(
            Junction(
                id=k,
                parent=int(parent),
                child=int(child),
                kind=r["kind"],
                point=_vector(r["point"], scale),
                normal=_vector(r["normal"]),
                area=float(r["area"]) * scale**2,
                equivalent_radius=float(r["equivalent_radius"]) * scale,
                perimeter=float(r["perimeter"]) * scale,
                mode=r.get("mode", ""),
                planarity_rms=float(r.get("planarity_rms", 0.0)) * scale,
            )
        )
    parts = []
    for k, r in enumerate(meta["parts"]):
        if r["id"] != k:
            raise ValueError(f"part ids must be 0 … n−1 in order; got {r['id']} at {k}")
        if r["label"] not in LABELS:
            raise ValueError(f"part {k}: unknown label {r['label']!r}")
        mesh = trimesh.load(directory / r["file"], force="mesh", process=False)
        mesh.apply_scale(scale)
        caps = {
            int(c["junction"]): (int(c["first_face"]), int(c["face_count"]))
            for c in r["caps"]
        }
        for j, (start, count) in caps.items():
            if start < int(r["faces"]) or start + count > len(mesh.faces):
                raise ValueError(f"part {k}: cap of junction {j} lies outside its caps")
            if j >= len(junctions) or k not in junctions[j].parts:
                raise ValueError(f"part {k}: cap names junction {j}, which is not its")
        parts.append(
            NeuromeshPart(
                id=k,
                label=r["label"],
                mesh=mesh,
                surface_faces=int(r["faces"]),
                caps=caps,
                area=float(r["area"]) * scale**2,
                volume=float(r["volume"]) * scale**3,
                mean_sdf=float(r["mean_sdf"]),
                section=r.get("section"),
                has_points=r.get("has_points"),
                file=r["file"],
            )
        )
    points = None
    pfile = directory / "points.json"
    if pfile.exists():
        points = json.loads(pfile.read_text())["points"]
        for p in points:
            p["position"] = _vector(p["position"], scale)
            for key in ("distance", "distance_to_section"):
                if p.get(key) is not None:
                    p[key] = float(p[key]) * scale
            if p.get("distance") is not None:
                p["distance_nm"] = 1000.0 * p["distance"]
    log = {}
    lfile = directory / "partition_log.txt"
    if lfile.exists():
        for line in lfile.read_text().splitlines():
            if line.startswith("option "):
                _, key, value = (line.split(maxsplit=2) + [""])[:3]
                log[key] = value
    return NeuromeshParts(
        parts=parts,
        junctions=junctions,
        scale=float(scale),
        input_volume=float(meta["input_volume"]) * scale**3,
        points=points,
        source=directory,
        log=log,
    )


def _part_graph(run: NeuromeshParts) -> nx.MultiGraph:
    """Part graph of a neuromesh run (see :func:`cabaret.segmentation.part_graph`)."""
    g = nx.MultiGraph(
        soma=run.soma, n_loops=len(run.junctions), source="neuromesh", scale=run.scale
    )
    unit = 0
    for p in run.parts:
        membrane = p.membrane()
        a = membrane.area_faces
        is_spine = p.label == "spine"
        g.add_node(
            p.id,
            area=p.membrane_area,
            n_faces=p.surface_faces,
            sdf=p.mean_sdf,
            centroid=(membrane.triangles_center * a[:, None]).sum(axis=0)
            / max(a.sum(), 1e-300),
            volume=p.volume,
            kind=p.label,
            unit=unit if is_spine else -1,
            section=p.section,
            has_points=p.has_points,
        )
        unit += is_spine
    for j in run.junctions:
        g.add_edge(
            j.parent,
            j.child,
            key=j.id,
            junction=j.id,
            kind=j.kind,
            parent=j.parent,
            child=j.child,
            closed=True,
            centroid=j.point,
            normal=j.normal,
            area=j.area,
            equivalent_radius=j.equivalent_radius,
            perimeter=j.perimeter,
            mode=j.mode,
        )
    return g


def _weld(vertices: NDArray[np.float64], faces: NDArray[np.int64]) -> trimesh.Trimesh:
    """Merge vertices with identical coordinates (neuromesh writes caps bit-exact)."""
    uniq, inverse = np.unique(vertices, axis=0, return_inverse=True)
    return trimesh.Trimesh(uniq, inverse.reshape(-1)[faces], process=False)


def _component_surface(run: NeuromeshParts, partition, c: int):
    """Close a component of a neuromesh run (see ``component_surface``)."""
    from cabaret.segmentation import ComponentSurface

    comp = partition.component
    own = partition.parts(c)
    inside = set(own.tolist())
    verts, faces, kinds = [], [], []  # kinds: −1 membrane, else junction id
    offset = 0
    for i in own:
        p = run.parts[i]
        keep = np.ones(len(p.mesh.faces), dtype=bool)
        tag = np.full(len(p.mesh.faces), -1)
        for j in p.caps:
            jj = run.junctions[j]
            idx = p.cap_faces(j)
            if jj.parent in inside and jj.child in inside:
                keep[idx] = False
            else:
                tag[idx] = j
        verts.append(np.asarray(p.mesh.vertices))
        faces.append(np.asarray(p.mesh.faces)[keep] + offset)
        kinds.append(tag[keep])
        offset += len(p.mesh.vertices)
    tag = np.concatenate(kinds)
    order = np.argsort(tag >= 0, kind="stable")  # membrane first, then caps
    mesh = _weld(np.vstack(verts), np.vstack(faces)[order])
    mesh.remove_unreferenced_vertices()
    tag = tag[order]
    junctions = sorted({int(t) for t in tag if t >= 0})
    cap_faces = [np.flatnonzero(tag == j) for j in junctions]
    caps = [mesh.submesh([f], append=True) for f in cap_faces]
    neighbors = []
    entering = []
    for k, j in enumerate(junctions):
        jj = run.junctions[j]
        other = jj.child if jj.parent in inside else jj.parent
        neighbors.append(int(comp[other]))
        if jj.kind == "attachment" and jj.child in inside:
            entering.append(k)
    if len(entering) > 1:
        raise ValueError(
            f"component {c} (parts {own.tolist()}) is entered by "
            f"{len(entering)} attachments (junctions "
            f"{[junctions[k] for k in entering]}); a component must be "
            "connected through attachments only (see segmentation.links)"
        )
    root = entering[0] if entering else None
    return ComponentSurface(
        mesh=mesh,
        caps=caps,
        neighbors=neighbors,
        parts=own,
        junctions=junctions,
        cap_faces=cap_faces,
        root=root,
    )


def attachment_tree(graph: nx.MultiGraph) -> nx.DiGraph:
    """Return the attachment junctions as a tree rooted at the soma.

    Parameters
    ----------
    graph : networkx.MultiGraph
        A part graph of a neuromesh run (:func:`cabaret.segmentation.part_graph`).

    Returns
    -------
    networkx.DiGraph
        Edges parent → child, one per attachment, with the edge attributes
        of the part graph.

    Raises
    ------
    ValueError
        If the attachments are not a tree spanning all parts with the soma
        as its root.
    """
    t = nx.DiGraph()
    t.add_nodes_from(graph.nodes(data=True))
    for _, _, d in graph.edges(data=True):
        if d.get("kind") == "attachment":
            t.add_edge(d["parent"], d["child"], **d)
    if not nx.is_arborescence(t):
        raise ValueError("attachment junctions do not form a tree over all parts")
    root = next(n for n, deg in t.in_degree() if deg == 0)
    if root != graph.graph.get("soma") or graph.nodes[root].get("kind") != "soma":
        raise ValueError(f"attachment tree is rooted at part {root}, not at the soma")
    return t


def contacts(graph: nx.MultiGraph) -> list[tuple[int, int, dict]]:
    """Return the contact junctions as ``(parent, child, data)``.

    Contacts are the junctions outside the attachment tree.
    """
    return [
        (d["parent"], d["child"], d)
        for _, _, d in graph.edges(data=True)
        if d.get("kind") == "contact"
    ]


def _loops(faces: NDArray[np.int64]) -> int:
    """Count the boundary loops of a triangle patch."""
    e = np.sort(np.c_[faces.ravel(), np.roll(faces, -1, axis=1).ravel()], axis=1)
    uniq, count = np.unique(e, axis=0, return_counts=True)
    b = uniq[count == 1]
    if not len(b):
        return 0
    g = nx.Graph()
    g.add_edges_from(b.tolist())
    return nx.number_connected_components(g)


def cap_report(run: NeuromeshParts) -> list[dict]:
    """Check every cap in the part OBJs against ``junctions.json``.

    For each junction and each of its two parts: the cap's faces in that
    part's OBJ, their area, whether they form one patch with one boundary
    loop, how well their mean normal agrees with the junction normal (the
    parent's cap faces into the child, so its outward normal is the
    junction normal; the child's is its opposite), and whether the parent's
    and child's caps are the same triangles.

    Parameters
    ----------
    run : NeuromeshParts

    Returns
    -------
    list of dict
        One record per junction with ``junction``, ``kind``, ``parent``,
        ``child``, ``area_json`` (µm²), ``area_parent`` and ``area_child``
        (µm², from the OBJ faces), ``rel_error`` (largest relative area
        difference), ``one_loop`` (both caps have one boundary loop),
        ``normal_dot`` (smallest agreement of the two caps' area-weighted
        normals with the junction normal, 1 is perfect) and ``shared``
        (the two caps are the same triangles).
    """
    out = []
    for j in run.junctions:
        rec = {"junction": j.id, "kind": j.kind, "parent": j.parent, "child": j.child}
        rec["area_json"] = j.area
        tris, dots, loops = {}, [], []
        for side, sign in (("parent", 1.0), ("child", -1.0)):
            p = run.parts[getattr(j, side)]
            if j.id not in p.caps:
                rec[f"area_{side}"] = float("nan")
                loops.append(False)
                dots.append(float("nan"))
                continue
            f = np.asarray(p.mesh.faces)[p.cap_faces(j.id)]
            t = np.asarray(p.mesh.vertices)[f]
            cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            rec[f"area_{side}"] = float(0.5 * np.linalg.norm(cross, axis=1).sum())
            va = cross.sum(axis=0)
            dots.append(float(sign * va @ j.normal / max(np.linalg.norm(va), 1e-300)))
            loops.append(_loops(f) == 1)
            tris[side] = sorted(tuple(sorted(map(tuple, tri.tolist()))) for tri in t)
        rec["rel_error"] = max(
            abs(rec["area_parent"] - j.area), abs(rec["area_child"] - j.area)
        ) / max(j.area, 1e-300)
        rec["one_loop"] = all(loops)
        rec["normal_dot"] = min(dots)
        rec["shared"] = len(tris) == 2 and tris["parent"] == tris["child"]
        out.append(rec)
    return out
