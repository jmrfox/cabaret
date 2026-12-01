"""Toy spine-like shapes with known electrical structure, for illustration.

Each shape is a neck stub plus tubes, rings and round heads, built from
overlapping closed primitives. fTetWild meshes their union, so no boolean
operation is needed. Sizes are spine-like (µm):

- :func:`branched`: tubes that branch twice, ending in four heads. Its port
  resistance distances are very nearly a tree metric, so tree realization
  should be almost exact.
- :func:`ring`: a ring of tube with four heads on it, the simplest loop. A
  tree cannot represent it exactly.
- :func:`two_lobes`: a stem splitting into two rings with three heads
  each, a cartoon of TS1's two lobes.

The neck is the flat base of the stem. Ports are the neck (an attachment)
and one synapse patch on the outer tip of each head.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray

from cabaret.reference import ReferenceModel, build_reference
from cabaret.sites import PLACEHOLDER_PSD_AREA
from cabaret.tet import TetMesh

_SECTIONS = 20  # facets around each tube


@dataclass
class ToyShape:
    """A toy shape: overlapping closed parts, its neck, and its head sites.

    Parameters
    ----------
    name : str
    mesh : trimesh.Trimesh
        All parts concatenated, in µm. The parts overlap, so this is not one
        clean surface; fTetWild meshes their union. Its area and volume count
        overlaps twice, so meshing fidelity against it is not meaningful.
    neck : (3,) ndarray of float, in µm
        Centre of the stem's flat base, where the shape joins its parent.
    neck_axis : (3,) ndarray of float
        Unit vector from the neck into the shape.
    heads : (K, 3) ndarray of float, in µm
        One site point per head, on its outer tip.
    centerline : list of ((3,) ndarray, (3,) ndarray)
        The tube segments (and ring chords), for drawing the skeleton.
    """

    name: str
    mesh: trimesh.Trimesh
    neck: NDArray[np.float64]
    neck_axis: NDArray[np.float64]
    heads: NDArray[np.float64]
    centerline: list[tuple[NDArray[np.float64], NDArray[np.float64]]]

    def attachment(self, tets: TetMesh, depth: float = 0.03) -> list[NDArray]:
        """FEM nodes of the neck: within ``depth`` (µm) of the stem's base.

        Parameters
        ----------
        tets : TetMesh
        depth : float, in µm

        Returns
        -------
        list of one (C,) ndarray of int
        """
        height = (tets.points - self.neck) @ self.neck_axis
        return [np.flatnonzero(height < depth)]

    def reference(
        self,
        edge_length: float = 0.06,
        envelope: float = 0.01,
        cache_dir: Path | None = None,
        site_area: float = PLACEHOLDER_PSD_AREA,
    ) -> ReferenceModel:
        """Build the shape's FEM reference model, neck attached, heads as sites.

        Parameters
        ----------
        edge_length, envelope : float, in µm
            Meshing settings (see :func:`cabaret.tetrahedralize`).
        cache_dir : pathlib.Path, optional
            Folder for the cached tetrahedral mesh (meshing takes about 30 s).
            The file is named by shape and settings only: delete it after
            changing a shape's geometry.
        site_area : float, in µm²
            Patch area per head site.

        Returns
        -------
        ReferenceModel
            Attachment 0 is the neck; sites are the heads, in order.

        Examples
        --------
        >>> ref = branched().reference(cache_dir=Path("cache"))  # doctest: +SKIP
        >>> ports = [ref.attachment_ports[0], *ref.sites.patches]  # doctest: +SKIP
        """
        cache = None
        if cache_dir is not None:
            cache = (
                Path(cache_dir)
                / f"shape_{self.name}_e{edge_length:g}_env{envelope:g}.npz"
            )
        return build_reference(
            self.mesh,
            attachments=self.attachment,
            site_points=self.heads,
            site_area=site_area,
            edge_length=edge_length,
            envelope=envelope,
            cache=cache,
        )


def _tube(a: ArrayLike, b: ArrayLike, radius: float) -> trimesh.Trimesh:
    return trimesh.creation.cylinder(
        radius=radius,
        segment=[np.asarray(a, float), np.asarray(b, float)],
        sections=_SECTIONS,
    )


def _ball(center: ArrayLike, radius: float) -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=2, radius=radius).apply_translation(
        np.asarray(center, dtype=float)
    )


def _unit(v: ArrayLike) -> NDArray[np.float64]:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _ring_parts(
    center: ArrayLike,
    normal: ArrayLike,
    radius: float,
    tube_radius: float,
    n_chords: int = 24,
) -> tuple[list[trimesh.Trimesh], list, NDArray[np.float64], NDArray[np.float64]]:
    """Make a ring of tube (a torus) around ``normal``.

    Returns the parts, the ring's centreline as chords (for drawing), and
    the in-plane unit vectors (u, w).
    """
    center = np.asarray(center, dtype=float)
    n = _unit(normal)
    u = _unit(np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0]))
    w = np.cross(n, u)
    torus = trimesh.creation.torus(
        major_radius=radius,
        minor_radius=tube_radius,
        major_sections=64,
        minor_sections=_SECTIONS // 2,
    )
    torus.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], n))
    torus.apply_translation(center)
    t = np.linspace(0, 2 * np.pi, n_chords, endpoint=False)
    pts = center + radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
    chords = [(pts[i], pts[(i + 1) % n_chords]) for i in range(n_chords)]
    return [torus], chords, u, w


def _head(base: ArrayLike, direction: ArrayLike, radius: float):
    """Make a round head beyond ``base``; return (part, tip, centre)."""
    d = _unit(direction)
    centre = np.asarray(base, dtype=float) + 0.8 * radius * d
    return _ball(centre, radius), centre + radius * d, centre


def _shape(name, parts, neck, axis, heads, centerline) -> ToyShape:
    return ToyShape(
        name=name,
        mesh=trimesh.util.concatenate(parts),
        neck=np.asarray(neck, dtype=float),
        neck_axis=_unit(axis),
        heads=np.array(heads, dtype=float),
        centerline=centerline,
    )


def branched() -> ToyShape:
    """Make a stem that branches twice, ending in four heads of different sizes.

    Junction A (top of the stem) splits into one head and a second branch;
    junction B splits that branch into three heads (sizes and lengths differ,
    so the tree is asymmetric).

    Returns
    -------
    ToyShape
        Heads in order: A's own head, then B's three.

    Examples
    --------
    >>> shape = branched()
    >>> len(shape.heads)
    4
    """
    neck, a, b = np.array([0, 0, 0.0]), np.array([0, 0, 0.9]), np.array([-0.5, 0, 1.5])
    arms = [  # (start, end, tube radius, head radius)
        (a, np.array([0.8, 0, 1.4]), 0.09, 0.32),
        (b, np.array([-1.2, 0, 1.9]), 0.07, 0.22),
        (b, np.array([-0.4, 0.5, 2.3]), 0.08, 0.28),
        (b, np.array([0.2, -0.4, 2.2]), 0.06, 0.18),
    ]
    parts = [_tube(neck, a, 0.12), _tube(a, b, 0.1), _ball(a, 0.12), _ball(b, 0.1)]
    centerline = [(neck, a), (a, b)]
    heads = []
    for start, end, r_tube, r_head in arms:
        parts.append(_tube(start, end, r_tube))
        ball, tip, centre = _head(end, end - start, r_head)
        parts.append(ball)
        heads.append(tip)
        centerline.append((start, centre))
    return _shape("branched", parts, neck, a - neck, heads, centerline)


def ring() -> ToyShape:
    """Make a stem joining a ring of tube with four heads on it.

    Returns
    -------
    ToyShape
        Heads in order around the ring, starting next to the stem.
    """
    neck, top = np.array([0, 0, 0.0]), np.array([0, 0, 0.7])
    radius = 0.7
    centre = top + [0, 0, radius]
    parts, chords, u, w = _ring_parts(centre, [0, 1, 0], radius, 0.09)
    parts += [_tube(neck, top, 0.12)]
    centerline = [(neck, top), *chords]
    heads = []
    for k, angle in enumerate(np.deg2rad([-30, 60, 150, 240])):
        on_ring = centre + radius * (np.cos(angle) * u + np.sin(angle) * w)
        out = on_ring - centre
        ball, tip, c = _head(on_ring, out, [0.3, 0.22, 0.27, 0.2][k])
        parts.append(ball)
        heads.append(tip)
    return _shape("ring", parts, neck, top - neck, heads, centerline)


def two_lobes() -> ToyShape:
    """Make a stem splitting into two rings with three heads each (TS1 cartoon).

    Returns
    -------
    ToyShape
        Heads in order: the left ring's three, then the right ring's three.
    """
    neck, j = np.array([0, 0, 0.0]), np.array([0, 0, 0.6])
    parts = [_tube(neck, j, 0.12), _ball(j, 0.12)]
    centerline = [(neck, j)]
    heads = []
    for side, normal, sizes in [
        (-1, [0.3, 1, 0], [0.26, 0.2, 0.3]),
        (1, [-0.3, 1, 0.2], [0.22, 0.28, 0.18]),
    ]:
        radius = 0.5
        attach = j + np.array([side * 0.6, 0, 0.5])
        parts += [_tube(j, attach, 0.09)]
        centerline.append((j, attach))
        n = _unit(normal)
        # ring centre one radius beyond the attachment point, in the ring plane
        out = _unit(attach - j)
        out = _unit(out - (out @ n) * n)
        centre = attach + radius * out
        ring_parts, chords, u, w = _ring_parts(centre, n, radius, 0.08)
        parts += ring_parts
        centerline += chords
        base = _unit(attach - centre)
        for k, turn in enumerate(np.deg2rad([90, 180, 270])):
            d = np.cos(turn) * base + np.sin(turn) * np.cross(n, base)
            ball, tip, c = _head(centre + radius * d, d, sizes[k])
            parts.append(ball)
            heads.append(tip)
    return _shape("two_lobes", parts, neck, j - neck, heads, centerline)
