"""Tetrahedral meshing of a closed surface."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import NDArray


@dataclass(frozen=True)
class TetMesh:
    """A tetrahedral volume mesh.

    Parameters
    ----------
    points : (N, 3) ndarray of float, in µm
    tets : (M, 4) ndarray of int
        Vertex indices of each tetrahedron.
    """

    points: NDArray[np.float64]
    tets: NDArray[np.int64]

    def save(self, path: Path, key: str = "") -> None:
        """Save to a compressed ``.npz`` file.

        Parameters
        ----------
        path : pathlib.Path
        key : str
            Stored with the mesh, to tell what it was made from (see
            :func:`tetrahedralize_cached`).
        """
        np.savez_compressed(
            Path(path), points=self.points, tets=self.tets, key=np.array(key)
        )

    @classmethod
    def load(cls, path: Path) -> "TetMesh":
        """Load a mesh written by :meth:`save`.

        Parameters
        ----------
        path : pathlib.Path

        Returns
        -------
        TetMesh
        """
        with np.load(Path(path)) as f:
            return cls(points=f["points"], tets=f["tets"].astype(np.int64))

    def refined(self) -> "TetMesh":
        """Split every tetrahedron into eight (uniform refinement).

        New vertices sit at edge midpoints, so the boundary stays the same
        piecewise-flat surface. Use it for convergence studies: the geometry
        is unchanged and only the resolution doubles.

        Returns
        -------
        TetMesh
            About 8× the tetrahedra and 6–7× the vertices.
        """
        from skfem import MeshTet

        m = MeshTet(self.points.T, self.tets.T).refined()
        return TetMesh(points=m.p.T.copy(), tets=m.t.T.astype(np.int64))

    def boundary_faces(self) -> NDArray[np.int64]:
        """Triangles that belong to exactly one tetrahedron.

        Returns
        -------
        (F, 3) ndarray of int
            Vertex indices (orientation not guaranteed).
        """
        t = self.tets
        faces = np.concatenate(
            [t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]]
        )
        key = np.sort(faces, axis=1)
        _, idx, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
        return faces[idx[counts == 1]]

    def volumes(self) -> NDArray[np.float64]:
        """Volume of each tetrahedron, in µm³."""
        p = self.points[self.tets]
        d = np.einsum(
            "ij,ij->i",
            p[:, 1] - p[:, 0],
            np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]),
        )
        return np.abs(d) / 6.0

    def surface_area(self) -> float:
        """Total boundary area, in µm²."""
        p = self.points[self.boundary_faces()]
        return float(
            0.5
            * np.linalg.norm(
                np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1
            ).sum()
        )


MAX_VOLUME_ERROR = 0.1  # larger relative change means meshing collapsed


@dataclass(frozen=True)
class FidelityReport:
    """How much tetrahedralization changed the surface.

    Parameters
    ----------
    area_in, area_out : float, in µm²
        Surface area before and after.
    volume_in, volume_out : float, in µm³
        Enclosed volume before and after.
    n_points, n_tets : int
        Size of the volume mesh.
    """

    area_in: float
    area_out: float
    volume_in: float
    volume_out: float
    n_points: int
    n_tets: int

    @property
    def area_error(self) -> float:
        """Relative change in surface area."""
        return self.area_out / self.area_in - 1.0

    @property
    def volume_error(self) -> float:
        """Relative change in volume."""
        return self.volume_out / self.volume_in - 1.0


def tetrahedralize(
    mesh: trimesh.Trimesh,
    edge_length: float,
    envelope: float | None = None,
    optimize: bool = True,
    coarsen: bool = False,
) -> tuple[TetMesh, FidelityReport]:
    """Fill a closed surface with tetrahedra using fTetWild.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Closed surface, in µm. An inside-out surface is flipped first.
    edge_length : float, in µm
        Target tetrahedron edge length.
    envelope : float, optional, in µm
        Maximum allowed distance between the output and input surfaces.
        Defaults to ``edge_length / 50``. Must be well below the thinnest
        neck radius. PLACEHOLDER: no automatic check against neck size yet.
    optimize : bool
        Run fTetWild's element-quality optimization.
    coarsen : bool
        Let fTetWild coarsen the mesh as far as the envelope and quality
        allow, instead of keeping elements near ``edge_length``.

    Returns
    -------
    TetMesh
    FidelityReport

    Raises
    ------
    ValueError
        If the result's volume is off by more than 10% (a collapsed mesh).

    Examples
    --------
    >>> sphere = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
    >>> tets, report = tetrahedralize(sphere, edge_length=1.0)  # doctest: +SKIP
    """
    import pytetwild  # imported lazily: it pulls in pyvista/vtk

    if envelope is None:
        envelope = edge_length / 50.0
    if mesh.volume < 0:
        # fTetWild often returns almost nothing for an inside-out surface
        mesh = mesh.copy()
        mesh.invert()
    diag = float(np.linalg.norm(mesh.extents))
    points, tets = pytetwild.tetrahedralize(
        np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh.faces, dtype=np.int32),
        edge_length_abs=edge_length,
        epsilon=envelope / diag,
        optimize=optimize,
        coarsen=coarsen,
        quiet=True,
    )
    used, inverse = np.unique(tets, return_inverse=True)
    tm = TetMesh(points=points[used], tets=inverse.reshape(tets.shape).astype(np.int64))
    report = _fidelity(mesh, tm)
    _check_volume(report, "fTetWild output")
    return tm, report


def _check_volume(report: FidelityReport, what: str) -> None:
    """Raise if meshing lost (or invented) volume."""
    if abs(report.volume_error) > MAX_VOLUME_ERROR:
        raise ValueError(
            f"{what}: volume {report.volume_out:.3g} µm³, expected "
            f"{report.volume_in:.3g} µm³ ({report.n_tets} tetrahedra)"
        )


def _fidelity(mesh: trimesh.Trimesh, tm: TetMesh) -> FidelityReport:
    return FidelityReport(
        area_in=float(mesh.area),
        area_out=tm.surface_area(),
        volume_in=float(abs(mesh.volume)),
        volume_out=float(tm.volumes().sum()),
        n_points=len(tm.points),
        n_tets=len(tm.tets),
    )


def _cache_key(
    mesh: trimesh.Trimesh,
    edge_length: float,
    envelope: float | None,
    optimize: bool,
    coarsen: bool,
) -> str:
    """Fingerprint of a meshing job: the surface as given, and the settings.

    The surface is hashed in the units it is given in (µm), so a different
    scale (e.g. 0.00503 instead of 0.005 µm per pixel) or any change to the
    surface gives a different key.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    h.update(repr((float(edge_length), envelope, optimize, coarsen)).encode())
    return h.hexdigest()


def stored_key(path: Path) -> str:
    """Return the key saved with a mesh file, or ``""`` if it has none.

    Parameters
    ----------
    path : pathlib.Path
        A file written by :meth:`TetMesh.save`.

    Returns
    -------
    str
        For meshes saved by :func:`tetrahedralize_cached`, a hash of the
        surface (in µm) and the meshing settings it was made from.
    """
    with np.load(Path(path)) as f:
        return str(f["key"]) if "key" in f.files else ""


def tetrahedralize_cached(
    mesh: trimesh.Trimesh,
    cache: Path,
    edge_length: float,
    envelope: float | None = None,
    optimize: bool = True,
    coarsen: bool = False,
) -> tuple[TetMesh, FidelityReport]:
    """Like :func:`tetrahedralize`, but reuse a mesh saved at ``cache``.

    The saved mesh is reused only if it was made from the same surface, at
    the same scale, with the same settings: a hash of the surface's vertices
    (in µm) and faces and of ``edge_length``, ``envelope``, ``optimize`` and
    ``coarsen`` is stored with it. Otherwise the mesh is rebuilt and the file
    overwritten. Files saved before the key existed are rebuilt too.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Closed surface, in µm.
    cache : pathlib.Path
        ``.npz`` file to read if it exists and matches, otherwise to write.
    edge_length, envelope, optimize, coarsen
        See :func:`tetrahedralize`.

    Returns
    -------
    TetMesh
    FidelityReport

    Raises
    ------
    ValueError
        If the new or saved mesh's volume is off by more than 10%.
    """
    cache = Path(cache)
    key = _cache_key(mesh, edge_length, envelope, optimize, coarsen)
    if cache.exists() and stored_key(cache) == key:
        tm = TetMesh.load(cache)
        report = _fidelity(mesh, tm)
        _check_volume(report, f"cached mesh {cache}")
        return tm, report
    tm, report = tetrahedralize(mesh, edge_length, envelope, optimize, coarsen)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tm.save(cache, key=key)
    return tm, report
