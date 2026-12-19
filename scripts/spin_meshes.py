"""Turntable animations of surface meshes, for talks and quick looks.

Each mesh is centred and rotated so its longest principal axis is vertical,
then rendered from a camera orbiting that axis. The camera uses parallel
projection with a fixed scale, so the shape does not grow or shrink as it
turns. For every mesh the script writes:

- ``<name>.gif``: one full turn, looping;
- ``<name>.png``: the first frame, as a still.

It also prints each mesh's extent, surface area, volume and genus (number of
holes, for a closed surface).

Usage (from the repository root)::

    uv run python scripts/spin_meshes.py data/TS*.obj --out-dir data/renders

Meshes in this repository are in pixels; ``--scale`` (default 0.00503 µm per
pixel) converts them to µm for the printed numbers.
"""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
from numpy.typing import NDArray
from PIL import Image


def load_surface(path: Path, scale: float) -> trimesh.Trimesh:
    """Load a closed surface exactly as stored, scaled, with outward normals.

    Unlike :func:`cabaret.load_mesh`, this skips trimesh's processing (vertex
    merging), which can change the topology of these meshes.

    Parameters
    ----------
    path : pathlib.Path
    scale : float
        Factor from file units to µm.

    Returns
    -------
    trimesh.Trimesh
        Vertices in µm. Faces are flipped if the stored winding points inward.
    """
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.apply_scale(scale)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    return mesh


def align_long_axis(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Centre points and rotate their longest principal axis onto z.

    Parameters
    ----------
    points : (N, 3) ndarray of float

    Returns
    -------
    (N, 3) ndarray of float
        Centred, rotated points. The axes are ordered (2nd, 3rd, 1st)
        principal direction, so x and y span the cross-section.
    """
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)  # rows: principal axes
    rot = vt[[1, 2, 0]]
    if np.linalg.det(rot) < 0:  # keep a proper rotation, not a mirror image
        rot[0] *= -1
    return centred @ rot.T


def genus(mesh: trimesh.Trimesh) -> int:
    """Genus of a closed, connected surface: 1 − χ/2.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Watertight surface with one connected component.

    Returns
    -------
    int
    """
    return int(round(1 - mesh.euler_number / 2))


def turntable_frames(
    mesh: trimesh.Trimesh,
    n_frames: int = 48,
    size: int = 400,
    elevation: float = 15.0,
    color: str = "#B9C3D1",
    background: str = "white",
) -> list[Image.Image]:
    """Render one full turn of a mesh about its long axis.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    n_frames : int
        Frames per turn.
    size : int
        Image width and height, in pixels.
    elevation : float
        Camera elevation above the horizontal plane, in degrees.
    color, background : str
        Surface and background colours.

    Returns
    -------
    list of PIL.Image.Image
        RGB frames.
    """
    pts = align_long_axis(np.asarray(mesh.vertices, dtype=float))
    pts[:, 2] -= 0.5 * (pts[:, 2].max() + pts[:, 2].min())  # centre the long axis
    faces = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]).ravel()
    surf = pv.PolyData(pts, faces)

    # One fixed scale that fits every frame of the turn: horizontally the
    # silhouette never exceeds the largest distance from the axis, and
    # vertically the tilt adds at most that distance times sin(elevation).
    el = np.deg2rad(elevation)
    r_axis = float(np.linalg.norm(pts[:, :2], axis=1).max())
    half_height = float(np.abs(pts[:, 2]).max())
    scale = 1.04 * max(r_axis, half_height * np.cos(el) + r_axis * np.sin(el))

    pl = pv.Plotter(off_screen=True, window_size=(size, size))
    pl.set_background(background)
    pl.add_mesh(surf, color=color, smooth_shading=True, ambient=0.25, specular=0.3)
    pl.enable_parallel_projection()
    frames = []
    for az in np.linspace(0, 2 * np.pi, n_frames, endpoint=False):
        direction = np.array(
            [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
        )
        pl.camera.focal_point = (0.0, 0.0, 0.0)
        pl.camera.position = tuple(10 * (r_axis + half_height) * direction)
        pl.camera.up = (0.0, 0.0, 1.0)
        pl.camera.parallel_scale = scale
        pl.reset_camera_clipping_range()
        pl.render()
        frames.append(Image.fromarray(pl.screenshot(return_img=True)))
    pl.close()
    return frames


def save_gif(frames: list[Image.Image], path: Path, fps: float = 12.0) -> None:
    """Save frames as a looping GIF with one shared palette.

    Parameters
    ----------
    frames : list of PIL.Image.Image
    path : pathlib.Path
    fps : float
        Frames per second.
    """
    ref = frames[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    # Median cut averages the background with nearby greys, and palette
    # mapping is approximate, so pin background pixels to one exact entry.
    bg = np.asarray(frames[0])[0, 0, :3]
    bg_index = max(ref.getcolors(), key=lambda c: c[0])[1]
    palette = ref.getpalette()
    palette[3 * bg_index : 3 * bg_index + 3] = bg.tolist()
    out = []
    for f in frames:
        q = np.array(f.quantize(palette=ref, dither=Image.Dither.NONE))
        q[(np.asarray(f)[..., :3] == bg).all(axis=-1)] = bg_index
        img = Image.fromarray(q, mode="P")
        img.putpalette(palette)
        out.append(img)
    first, rest = out[0], out[1:]
    first.save(
        path,
        save_all=True,
        append_images=rest,
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )


def main() -> None:
    """Render turntables for the meshes given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("meshes", nargs="+", type=Path, help="surface mesh files")
    parser.add_argument("--out-dir", type=Path, default=Path("data/renders"))
    parser.add_argument("--scale", type=float, default=0.00503, help="µm per file unit")
    parser.add_argument("--frames", type=int, default=48, help="frames per turn")
    parser.add_argument("--size", type=int, default=400, help="image size, pixels")
    parser.add_argument("--fps", type=float, default=12.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    header = ("mesh", "faces", "extent (µm)", "area (µm²)", "volume (µm³)", "genus")
    print(f"{header[0]:<8} " + " ".join(f"{h:>13}" for h in header[1:]))
    for path in args.meshes:
        mesh = load_surface(path, scale=args.scale)
        frames = turntable_frames(mesh, n_frames=args.frames, size=args.size)
        save_gif(frames, args.out_dir / f"{path.stem}.gif", fps=args.fps)
        frames[0].save(args.out_dir / f"{path.stem}.png")
        extent = float(np.ptp(align_long_axis(np.asarray(mesh.vertices)), axis=0)[2])
        g = genus(mesh) if mesh.is_watertight and mesh.body_count == 1 else -1
        print(
            f"{path.stem:<8} {len(mesh.faces):>13} {extent:>13.1f} {mesh.area:>13.1f} "
            f"{mesh.volume:>13.2f} {g:>13}"
        )


if __name__ == "__main__":
    main()
