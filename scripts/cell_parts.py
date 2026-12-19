"""Part graph, part kinds and axon candidates of the whole cell (plan 013).

Reads the neuromesh-cgal segmentation, labels the parts, ranks axon
candidates and renders:

- ``kinds.png``: the cell coloured by part kind, from two sides;
- ``axon_candidates.png``: the primary processes with the fewest spines
  per area, one panel each (process green, its spines yellow);
- ``components.png``: the ``per_unit`` partition, one colour per component.

It also prints the candidate table. Takes about a minute.

Usage (from the repository root)::

    uv run python scripts/cell_parts.py data/neuromesh data/renders/cell_parts
"""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv

from cabaret import segmentation as sg

SCALE = 0.00503  # µm per pixel
KIND_COLOR = {
    "soma": "#e34948",
    "dendrite": "#2a78d6",
    "spine": "#eda100",
    "axon": "#008300",
}
HIGHLIGHT = "#008300"
MUTED = "#d9d8d0"
TEXT = "#52514e"
COMPONENT_COLORS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]


def _surface(seg: sg.Segmentation, face_rgb: np.ndarray) -> pv.PolyData:
    faces = np.c_[np.full(len(seg.mesh.faces), 3), seg.mesh.faces].ravel()
    poly = pv.PolyData(np.asarray(seg.mesh.vertices), faces)
    poly.cell_data["rgb"] = face_rgb
    return poly


def _rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def _render(polys, path: Path, titles, shape) -> None:
    pl = pv.Plotter(
        off_screen=True, shape=shape, window_size=(700 * shape[1], 650 * shape[0])
    )
    for k, (poly, title) in enumerate(zip(polys, titles, strict=True)):
        pl.subplot(*np.unravel_index(k, shape))
        pl.add_mesh(poly, scalars="rgb", rgb=True, smooth_shading=True)
        pl.add_text(title, font_size=10, color=TEXT)
        pl.set_background("white")
        pl.view_isometric() if k % 2 == 0 else pl.view_vector((-1, -1, -1))
    pl.screenshot(str(path))
    pl.close()


def main() -> None:
    """Run the script (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("segmentation", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--n-candidates", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    seg = sg.load_segmentation(args.segmentation, scale=SCALE)
    labelled = sg.label_parts(sg.part_graph(seg))
    kinds = np.array([labelled.nodes[p]["kind"] for p in range(seg.n_parts)])

    rgb = np.array([_rgb(KIND_COLOR[k]) for k in kinds])[seg.labels]
    poly = _surface(seg, rgb)
    _render(
        [poly, poly], args.out / "kinds.png", ["kinds (front)", "kinds (back)"], (1, 2)
    )

    cands = sg.axon_candidates(seg, labelled)
    print("parts      area µm²  length µm  spines  per 100 µm²  SDF")
    for c in cands:
        print(
            f"{str(c.parts):<10} {c.area:8.1f}  {c.length:9.1f}  {c.n_spines:6d}"
            f"  {c.spine_density:11.2f}  {c.sdf:.3f}"
        )
    polys, titles = [], []
    for c in cands[: args.n_candidates]:
        rgb = np.tile(_rgb(MUTED), (len(seg.labels), 1))
        rgb[np.isin(seg.labels, c.parts)] = _rgb(HIGHLIGHT)
        spine_parts = [
            q
            for p in c.parts
            for q in labelled[p]
            if labelled.nodes[q]["kind"] == "spine"
        ]
        rgb[np.isin(seg.labels, spine_parts)] = _rgb(KIND_COLOR["spine"])
        rgb[seg.labels == labelled.graph["soma"]] = _rgb(KIND_COLOR["soma"])
        polys.append(_surface(seg, rgb))
        titles.append(
            f"parts {c.parts}: {c.n_spines} spines, {c.spine_density:.1f} per 100 µm²"
        )
    _render(polys, args.out / "axon_candidates.png", titles, (2, 2))

    part = sg.per_unit(labelled)
    rng = np.random.default_rng(0)
    colors = np.array(
        [
            _rgb(COMPONENT_COLORS[i % len(COMPONENT_COLORS)])
            for i in rng.permutation(part.n_components)
        ]
    )
    poly = _surface(seg, colors[part.component[seg.labels]])
    _render(
        [poly, poly],
        args.out / "components.png",
        [f"per_unit: {part.n_components} components", "back"],
        (1, 2),
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
