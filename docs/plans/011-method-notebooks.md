# 011: Method notebooks

**Status:** active (approved 2026-10-26; shapes and notebook 08 done)
**Design sections:** [fem-reference.md](../design/fem-reference.md),
[ports-and-complexity.md](../design/ports-and-complexity.md),
[reduction.md](../design/reduction.md)

## Goal

A short series of notebooks that **explain the methods**, separate from the
TS1 analysis notebooks (02–05). Each shows one stage of the pipeline step by
step on a small shape whose answer is known, with clear diagrams and plots,
then ends with one TS1 panel to connect it to real data. Each runs in under
2 minutes.

## Why toy shapes

TS1 is the real target, but on TS1 the right answer is unknown and the
pictures are crowded. On a toy shape you can see the method work: a branched
tube has an exact tree, and a ring shows what a tree can't represent. The
same code then runs on TS1 (0.2 µm mesh, cached, about 1 minute to load).

**Shapes** (new small module `cabaret/shapes.py`, since several notebooks
use them):
- **Y**: three capped tubes from a junction, with a bulb (head) at each tip;
  ports are the three heads. Its distances are an exact tree metric.
- **Ring**: a torus with four heads around it; the simplest loop
  (four-point violation 0.25 in theory).
- **Two-lobe toy**: two rings sharing a neck, a cartoon of TS1.

Overlapping tubes are joined into one closed surface by fTetWild, which
takes a union of overlapping input. If that proves unreliable, the fallback
is the `manifold3d` package (robust mesh booleans, used by trimesh), added
as a dependency with a decisions.md note.

## Notebooks

### 06 · From a surface to a circuit (plan 001)

How the FEM reference is built and why it is a circuit.
- **Diagram:** one tetrahedron with its six edge couplings κ (cotangent
  weights) and the lumped membrane area at surface vertices; an obtuse
  tetrahedron giving a negative coupling.
- **Plot:** cut through the Y's tet mesh, edges coloured by κ; membrane
  area per surface vertex.
- **Plot:** histogram of κ with the negative tail marked; where the negative
  couplings sit on the mesh.
- **Plot:** a DC solve on the Y (inject at one head): surface voltage and
  current streamlines through the junction.
- **TS1 panel:** κ histogram and negative-coupling map on TS1.

Overlaps notebook 01, which checks accuracy (sphere, cylinder). This one
shows construction. It could be folded into 07 if you'd rather have fewer
notebooks.

### 07 · Ports: what a reduced model must reproduce (plans 004, 005)

The port impedance matrix as the target, and how to read it.
- **Diagram:** a port as a membrane patch (snapped AZ point, ball patch on
  the surface); the neck electrode as tied nodes.
- **Diagram:** Kron reduction. Thousands of FEM nodes eliminated down to a
  P × P matrix (schematic, then the actual matrix heatmap).
- **Plot:** isolated against neck-clamped matrix on the Y, side by side,
  with what clamping removes (the shared membrane path).
- **Plot:** resistance distances and the **four-point condition** as a
  picture: for one quadruple, the three pair sums as bars. On the Y the two
  largest are equal; on the ring they are not. Then the violation over all
  quadruples on Y, ring and TS1.
- **Plot:** rank bound and diagonal + low-rank bound against m on all
  three shapes.
- **TS1 panel:** the coupling-coefficient matrix ordered by electrical group
  (the two lobes).

### 08 · Tree realization, step by step (plan 005) — the centrepiece

Each step of `fit_tree` → `assign_membrane` → `tree_to_graph` as a figure.
1. **Distances:** the port resistance-distance heatmap (Y, then two-lobe
   toy).
2. **Neighbor-joining:** the Q-criterion matrix for the first join and the
   chosen pair, then the order in which ports are joined, drawn as a
   sequence of small trees. (A few lines of numpy for the first step;
   Biopython builds the full tree.)
3. **Branch resistances by NNLS:** the path-incidence matrix as an image
   (rows = port pairs, columns = edges), then fitted against FEM distances
   (scatter with the 1:1 line).
4. **The tree on the shape:** the radial tree (`viz.plot_port_tree`) next to
   the 3D shape, with each tree node drawn at its ports' centroid inside the
   geometry.
5. **Membrane by fingerprint:** fingerprints of all membrane vertices in 2D
   (PCA), coloured by assigned port; then the surface coloured by owner.
   Shows why vertices near a junction go to the neck.
6. **The reduced network against the FEM:** FEM against tree entries of the
   port matrix (scatter), and the error matrix as a heatmap. Zero error on
   the Y, a visible loop error on the ring.
7. **Contraction:** the tree at several merge thresholds as small
   multiples, with error against size.
- **TS1 panel:** the same seven steps compressed into one row of figures.

### 09 · Fitting and export (plans 006, 007)

- **Diagram:** the parametrization: log resistances and areas as total ×
  softmax, so total membrane is exact.
- **Plot:** loss curve; the tree before and after fitting, with edge width
  = resistance and colour = relative change.
- **Plot:** fitted error against compartments (merged, then fitted).
- **Diagram:** the loop export trick: a dummy compartment carrying R/2
  joined to the far node through `_comp_edges` (schematic).
- **Plot:** the ring in jaxley with and without the closing loop, against
  the FEM (EPSP traces).
- **TS1 panel:** EPSPs at three synapses (FEM, reduced, jaxley).

## Diagrams: tools

- **Plots:** matplotlib; 3D views with pyvista (static backend, as now).
  Load the `dataviz` skill before writing figures, for a consistent palette
  across the series.
- **Circuit schematics** (Kron reduction, the loop trick): candidate
  package `schemdraw` (well maintained, draws resistor networks with
  matplotlib). It covers schematics. It doesn't cover graph layout, which
  stays networkx. Added as a dev dependency if used, with a decisions.md
  note; otherwise hand-drawn with matplotlib patches.
- Reusable figure code (more than a few lines, or used twice) goes into
  `cabaret.viz`, e.g. `plot_tree_on_shape`, `plot_matrix_pair`,
  `plot_four_point`.

## Steps

- [x] `cabaret/shapes.py`: branched, ring and two-lobe toys. fTetWild
      unions the overlapping parts into one closed body, so `manifold3d`
      isn't needed.
- [x] Notebook 08 first (the centrepiece), with its viz helpers
      (`use_style`, `PALETTE`, `plot_matrix`, `tree_layout_3d`,
      `plot_tree_3d`) and `reduce.join_steps`, `reduce.membrane_fingerprints`.
- [ ] Notebook 07.
- [ ] Notebook 09.
- [ ] Notebook 06 (or fold into 07).
- [ ] Each notebook runs in under 2 minutes; README lists the series.

## Done when

- Notebooks 06–09 run top to bottom in a fresh kernel, each in under
  2 minutes, and each method step has a figure a newcomer can follow.

## Open choices for review

Approved as drafted: four notebooks, numbered 06–09. `schemdraw` is still
undecided; it is only needed for notebooks 07 and 09.

## Notes

- **The branched toy has four heads**, not the Y with three in the draft:
  a second junction gives neighbor-joining more to do.
- **Toy meshing:** edge 0.06 µm, envelope 0.01 µm (the thinnest tube has
  radius 0.06 µm). At 0.05/0.005 the two-lobe toy took 396 s to mesh; at
  0.06/0.01 it takes about 32 s. Notebook 08 runs in 118 s the first time
  (three toy meshes, plus the cached TS1 mesh) and in about 25 s after.
- **Toy results (notebook 08):** tree fit 0.2% (branched), 8.2% (ring),
  3.8% (two lobes). Neck-clamped matrix error 0.4%, 7.7% and 4.6%.
- **Neighbor-joining with four clusters** gives Q ties in pairs, so the
  notebook shows only the first three steps.
- **Fingerprints:** a global 2D projection hides heads of the same lobe,
  so the notebook projects each lobe separately, keeping the neck at the
  origin (uncentred SVD).
- **Figures are checked by rendering them**: the notebook runs as a script
  with `plt.show` and `Plotter.show` patched to save PNGs (nbconvert is not
  installed).
