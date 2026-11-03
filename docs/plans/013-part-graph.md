# 013: Part graph, labels and component partitions (milestone A of 012)

**Status:** done (2026-11-03)
**Design sections:** [spines-and-cell.md](../design/spines-and-cell.md),
[implementation.md](../design/implementation.md); roadmap
[012](012-whole-cell-model.md)

## Goal

From a neuromesh-cgal segmentation of `cell.obj`, build a graph of parts
and their interfaces, label each part (soma, dendrite, spine, axon), group
parts into **components**, and produce one closed surface per component
with its interfaces marked, ready for `build_reference`.

## Approach

Everything comes from three neuromesh files: the segmented mesh, the
per-face segment label (`.seg`) and the per-face SDF (`.sdf`). The capped
part OBJs are not used.
- **Interfaces** are the connected loops of mesh edges whose two faces have
  different labels. Each loop is one interface (two parts can share
  several). Its vector area comes from the oriented loop edges, so no loop
  ordering is needed.
- **Component surfaces** are the faces of the component's parts, with each
  open loop capped by a fan around its centroid. The caps are the
  interfaces. This works for any grouping, so neuromesh's own caps (which
  exist only between its parts) aren't needed.
- **Groupings must be connected** (a component is one body). So instead of
  "k spines per component" (spines on one dendrite aren't connected to each
  other), the knob is **greedy merging of adjacent parts up to a membrane
  area budget**, alongside `per_part` and `per_unit`.

## Steps

- [x] `cabaret/segmentation.py`: `load_segmentation(dir, scale)` →
      `Segmentation` (mesh in µm, labels, SDF, neuromesh parameters).
- [x] `part_graph(seg)` → `networkx.MultiGraph`; nodes: membrane area,
      median SDF, centroid; edges: one per interface loop (vertices, vector
      area, centroid). Check against the partition log (128 loops).
- [x] `label_parts`: soma; thick parts (median SDF above a threshold) are
      dendrites, or soma if small and touching the soma; connected thin
      parts form **units** labelled spine. Check the 7 TS ↔ part matches.
- [x] `axon_candidates`: rank primary processes by spine density (first
      version ranked thin elongated units, which the user identified as
      spines); render them. An `axon=` argument to `label_parts` records the
      choice, and `per_unit` puts it in the recipe.
- [x] Axon: the user's candidate is part 1 (fewest spines); build both
      variants, no axon and `axon=[1]`. Recorded in `data/README.md`.
- [x] `Partition` (part → component, plus recipe): `per_part`, `per_unit`,
      `merge_by_area(max_area)`; checks connectedness.
- [x] `component_surface(seg, partition, c)`: closed surface plus the cap
      vertices of each interface; watertight check on every component of
      `per_unit`.
- [x] Script figures (`scripts/cell_parts.py`): the cell coloured by kind
      and by component, and the axon candidates. The part graph drawing is
      left for the notebook in plan 012 E.
- [x] Tests on a small synthetic segmentation (a capsule split in three).
- [x] decisions.md, plan 012 ticks, ruff, pytest.

## Done when

- `per_unit` on the current run gives watertight component surfaces with
  interfaces, the labels match the 7 known spines, and the axon variants
  are settled.

## Notes

- First look (2026-11-03): 129 loops between 97 part pairs (log: 128;
  some loops have only 3–5 vertices and may be pinch artifacts). Part graph
  cycle rank 7, without counting repeated loops between the same pair.
  Thick parts: soma 2, dendrites 1, 9, 11, 15, 19, small soma pieces 62,
  64, 72, 85. Thin units: 75 (71 single parts, a few multi-part).
- neuromesh's merge log gives `spine_sdf_threshold` 0.0305, but TS48's part
  57 has median SDF 0.032, so the spine/thick cut here uses 0.1.
- **Results (2026-11-03, current run):** 130 loops (pinched loops are split,
  so one more than the 129 edge components; the log says 128), 18 of them
  open arcs where three parts meet. Kinds: soma + 4 pieces (62, 64, 72, 85),
  dendrites 1, 9, 11, 15, 19, 75 thin units. All 7 TS parts are spines.
  `per_unit`: 81 components, all capped surfaces watertight (26 s for all),
  component graph cycle rank 3. `merge_by_area`: 81 / 79 / 30 components at
  50 / 200 / 1,000 µm² (spines only touch dendrites and soma, so small
  budgets change nothing).
- **Axon candidates, first version (rejected):** (1) unit 22/25/37/83, a 22 µm thin, smooth process
  leaving dendrite 11 near its far end (score 5.6, clearly first);
  (2) part 63, a short thin piece on part 19, which is a conical stub on the
  soma cut flat at the volume edge, possibly a hillock (but 19 also carries
  spines). Renders: `data/renders/cell_parts/` (`axon_candidates.png`,
  `axon_zoom.png`). The user: both are spines.
- **Axon candidates by spine density:** part 1 (6 spines, 1.6 per
  100 µm², 26 µm long, thinner: median SDF 0.195), then 9 (2.1), 15 (2.9),
  11 (3.3), 19 (3.9). Part 1 is the smooth upright process in
  `axon_candidates.png`. Its 6 attached units are labelled spines either
  way; on an axon they might be something else (e.g. contacts), which is
  worth checking before milestone F.
- **Cap attachments checked:** a capsule's middle part meshed through
  `build_reference` with `cap_attachments` gives end-to-end resistance
  within 2.4e-6 of r_L·L/A.
- The 75 thin units against 76 known toric spines: not resolved. Some
  units attach to two thick parts (10, 17, 48 touch the soma and a
  dendrite or soma piece).
