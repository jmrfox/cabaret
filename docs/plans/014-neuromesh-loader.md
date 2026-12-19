# 014: Read the Python neuromesh partition

**Status:** active (2026-12-18)
**Design sections:** [spines-and-cell.md](../design/spines-and-cell.md),
[implementation.md](../design/implementation.md); roadmap
[012](012-whole-cell-model.md) (feeds milestones C, D and E); decisions.md,
2026-12-18

## Goal

cabaret reads the output folder of the Python neuromesh partitioner
(`parts.json`, `junctions.json`, `parts/part_NNN_<label>.obj`,
`points.json`) into its existing part-graph tools, in µm, with each
junction's cap ready to be an attachment electrode for `build_reference`.
This is step 2 of the whole-cell SWC plan (decisions.md, 2026-12-18).

## Approach

- A new module `cabaret/neuromesh.py` holds the reader
  (`load_neuromesh(dir, scale=...)` → `NeuromeshParts`, with `Junction` and
  `NeuromeshPart` records) and its checks (`attachment_tree`, `contacts`,
  `cap_report`).
- The existing functions take the run in place of a `Segmentation`:
  `part_graph` builds one edge per junction (keyed by junction id, normal
  from parent into child, `kind` attachment or contact) and node `kind`
  from neuromesh's labels; `component_surface` joins a component's part
  OBJs, dropping caps between its own parts; `cap_attachments` works
  unchanged on the caps. `Partition`, `per_part`, `per_unit`,
  `merge_by_area` and `component_graph` work as before. The `.seg` path is
  unchanged.
- `ComponentSurface` gains `cap_faces` (each cap's faces in the surface),
  `junctions` (neuromesh junction id per cap) and `root` (the cap on the
  attachment toward the soma, where the tree is rooted).
- **Units:** `scale` (µm per file unit) is a required keyword, so pixels
  and µm can't mix silently. Lengths scale by `scale`, areas by `scale²`,
  volumes by `scale³`, including junction records and point positions.
  For the owl data it is 0.005, as everywhere else in cabaret.

## Steps

- [x] `load_neuromesh`, `NeuromeshParts`, `NeuromeshPart`, `Junction`.
- [x] `part_graph` and `component_surface` accept a neuromesh run;
      `ComponentSurface.cap_faces`, `.junctions`, `.root`.
- [x] `attachment_tree` (raises unless the attachments are a tree rooted at
      the soma), `contacts`, `cap_report` (each cap in its OBJ against
      `junctions.json`).
- [x] Fixture `tests/data/neuromesh_small` from neuromesh's synthetic neuron
      (`scripts/make_neuromesh_fixture.py`, run in neuromesh's environment);
      `tests/test_neuromesh.py`.
- [x] Check: caps of a fixture spine work as `build_reference` electrodes
      through `cap_attachments`.
- [x] Real run of neuromesh main on `data/cell.obj` with the AZ points and
      `--fov-box auto`; load it and report (Notes).

## Done when

- The real run loads with an attachment tree rooted at the soma, every cap
  found in its OBJ with its area matching `junctions.json`, and every part
  surface watertight.

## Notes

- **Pixel size:** neuromesh's point reader assumes 5.03 nm per pixel
  (`DEFAULT_PIXEL_NM`, used for `distance_nm` and the default z spacing),
  while cabaret uses 5 nm (0.005 µm, `data/README.md`). The loader uses
  whatever `scale` it is given; the 0.6 % difference in length (1.2 % in
  area) is open until the user confirms the pixel size.
- The fixture's units are the synthetic neuron's own and are treated as µm
  (`scale=1`).
- **neuromesh's part `area` includes the caps.** `parts.json` gives the area
  of each closed part mesh. The part graph's node `area` is the membrane
  only (`NeuromeshPart.membrane_area`); on the real run the membrane areas
  add up to 4,831 µm², exactly the area of `cell.obj`, against 5,266 µm²
  from `parts.json`.
- **Real run (2026-12-18).** neuromesh main at 34e3510,
  `neuromesh-partition --input data/cell.obj --points
  Cell_All_AZ_synapse_points.csv --fov-box auto`, 9 min 48 s, all
  neuromesh checks pass. Output kept outside the repository (Pane scratch).
  Loaded with `scale=0.005` in 3–6 s:
  - 112 parts: 1 soma, 7 dendrites, 104 spines (22 without points,
    `spine NP<n>`; 4 made from tunnels, `spine H<n>`);
  - 152 junctions: 111 attachments forming a tree rooted at the soma
    (part 0), and 41 contacts (24 dendrite–spine, 16 soma–spine, 1
    spine–spine);
  - every cap is in both of its parts' OBJs, the two copies are the same
    triangles with one boundary loop, cap areas match `junctions.json`
    to 6e-14 (relative), and cap normals match the junction normals;
    cap areas run from 0.0006 to 47 µm² (median 0.12 µm²);
  - all 112 part surfaces are watertight and their volumes add up to the
    input volume (6,011 µm³) to 1e-9; 111 have a root cap. `per_unit`
    gives 112 components, `merge_by_area(200)` gives 90 (component graph
    cycle rank 35), and a merged 8-part component is watertight.