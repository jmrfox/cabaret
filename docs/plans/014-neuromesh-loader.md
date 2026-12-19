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
- **Components hang from one attachment.** In a neuromesh part graph a
  component must be connected through attachments only; a contact never
  joins parts into one component (`segmentation.links`, used by
  `check_partition` and `merge_by_area`). Each component is then a
  connected piece of the attachment tree with exactly one entering
  attachment (none for the soma's), so its root cap is unique and the
  component-level model stays a tree, with contacts as cycle-break edges.
  This follows from the approved plan D-2 (each part's tree rooted at the
  cap toward its parent; the stitched SWC is a tree; contacts become
  cycle-break lines). `component_surface` also raises `ValueError` when
  more than one attachment enters a component, in case a partition was
  built by hand.
- `ComponentSurface` gains `cap_faces` (each cap's faces in the surface),
  `junctions` (neuromesh junction id per cap) and `root` (the cap on the
  attachment toward the soma, where the tree is rooted).
- **Units:** `scale` (µm per file unit) is a required keyword, so pixels
  and µm can't mix silently. Lengths scale by `scale`, areas by `scale²`,
  volumes by `scale³`, including junction records and point positions.
  For the owl data it is 0.00503 (5.03 nm pixels, the user's decision D-5
  of 2026-12-18; cabaret used 0.005 before).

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
- [x] Review round (PR #1): components connected through attachments only
      (`links`), with a test of a contact between two attachment branches;
      the pixel size switched to 0.00503 µm everywhere; `distance_nm`
      recomputed; `log` documented as file units; caps checked on reading
      against their junction's parts.

## Done when

- The real run loads with an attachment tree rooted at the soma, every cap
  found in its OBJ with its area matching `junctions.json`, and every part
  surface watertight.

## Notes

- **Pixel size:** settled at 5.03 nm (0.00503 µm), the value neuromesh's
  point reader also uses (`DEFAULT_PIXEL_NM`). cabaret used 5 nm before;
  the change is 0.6 % in length, 1.2 % in area and 1.8 % in volume.
  The results saved inside the notebooks were made at 0.005 and are stale
  until the notebooks are rerun. The tetrahedral mesh cache now stores a
  hash of the surface (in µm) and the meshing settings with each mesh and
  rebuilds on a mismatch, so it can't reuse a mesh made at another scale.
- **Known risk for milestone C: very small caps.** Cap areas go down to
  0.0006 µm² (equivalent radius about 0.014 µm), below `cap_attachments`'
  0.02 µm tolerance and probably below the tetrahedral mesh's resolution.
  Such a cap's electrode may get no FEM nodes, or the nodes of a nearby
  cap. The fitting step should check for empty electrode sets or treat
  tiny caps explicitly. Not checked on the real cell yet.
- The fixture's units are the synthetic neuron's own and are treated as µm
  (`scale=1`).
- **neuromesh's part `area` includes the caps.** `parts.json` gives the area
  of each closed part mesh. The part graph's node `area` is the membrane
  only (`NeuromeshPart.membrane_area`); on the real run the membrane areas
  add up to 4,889 µm², exactly the area of `cell.obj`, against 5,306 µm²
  from `parts.json` (at 0.00503 µm per pixel, neuromesh d7218d4).
- **Real run (2026-12-18, final).** neuromesh main at **d7218d4** (after
  its PR #8, which cuts a spine at its neck and gives a flat base plate
  back to the parent), `neuromesh-partition --input data/cell.obj --points
  Cell_All_AZ_synapse_points.csv --fov-box auto`, 6 min 13 s, all
  neuromesh checks pass. Output kept outside the repository (Pane scratch).
  Loaded with `scale=0.00503` in about 2 s:
  - 112 parts: 1 soma, 7 dendrites, 104 spines (22 without points,
    `spine NP<n>`; 4 made from tunnels, `spine H<n>`);
  - 151 junctions: 111 attachments forming a tree rooted at the soma
    (part 0), and 40 contacts (24 dendrite–spine, 15 soma–spine, 1
    spine–spine);
  - every cap is in both of its parts' OBJs, the two copies are the same
    triangles with one boundary loop, cap areas match `junctions.json`
    to 9e-14 (relative), and cap normals match the junction normals;
    cap areas run from 0.0006 to 48 µm² (median 0.12 µm²);
  - all 112 part surfaces are watertight and their volumes add up to the
    input volume (6,120 µm³) to 1e-9; the membrane areas add up to the
    area of `cell.obj` (4,889 µm²); 111 parts have a root cap. `per_unit`
    gives 112 components.
  - `merge_by_area` at 100, 200 and 1,000 µm² gives 98, 91 and 38
    components. Every component surface is watertight, every component
    but the soma's has exactly one root cap, and the component graph is a
    tree of attachments plus 39, 34 and 15 contacts. Before the review
    round (and at 0.005 µm per pixel), a contact between spines let
    `merge_by_area(200)` put two attachment branches into one component
    (90 components, one with two entering attachments and a silently
    chosen root).
- **Against the earlier run (neuromesh 34e3510, same scale).** Same 112
  parts with the same ids and section names. Two spines changed, and the
  soma took what they lost (+18.78 µm²):
  - `spine TS58` (part 18): membrane 32.35 → 13.71 µm², and its
    attachment cap 11.32 → 0.076 µm². PR #8's base plate went back to the
    soma, as intended.
  - `spine H1` (part 108, a spine made from a tunnel in the soma, about
    20 µm from TS58): membrane 0.44 → 0.31 µm². neuromesh moved 36 soma
    triangles into it instead of 43, and its second link to the soma (a
    contact, 0.37 µm²) is gone, so there is one contact fewer. Its
    attachment cap went from 0.004 to 0.127 µm². This was not expected
    from PR #8; it is probably a knock-on effect of the soma surface
    changing, not checked further.