# Decisions

A short log of design choices, new dependencies and changes of direction. Newest first.

## 2026-12-18: Pixel size is 5.03 nm (D-5)
**Context:** cabaret converted the owl data with 5 nm per pixel
(0.005 µm), while the Python neuromesh's point reader uses 5.03 nm. The
published imaging resolution is 5 nm × 5 nm × 70 nm.
**Decision:** The user settled the mesh's pixel size at **5.03 nm
(0.00503 µm per pixel)**, matching neuromesh. cabaret uses it for
`cell.obj`, the neuromesh outputs and the `TS*` spine files, which share
one pixel coordinate frame (`data/README.md`): giving them different
scales would misplace a spine relative to the cell by about 0.36 µm at
60 µm from the origin. The change is 0.6 % in length, 1.2 % in area and
1.8 % in volume. MASCAF's plotting code defaults to 5 nm per pixel for
the same spines; that is a default, not a measurement, and is left to
MASCAF. Past plans (003, 008, 011) keep the numbers they recorded at
0.005. The results saved inside the notebooks were made at 0.005 and
are stale until the notebooks are rerun. The tetrahedral mesh cache was
keyed by file name only, and its 10 % volume check would not catch a
1.8 % change, so `tetrahedralize_cached` now stores a hash of the surface
as given (in µm, so it covers the scale) and of the meshing settings
with each mesh, and rebuilds when they differ. Meshes cached before this
have no hash and are rebuilt. The refined mesh of
`scripts/ts1_mesh_convergence.py`, saved outside `tetrahedralize_cached`,
carries the key of the mesh it was refined from plus `:refined`, and is
rebuilt in the same way.

## 2026-12-18: Whole-cell SWC from the Python neuromesh partition (plan 014)
**Context:** The user approved a plan (D-2 of the neuromesh Session) to
partition `cell.obj` with the Python neuromesh, guided by the labelled
synapse points, fit a cabaret model to each part and stitch the fits into
one SWC for the whole cell. cabaret read only the old neuromesh-cgal
output (`.seg`, plan 013).
**Decision:** The choices that affect cabaret:
1. **Where the work lives:** in cabaret, following plan 012 (C fit, D
   export, E assembly). neuromesh stays a partitioner and needs no
   changes. Plan 014 adds the reader (`cabaret.neuromesh.load_neuromesh`),
   which plugs into the existing `part_graph`, `Partition`,
   `component_surface` and `cap_attachments` instead of a parallel API.
   The `.seg` path is unchanged. Rejected: a new glue package, or fitting
   inside neuromesh (both would duplicate cabaret's FEM and fitting).
2. **Thin slice first:** soma, one dendrite and its spines, end to end to
   one stitched SWC, checked with plan 012's exact test; then all parts.
3. **Attachment = cap electrode:** one equipotential electrode per
   junction cap. Each part's tree is rooted at the cap toward its parent
   (`ComponentSurface.root`), and stitching joins a child's root node to
   the parent's matching cap node at the junction point. Rejected: a
   nearest-node geometric join.
4. **SWC option (b) plus a sidecar** (open question 7): each fitted edge
   gets an effective radius and length matching both κ and membrane area,
   nodes at compartment centroids; a `.json`/`.npz` sidecar per part holds
   the exact values. The stitched SWC is a tree.
5. **Contacts** (neuromesh junctions outside the attachment tree) are
   written as MASCAF-style cycle-break lines in the SWC header and in the
   sidecar, so a simulator can add them back. Rejected: dropping them.
6. **Soma both ways** (one compartment with access resistances, and a
   tree; keep the better, as plan 012 C says). **Spines without points**
   (`spine NP<n>`) are fitted like the others, with their junction port
   plus coverage sites; the synapse-site sampler (012 B) stays out of
   scope.

**Units:** neuromesh writes the input's units (pixels for the owl data).
`load_neuromesh` requires `scale` (µm per unit) as a keyword with no
default, so pixels and µm can't mix silently. (The pixel size itself was
settled later the same day; see the entry above.)
**Junction normals** in a neuromesh part graph point from parent into child
(neuromesh's convention), unlike the lower-to-higher part convention of the
`.seg` graph; each edge records `parent` and `child`.
**Components hang from one attachment** (from choices 3 and 5): in a
neuromesh part graph, a component must be connected through attachment
junctions only, and a contact never justifies merging two parts
(`segmentation.links`, used by `check_partition` and `merge_by_area`).
A component is then one connected piece of the attachment tree, entered
by exactly one attachment, so it has one parent and one root cap, the
stitched SWC stays a tree, and every contact stays a cycle-break line.
`component_surface` raises if a hand-made partition breaks this. Rejected:
treating contacts as adjacency, as for `.seg` graphs. On the real cell a
spine–spine contact then put two attachment branches into one component
at a 200 µm² budget, and the root cap was chosen silently (PR #1 review).
(The 2026-11-30 entry below names a "plan 014" that was never committed;
this plan takes the number.)

## 2026-12-01: Declare direct dependencies
**Context:** `networkx`, `pandas`, `jax` and `cycler` were imported by the package, and
Pillow by a script, but came in only through other packages.
**Decision:** Declare the first four as dependencies and Pillow as a dev dependency.
Nothing new is installed.

## 2026-11-30: Location-free cable comparison; inside-out surfaces are flipped (plan 014)
**Context:** Comparing toric_spines_sim's MASCAF cables with the FEM. Synapse
ports brought in placement error and a placeholder patch size. Meshing five
spines for it failed intermittently: their surfaces are inside-out, and
fTetWild then returned almost no tetrahedra in 9 of 18 runs (0 of 18 when
flipped), which was cached silently.
**Decision:** Compare whole-spine properties only (spatial modes, uniform
injection, membrane area, neck-to-neck resistance), at low mesh resolution
first. toric_spines_sim graphs are exported from its own environment, so
cabaret gains no dependency. `tetrahedralize` flips inside-out surfaces and
raises if the volume changes by more than 10%, for cached meshes too.
**Pinch points:** some handles of the raw meshes are pinch points, which are
not morphology and are rightly absent from the cables. Whether they affect
the FEM is open (plan 014, step 2).

## 2026-11-03: Components from face labels, capped by fans (plan 013)
**Context:** The whole-cell model needs the cell split into components
whose grouping can vary, each a closed surface with its interfaces marked.
**Decision:** `cabaret.segmentation` works from the segmenter's per-face
labels and SDF only. Interfaces are loops of edges between differently
labelled faces; any connected grouping of parts is closed by fanning each
open loop from its centroid. neuromesh's own capped part OBJs are not used,
since their caps exist only between its parts. Groupings must be connected,
so plan 012's "k spines per component" became `merge_by_area`, a greedy
merge of adjacent components up to a membrane budget. The thin/thick cut is
median SDF 0.1, not neuromesh's 0.0305, which would call TS48's part a
dendrite. No new dependencies (networkx, trimesh, numpy). The axon is not
identified: the user judged the thin, smooth processes first ranked as
candidates to be spines, and pointed to the primary process with the
fewest spines (part 1). `axon_candidates` now ranks primary processes by
spine density, and the model is built with and without part 1 as the axon.

## 2026-11-03: Scope of the whole-cell model (plan 012)
**Context:** The next goal is one effective model of the whole cell,
assembled from fitted components of the neuromesh segmentation, simulated
with Na/K channels and later fitted to recordings.
**Decision:** Partitions have two sweep axes of equal standing: cabaret
groups neuromesh parts into components, and neuromesh runs with different
parameters. All 76 spines use their `cell.obj` tracing; the TS meshes only
measure tracing sensitivity. The soma is reduced both as one compartment
with access resistances and as a tree, and the better one is kept. Axon
sharing across spines has no data and is swept as a scenario parameter.
Na/K channels go on the soma and the axon, whose process must first be
identified in the mesh. The ephys data (in vitro current steps, in vivo
intracellular) are not from the reconstructed cell, so fitting to them is
population-level. Rejected: substituting TS meshes into the cell (mixed
tracing quality, extra grafting).

## 2026-10-26: Toy shapes for the method notebooks (plan 011)
**Context:** The method notebooks need small shapes whose electrical answer
is known (a branched tree, a ring, two lobes), built from tubes and balls.
**Decision:** A new module, `cabaret.shapes`, builds them as overlapping
closed primitives and lets fTetWild mesh their union. No boolean library is
needed; `manifold3d` was the fallback and was not added. Toy meshes use
edge 0.06 µm and envelope 0.01 µm, which is about 10× faster than
0.05/0.005. They are cached in `data/cache/`, named by shape and settings.
`reduce.join_steps` replays neighbor-joining step by step for illustration
only. `fit_tree` still uses Biopython. A fixed, colour-vision-checked
categorical palette (`viz.PALETTE`, `viz.use_style`) is used for the method
notebooks' figures.

## 2026-10-26: Long studies run as scripts; notebooks load saved results
**Context:** Notebook 05 (TS1 mesh convergence) needs tens of minutes of
solves on fine meshes, plus about 40 minutes to mesh at 0.05 µm the first
time. Notebooks are demos and should stay short.
**Decision:** A new top-level `scripts/` folder holds long-running studies.
Each script takes paths as arguments and saves results to `data/cache/`.
`scripts/ts1_mesh_convergence.py` does notebook 05's meshing and solves, and
the notebook loads its `.npz`. The study code is TS1-specific and runs
once, so it stays in a script rather than in the package. The notebook
rules (`notebooks/AGENTS.md`) now cap a notebook at a few minutes of
compute.

## 2026-10-26: Demo notebooks stay on the 0.2 µm mesh (plan 008)
**Context:** On the 0.05 µm mesh, notebook 03 took 53 minutes and notebook
04's first working cell took 42 minutes, mostly in the complex sparse LU at
100 Hz and 1 kHz (about 17 minutes each).
**Decision:** Reverses the entry below. Notebooks 02–04 use the 0.2 µm mesh.
At this stage larger errors are fine as long as they are explained and
convergence is shown. Notebook 05 shows the 0.2 µm mesh is about 1% off.
Notebook 03 reports that the tree's roughly 3% error is the same against
the 0.05 µm FEM (3.0% against 2.8%). Demo notebooks should not need more
than about 5 minutes of compute. Heavy studies go into scripts or are run
later, with saved results.

## 2026-10-25: TS1 reference mesh is the 0.05 µm fTetWild mesh (plan 008)
**Context:** The mesh study (notebook 05) showed the 0.2 µm mesh used in
notebooks 02–04 reads spine-local input resistance about 1.1% low (4.1% at
worst) and the neck-clamped port matrix 1.1% off, against a 0.05 µm mesh.
That is not small next to the tree's 2.8% floor. Two fine meshes (0.05 µm,
and the 0.2 µm mesh refined uniformly) agree to 0.34% median.
**Decision:** TS1's reference is the fTetWild mesh at edge 0.05 µm,
envelope 0.005 µm (154k vertices), in notebooks 02–04. Remeshing was
preferred over uniform refinement because it tests the whole meshing step,
surface included, rather than resolution alone. Both stay within the same
envelope (area change −1.04% at 0.05 µm, −0.80% at 0.2 µm). Cost: about
40 minutes to mesh (cached) and slower FEM solves. `load_toric_spine`
keeps its 0.2 µm default, so callers choose the resolution explicitly.
Rejected: the uniformly refined 0.2 µm mesh (3 s to build, same answers to
0.3–0.4%).

## 2026-10-25: General reference builder; toric spines as a research module (plan 009)
**Context:** cabaret should work for anyone with a 3D reconstruction, not
only for toric spines. `graft.load_spine` and `TSSpine` mixed the general
steps (mesh → FEM → electrodes → sites) with the TS dataset's file
conventions and spine/neck/AZ vocabulary.
**Decision:** The core gets `cabaret.build_reference` and
`ReferenceModel`: any closed surface, with **attachments** (FEM node sets,
or a function of the mesh that finds them) and optional site points.
`graft` speaks of regions and attachments (`region_parts`,
`attachment_contacts`). Toric-spine specifics live in the research module
`cabaret.toric` (`load_toric_spine`). Fields are renamed (`spine` →
`network`, `model` → `fem`, `neck_*` → `attachment_*`, `az` → `sites`).
Clean break with no aliases, since nobody else uses the package yet.
Research modules for our own projects sit beside the general core.

## 2026-10-25: Loops in jaxley through dummy compartments (plan 007)
**Context:** In jaxley 0.14 an extra compartment edge has no conductance of
its own: its resistance is one end's `resistive_load_out` plus the other
end's `resistive_load_in`, and our export already uses `resistive_load_in`
for each parent edge. jaxley's default `jaxley.dhs` solver returns wrong
voltages for a looped cell without any warning.
**Decision:** `to_jaxley(..., loops=...)` gives each loop a–b a dummy
compartment without membrane under a, holding R/2 in its
`resistive_load_in`, and `close_loop` joins it to b with an edge oriented to
use that same load. `jaxley_io.integrate` forces `jax.sparse` for looped
models and refuses other solvers. This matches a cabaret ring to 3e-8 and a
Kron-reduced FEM torus to 2e-6. Rejected: forking jaxley to give edges
their own trainable conductance (1–2 weeks plus upkeep on each release); an
upstream issue asking for public loop support is drafted instead.

## 2026-10-23: Package named cabaret
**Context:** The name should describe the core method, fitting resistor
trees to a FEM reference, rather than any one input format.
**Decision:** The package is `cabaret` (Cable Approximation by REsistor
Trees), with `import cabaret as cb`. `cabaret` is taken on PyPI by an
unrelated package, so the distribution name is `cabaret-neuro`.

## 2026-10-23: Design split into chapters; FEM physics written up
**Context:** `docs/design.md` had grown to about 1,100 lines, mixed
implemented and proposed material, and had no detailed account of the FEM
physics the whole method rests on.
**Decision:** The design now lives in `docs/design/`: a README (goal,
terminology, principles, scope, pipeline with status) and one chapter per
topic. The new `fem-reference.md` derives the reference model (governing
equations, Robin membrane condition, weak form, P1 + lumped mass, the
resistor-network view, solvers, ports and electrodes, validation, limits).
Each chapter marks what is implemented and what is a proposal, with TS1
numbers from plans 003–006. Open-question numbers 1–24 are kept.
`docs/design.md` remains as a pointer with an old-section → chapter map.

## 2026-10-23: Fit in our own JAX solver, export to jaxley (plan 006)
**Context:** The reduced model must run in jaxley, and it has to be fitted
to FEM targets in the frequency domain (port impedance at DC, 100 Hz and
1 kHz). jaxley simulates in time and has no impedance output, and there are
no FEM time-domain targets beyond what we generate ourselves.
**Decision:**
- Fit with a small dense differentiable port-impedance solver in JAX
  (`cabaret.fit`). Add `optax` for Adam.
- Export the fitted tree to jaxley (`cabaret.jaxley_io`): one compartment
  per node; edge resistance in `resistive_load_in`; branch-point load 1e-6;
  membrane via `area`.
- Verify the export against cabaret transients (`simulate_current`).

Rejected: fitting through jaxley's time-domain simulation (slower; needs
transient targets, and frequency-domain targets are complete for linear
networks).

## 2026-10-23: PSD area is a literature-based guess; biology deferred
**Context:** Real PSD areas won't be available (the DAB fill hid them). The
user chose not to ask the experts for now, and to keep the focus on the core
modelling goals.
**Decision:**
- Keep 0.05 µm² per synapse patch as a literature-based guess (mammalian
  spine synapses average about 0.04 µm²; Schikorski & Stevens 1997).
- Do uncertainty quantification later (`lognormal`, `area_sweep`).
- Expert questions are pinned in `docs/questions-for-experts.md`.
- Synapse biology (AMPA/NMDA, inhibition, ephys calibration) is deferred.
- Recorded: neck points are approximate.

## 2026-10-23: Tree fitting with Biopython neighbor-joining + NNLS (plan 005)
**Context:** Tree realization needs a tree topology from port distances,
plus non-negative branch resistances.
**Decision:**
- Add `biopython` for `DistanceTreeConstructor().nj` (topology only). It is
  pure Python and standard.
- Refit branch resistances with `scipy.optimize.nnls` over all port pairs,
  because neighbor-joining can return negative branch lengths.

Rejected: scikit-bio (heavier compiled dependencies for the same algorithm);
hand-written neighbor-joining.

## 2026-10-23: Neck ports from contact with the cell mesh
**Context:** The TS meshes have no cut face at their neck points: the
points sit on the spine surface, and plane cross-sections were unstable.
The user chose to define the attachment from the whole-cell mesh.
**Decision:**
- The neck port is the TS spine region inside a parent part of the
  segmented cell, or within 0.2 µm of one (tracing-mismatch tolerance),
  within 3 µm of a neck point.
- Its FEM nodes are tied into one electrode (`add_electrode`, couplings of
  1e4 µm), with their membrane removed.
- Spine parts are those at least 50% covered by the TS mesh. Vertex-vote
  rules misclassified parents.
- Added `rtree` (trimesh closest-point and polygon queries).

Rejected: plane cuts through neck points (unstable); a placeholder neck patch
(it produced a spurious "intrinsic maximum" effect in plan 003); `shapely`
and `mapbox-earcut` (only needed for capping plane cuts).

## 2026-10-23: No sink; isolated-spine multiports; neuromesh outputs
**Context:** The Arbor suite attached a large sink to each spine so the
sink's voltage could be read under many inputs. cabaret's goal is a reduced
spine that behaves like the real one wherever it is attached. The TS
meshes were traced separately from `cell.obj`. The user's neuromesh-cgal
(C++/CGAL) already segments the cell into 91 capped, watertight parts.
**Decision:**
- Spines are fitted as **isolated multiports**: synapse ports plus neck
  port(s) at the cut face, with the cap membrane removed. There is no sink
  and no parent placeholder. Multiport composition makes this exact for any
  parent.
- The parent is attached at grafting time, with the junction spreading
  resistance on the parent side.
- In-situ validation swaps the cell's own version of a spine for the TS
  multiport at a neck cut.
- The two tracings of each spine give a tracing-variability measure.
- cabaret reads neuromesh-cgal outputs (sidecars and part meshes), copied
  into `data/neuromesh/`, instead of reimplementing or wrapping the C++.

Rejected: keeping a parameterized sink, whose placeholder values leak into
results; fitting against the cell's coarser spine versions only;
reimplementing SDF segmentation in Python.

## 2026-10-23: Terminology, placement sensitivity, generative spine model
**Context:** The user asked for unambiguous terms instead of
"teacher/student". Tree realization assumes known PSD locations, which the
user expects to matter. High-resolution morphology is scarce (one whole cell
with 76 spines, plus 9 processed spines), and the long-term network model
needs synthetic cells.
**Decision:**
- Terminology: **reference model** (FEM) and **reduced model** (the jaxley
  cable model fitted to it), used throughout the design docs. Earlier log
  entries are reworded to match.
- Placement dependence is measured, not assumed away, in three ways:
  impedance spread under jittered and re-drawn synapses; the transfer error
  of a fixed reduced model on new sites; and convergence of a
  placement-agnostic port basis.
- Every fitted spine is saved as a **port model** (ports, tree, Z(f),
  metadata), so that a later generative model can sample spines in tree
  space, which is valid by construction. The generator itself is deferred.

## 2026-10-23: Visualization stack (plan 002)
**Context:** FEM solutions on odd shapes like TS1 need to be seen, not just
summarized.
**Decision:** Use PyVista for 3D. It is already installed through
pytetwild, it is VTK-based, and it handles slices, isosurfaces, streamlines
and off-screen rendering. Add `matplotlib` for profiles and traces. Fields
export to `.vtu` for ParaView. Rejected: plotly (slow on large meshes, no
volume filters); matplotlib 3D (slow, poor depth sorting); napari
(voxel-oriented).

## 2026-10-23: Tree realization of loops by default
**Context:** jaxley loops need a private-API workaround and give up the fast
tree solver. But the goal is electrical equivalence, not geometry. Inside an
electrically small spine, behaviour at the ports is set by port resistance
distances. A tree with membrane-less internal nodes reproduces those exactly
when they satisfy the four-point condition, and always for three ports.
**Decision:** By default, represent loops by the best-fitting tree with
internal nodes (neighbor-joining, then non-negative least squares) on FEM
port resistance distances. A loopiness index (four-point violation) decides
where literal loops are needed. Those fall back to the extra-edge workaround.
The complexity analysis reports tree-only and looped fronts, and their gap
measures the electrical value of loops. Rejected: always using literal loops
(private API, slower solver); breaking cycles MASCAF-style without
compensation (loses the coupling).

## 2026-10-23: Add jaxley; close loops by extra compartment edges
**Context:** The reduced model must be a jaxley model, and toric spines need
loops. Probing jaxley 0.14.0 showed three things. Gap-junction synapses
can't carry axial-strength couplings (explicit, unstable). Extra
compartment edges solved with `jax.sparse` are exact. Membrane area can be
set independently of radius.
**Decision:** Add `jaxley` (pinned `>=0.14,<0.15`, since the loop workaround
touches the private `_comp_edges`). Loops are closed by appending
compartment-to-compartment edges and using the `jax.sparse` voltage solver.
This is wrapped in one cabaret function so it can be swapped out if
jaxley adds official support. Rejected: gap-junction synapses (unstable);
our own JAX solver as the reduced-model simulator (it would lose jaxley's channel library
and community).

## 2026-10-23: FEM reference model and jaxley reduced model; jaxley is the target simulator
**Context:** The long-term goal is population simulations (100+ neurons) of
barn owl neurons with toric spines. FEM is too expensive at that scale. TS1
alone has 25 synapses from 10 axons, so spine structure plausibly matters,
but how much is unknown. The earlier Arbor suite (jmrfox/toric_spines_sim)
was long and quirky. jaxley is used in the user's group and gives gradients.
**Decision:** The FEM model is the reference, and a jaxley cable model is the reduced model fitted to it.
The field-based reduction provides topology and initialization. Gradient
fitting through jaxley against FEM targets is a core step of every loop
iteration (open question 6 answered). The output is a Pareto front of error
against compartment count. A dedicated "effective complexity" analysis
(rank of the FEM site-impedance matrix) measures how many compartments a
spine needs for each target behaviour. jaxley expressiveness becomes a hard
constraint. Rejected: parameters taken purely from solved fields with no
optimization; one fixed-size model per cell.

## 2026-10-21: Dependencies for the FEM reference (plan 001)
**Context:** Plan 001 needs mesh I/O, tetrahedralization, P1 assembly and
sparse solves.
**Decision:**
- `trimesh` for mesh I/O and test shapes;
- `scikit-fem` for P1 stiffness assembly (BSD), instead of hand-rolled
  assembly;
- `scipy` for sparse LU and ARPACK;
- `pytetwild` (fTetWild, MPL-2.0) for tetrahedralization, robust to messy
  input;
- `pyvista` only because pytetwild imports it unconditionally (it brings in
  vtk).

Rejected for now: TetGen (AGPL, fragile on bad input). Revisit making the
mesher an optional extra if the vtk dependency becomes a problem.

## 2026-10-21: Iterative compare-and-refine loop
**Context:** One reduction pass may be wrong in places only a comparison
reveals. The user proposed iterating: sample sites, reduce, export a
temporary result, compare, then use what was learned to sample and reduce
again.
**Decision:** Add a `Refiner`, combining greedy sampling (as in reduced-basis
methods) with error-driven marking (as in adaptive mesh refinement). Sites
have roles: `fit` (grows), `probe` (measures error) and `test` (locked at the
start, used once at the end). Each iteration exports to `iter_k/`. The loop
supports automatic `run()` and interactive `step()` with user-injected sites.
It stops on tolerance, budget or stagnation. Rejected: a single pass with no
feedback; scoring on the sites the loop selected (optimistic).

## 2026-10-21: Tetrahedral FEM as the reference; voxels only as input
**Context:** Voxels were chosen on the assumption that a 3D reference would
be easier on voxels. In fact, the toric-spine data is meshes, voxelization
loses thin necks (BF), and tetrahedral FEM was already BF's ground truth.
P1 FEM with lumped membrane mass is itself an electrical network on mesh
vertices.
**Decision:** The pipeline is load → closed surface mesh → tetrahedralize →
FEM reference (a `CompartmentGraph` on vertices) → reduce. Voxel input is
converted to a surface (marching cubes + smoothing). The voxel finite-volume
model is dropped from the core. Sites become patches of surface triangles.
fTetWild (MPL-2.0) is the default mesher, and TetGen (AGPL) is optional.
Rejected: keeping two reference models; voxel-only processing. New risks
(mesher fidelity at necks, element quality) are tracked in the design docs (`design/open-questions.md`).

## 2026-10-21: Activation patterns shared across backends
**Context:** Validation needs standard stimuli anyway. Toric-spine questions
(e.g. synchronous input from one axon) need conductance synapses, whose
summation is nonlinear. The strongest test of an effective model is the
same inputs driving the reference and the reduction.
**Decision:** Add a thin, data-first `ActivationPattern` (site, time, weight,
plus a `SynapseModel`), with samplers using `rng` and placeholder kinetics
labelled as such. Patterns are defined on sites and applied unchanged to
jaxley, the cabaret solver, the voxel reference and FEM. Reference transients
reuse one factorization with low-rank (Woodbury) synapse updates. Rejected:
(a) leaving all stimulation to user code, since references and reductions
would then not share inputs; (c) a full protocol and analysis suite, which
is scope creep into a simulation framework.

## 2026-10-21: Placeholder PSD area
**Context:** Synthetic sites need an area until real PSD areas arrive. The
area affects local input resistance (spreading term), resolution, packing and,
possibly, synaptic strength.
**Decision:** The default is `fixed(0.05 µm²)`, labelled as a placeholder
everywhere. `lognormal` is opt-in with user-supplied parameters, and an
`area_sweep` scenario measures sensitivity. Rejected: shipping rodent
literature lognormal parameters as defaults, since toric spines may differ
and the defaults would look like data.

## 2026-10-21: Sites as first-class objects, with a sampling system
**Context:** The truly 3D parts (toric spine heads and loops) are the main
interest, and a small model there can only be exact with respect to chosen
inputs. Real synapse data (positions, PSD areas, presynaptic axon IDs, in the
mesh frame) exists but must be requested. Synapse placement may correlate
with morphology.
**Decision:** Add a `SiteSet` (membrane patches with area and labels) that
real data and samplers both produce. Samplers: uniform, Poisson-disk,
feature-weighted, clustered by axon, and landmarks, with an empirical sampler
later. Reproducible TOML `Scenario`s serve both development and user
exploration. 3D regions are reduced by port-based Kron reduction, with model
size chosen from randomized probing. Placement analysis runs on the reference
model against sampled null models, never on a reduced model fitted to the
same sites. Alternative rejected: waiting for real data before building the
site-dependent stages.

## 2026-10-21: Effective (electrical) cable models, not geometric fitting
**Context:** The user clarified the goal. cabaret should produce cable models
that are electrotonically equivalent to the voxel data, not geometrically
close to it. A geometric route (skeleton + radius fitting) would rebuild
MASCAF. The BF voxel study showed that a voxel finite-volume model is an
accurate electrical reference for thick parts and fails at thin necks. BF's
comparisons against MASCAF are set aside: the user suspects errors in that
evaluation, and we will re-evaluate MASCAF ourselves.
**Decision:** This replaces the first draft below. TEASAR/kimimaro
skeletonization is dropped from the core. The voxel finite-volume model is
the electrical reference. The cable model (`MorphologyGraph`, loops allowed)
is obtained by coarse-graining that model: a potential-field partition, with
conductances derived from flux. jaxley is used for simulation, validation and
differentiable refinement. SWC export keeps MASCAF's cycle-breaking header
convention. The proposed method and alternatives (pore-network partition,
Kron reduction) are in `design/reduction.md`.

## 2026-10-21: First draft of the design (superseded)
**Context:** The design template was empty. The user described the pipeline
as load → voxelize → cable model → SWC.
**Decision:** Every input goes through a common `VoxelGrid` (binary volume
with voxel size and origin, in µm). The cable model is a `networkx` graph
with node radii. SWC writing is implemented in cabaret, with navis/NeuroM
used only to validate the output. Skeletonization is delegated to `kimimaro`
(TEASAR), with `scikit-image` + `skan` as the simple fallback. Rejected for
now: mesh-native skeletonization (skeletor/CGAL), because it would bypass the
voxel stage that the other input types need.

<!--
## YYYY-MM-DD: <decision>
**Context:** why this came up.
**Decision:** what we chose, and which alternatives we rejected.
-->
