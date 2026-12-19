# 012: The whole-cell effective model (roadmap)

**Status:** active roadmap (2026-11-03; A done in plan 013; the Python
neuromesh reader in plan 014, 2026-12-18)
**Design sections:** [spines-and-cell.md](../design/spines-and-cell.md),
[sites-and-scenarios.md](../design/sites-and-scenarios.md),
[generative-model.md](../design/generative-model.md),
[reduction.md](../design/reduction.md),
[open-questions.md](../design/open-questions.md) (3, 7, 9, 13, 14, 18–20, 23)

## Goal

One reduced model of the whole space-specific neuron (`data/cell.obj`),
assembled from fitted components, simulated in jaxley with Na/K channels,
and then fitted to recorded voltages. Partitioning is a parameter, so the
pipeline must run end to end for several partitions and report how the
results change.

This is a roadmap. Each milestone below becomes its own plan (013, 014, ...)
when it starts.

## Where we are

What exists works on **one isolated region with one attachment**: build a
FEM reference (`build_reference`), snap sites, tree-realize, fit
(`fit_tree_model`, neck-clamped loss), export one passive jaxley cell
(`to_jaxley`, loops by dummy compartments). Done on TS1 and toy shapes.

What the whole cell needs that doesn't exist:

| Gap | Why it blocks | Milestone |
|---|---|---|
| A **part graph** of the neuromesh segmentation: which cap of which part meets which cap of which other part, plus a soma / dendrite / spine label per part | components and their interfaces are defined by it | A |
| **Grouping** parts into components (cheap, in cabaret) on top of the neuromesh segmentation (expensive, external) | 76 spines + soma is not the only partition we want | A |
| Components with **several attachments** (the soma has 27 caps; TS3 has 3 necks). Fitting assumes one clamped neck (`_clamp(z, k=0)`, `root_port`) | every non-leaf component has several interfaces | C |
| **Per-component mesh resolution.** One edge length for a spine is far too fine for the soma (4,000 µm³) and dendrite parts | meshing cost | C |
| **Synapse sites on 69 spines without AZ data**, and axon labels on all but TS1 | sites are the fitted ports | B |
| Sites and fitted ports for **soma and dendrites** (no synapse data; port-basis coverage is a proposal) | their components need ports too | C |
| An **export format** (open questions 7, 9) | the deliverable per component | D |
| **Assembly** of many component trees into one jaxley cell, interface to interface; loops at the component level | the whole-cell model | E |
| A **whole-cell reference** to check assembly against | otherwise the assembled model is unvalidated | E |
| **Absolute voltages and active channels.** Exports use `Leak` with reversal 0 (deviations from rest) | HH needs a resting potential and region labels | F |
| **Passive-parameter dependence of the fit.** Trees are fitted at one r_L, g_pas, c_m. Ephys fitting will change these | the effective model may need refitting, or must be shown robust | D, G |
| **Ephys data** (not in the repo) | milestone G | G |

A quick look at the segmentation: 91 parts, 128 unique cut loops, 237
caps. A tree of 91 parts has 90 interfaces, so the part graph probably has
loops (multi-neck spines, dendrite loops). Confirm in A. Part areas: soma
1,476 µm², the next five parts (dendrite trunks) 260–915 µm², median part
13 µm²; total 5,695 µm².

## Milestones

### A. Part graph and component partitions

- [x] `segmentation.part_graph(seg)` (plan 013): read the neuromesh outputs (`.seg`,
      `.sdf`, merge log) and match caps across parts (shared cut loops)
      → `networkx` graph: nodes = parts (area, volume, mean SDF), edges =
      interfaces (cap area, cap centroid). Check edges against the partition
      log (128 loops); report loops.
- [x] Label parts: soma (segment 2), spine (the 76; from neuromesh's spine
      rule or the SDF threshold), dendrite/other. Check the 7 known TS ↔
      part matches (spines-and-cell.md) come out as spines.
- [x] **Find the axon.** The axon initial segment is presumably in the
      mesh, but which process it is isn't known. Rank candidate processes
      leaving the soma (or a proximal dendrite) by axon-like features: no
      spines, thin and nearly constant radius (SDF), unbranched, smooth
      taper. Render the top candidates for the user to confirm; record the
      choice in `data/README.md`. *Done:* the candidate is part 1, the
      primary process with the fewest spines. Unconfirmed, so every later
      milestone runs **two variants: no axon, and part 1 as the axon**.
- [x] `Partition`: a labelling of parts into components plus its recipe
      (saved with every output). Built-in groupings: `per_part` (91),
      `per_unit` (81), `merge_by_area(max_area)`. Components must be
      connected, so "k spines per component" became the area budget
      (decisions.md, 2026-11-03).
- [ ] **neuromesh runs are a sweep axis too**, equal to the cabaret
      grouping: each run lives in `data/neuromesh/<run>/` with its
      parameters (SDF threshold, merge rules) read from its logs, and
      `part_graph` takes the run directory. A partition is then
      (neuromesh run, grouping). Ask the user for 2–3 runs with different
      parameters once A works on the current one. *Partly done (plan
      014):* `load_neuromesh(run_dir, scale=...)` reads a Python neuromesh
      run, and `part_graph` takes it; reading parameters for a sweep and
      the 2–3 runs are still open.
- [x] **Python neuromesh output** (plan 014): `parts.json`,
      `junctions.json` and the closed part OBJs into the part graph
      (attachments are a tree rooted at the soma, contacts are extra
      edges), with each junction's cap as an electrode face set and the cap
      toward the parent marked as the root. The whole-cell SWC plan
      (decisions.md, 2026-12-18) builds C, D and E on this.
- [x] One closed surface per component: the component's faces with each
      open loop fan-capped (`component_surface`, `cap_attachments`).

### B. Synapse generative model (sites for all spines)

Data available: AZ points on 7 spines (25, 6, 46, 23, 18, 8, 5), axon
groups on TS1 only (10 axons: 8, 4, 4, 2, 2, 1, 1, 1, 1, 1), Sanculi et al.
(AZ count vs area r² = 0.73, about 0.81 AZ/µm²), PSD area placeholder
0.05 µm².

- [ ] Counts: AZ count against spine membrane area on the 7 spines,
      compared with the paper slope. Choose Poisson or negative binomial
      with a log-area predictor, or the paper rate with our dispersion.
- [ ] Locations: test on the 7 spines whether AZ density depends on a few
      membrane features (geodesic distance from the neck, local thickness
      from SDF, curvature) against the uniform null (extends notebook 02).
      If no feature is clearly predictive, use uniform on the spine head
      (excluding the neck region) with a minimum geodesic spacing.
- [ ] Axons: a clustered sampler (`clustered` in sites-and-scenarios.md):
      synapses per axon from TS1 plus paper statistics, cluster scale
      fitted to TS1's same-axon geodesic distances.
- [ ] Cross-spine axon sharing (does one axon contact several spines?):
      no data, so it is a **scenario parameter that is swept**, from
      independent per spine to strongly shared (e.g. a pool of axons, each
      spine's axons drawn from it with a sharing probability). It doesn't
      change the passive fits (sites are the same), only which sites fire
      together in F.
- [ ] Real AZs on the cell's spines: snap the 7 spines' AZs (TS frame,
      same coordinates) onto their `cell.obj` parts and report the
      distances. Use them where they snap within tolerance; otherwise those
      spines get sampled sites and the AZs only fit and test the generator.
- [ ] `Scenario` TOML with seed; every component's sites come from one
      scenario.
- [ ] Leave-one-spine-out check on the 7: does the sampler reproduce counts,
      spacing and port-matrix statistics (input resistance, loopiness)?

### C. Fitting components with several interfaces

- [ ] `build_reference` with several attachments per component (already
      takes a list) and a per-component edge length chosen from the thinnest
      structure (SDF), cached as now.
- [ ] Very small interface caps (down to 0.0006 µm² in the Python
      neuromesh run, plan 014) may get no FEM nodes in `cap_attachments`:
      check for empty electrodes, or treat tiny caps explicitly.
- [ ] Ports = interface electrodes + sites. Dendrites get coverage sites
      (`sample_uniform`, K chosen by a port-basis convergence check).
- [ ] **Soma both ways, compared:** BF's one compartment + access
      resistances to each interface (from FEM), and tree realization over
      interfaces + coverage sites. Keep the one that meets the error target
      with fewer compartments; record it in decisions.md (closes open
      question 3).
- [ ] Generalize the fit loss to clamp all interfaces (`_clamp` on a set
      of ports), and the tree root to a chosen interface (the one toward the
      soma in the part graph).
- [ ] Run on all components of `per_part`; table of compartments and error
      per component. Use plan 010's speedups if the dendrite components are
      slow.

### D. Export: SWC plus sidecar

- [ ] Settle open questions 7 and 9. *Option (b) with a sidecar, contacts as
      MASCAF cycle-break lines, chosen 2026-12-18 (decisions.md); not built
      yet.* Proposal: SWC with option (b)
      (effective radius and length matching both κ and area), node positions
      at compartment centroids, tree only (component-level loops go in the
      sidecar). Header: format version, component id, parent component,
      interface ids and positions, partition and scenario names, passive
      parameters, fit error, git commit, sidecar file name.
- [ ] Sidecar (one `.json` + `.npz` per component): exact edge resistances
      and node areas, port ↔ node map, site table (position, PSD area, axon
      id, real or sampled), fit history (loss curve, errors per frequency),
      reference metadata (mesh edge length, fidelity report).
- [ ] Store fitted values as geometry-like quantities (κ = r_L/R and area),
      so passive parameters can change without refitting; record the λ at
      which the fit was made and measure how the fit error grows as g_pas
      and r_L move over the range ephys fitting will explore.
- [ ] Round trip: read the SWC + sidecar and rebuild the same port matrices.

### E. Assembly and whole-cell validation

- [ ] `assemble(components, part_graph)`: one cabaret `CompartmentGraph`
      joining each child's interface node to the parent's matching interface
      node; component-level loops become extra edges.
- [ ] `to_jaxley` for the assembled graph (rooted at the soma; loops through
      the plan 007 dummy compartments, run on `jax.sparse`).
- [ ] **Exact check:** Kron-reduce each component's FEM to its ports, join
      them, and compare with the assembled reduced model (tests assembly and
      fitting, not the cut assumption).
- [ ] **Cut check:** a whole-cell FEM of `cell.obj` with graded edge
      lengths, compared at the soma and a sample of spine sites (input
      impedance, spine → soma transfer, EPSPs). This tests the equipotential
      cut assumption on thick cuts (dendrite ↔ soma).
- [ ] Partition study (`scripts/`): for each partition, compartment count,
      fitting cost, error against the whole-cell reference, somatic EPSPs.

### F. Active simulation

- [ ] Region labels carried from parts to compartments (soma, dendrite,
      spine, axon).
- [ ] Absolute voltages: `Leak` reversal at a resting potential, jaxley
      `HH` (or `Na` + `K`) on the **soma and the axon** (where channels
      really are is unknown; this is the working assumption), with
      literature densities per membrane area (fitting conserves area, so
      densities carry over). Dendrites and spines passive. In the no-axon
      variant, channels are on the soma only.
- [ ] The axon component should keep enough compartments along its length
      for spike initiation and propagation (a d_lambda rule at the spike's
      frequency), not only what the passive fit needs.
- [ ] Synapse input: conductance synapses on sites driven by
      activation patterns (axon-synchronous, Poisson per axon), placeholder
      kinetics (open questions 13, 14).
- [ ] Notebook: spikes from somatic current steps and from synaptic input,
      and how they change across partitions.

### G. Fitting to recordings (separate plan once data is in)

Data: in vitro whole-cell current steps and in vivo intracellular
recordings, **not from the reconstructed cell**. So the fit is
population-level: find parameters under which this morphology behaves like
recorded ICx space-specific neurons, not a fit of this neuron.

- [ ] Data inventory in `data/README.md` (number of cells, step amplitudes,
      in vivo conditions), and the summary features to match (input
      resistance, τ_m, sag, rheobase, f–I curve, spike shape; in vivo:
      resting potential, membrane fluctuations, spontaneous and evoked
      rates).
- [ ] Passive first (g_pas, c_m, r_L against subthreshold steps), with
      the refit/robustness check from D; then channel densities and kinetics
      with jaxley gradients against the step features.
- [ ] In vivo: drive the model with synaptic scenarios from B and F and
      compare feature distributions; cross-spine sharing (B) is one of the
      knobs here.
- [ ] Held-out cells for scoring.

## Done when

- For at least two partitions, the whole cell runs from segmentation to a
  jaxley simulation with spikes, each component is saved as SWC + sidecar,
  and the assembled passive model is within a stated error of the
  whole-cell FEM at the soma and at sampled spine sites.

## Choices (settled with the user, 2026-11-03)

1. **Partition knob:** both equally. cabaret groups neuromesh parts into
   components, and neuromesh runs with different parameters are a second
   sweep axis (milestone A).
2. **Spine meshes:** the `cell.obj` version of all 76 spines, one
   consistent tracing. The TS meshes measure tracing sensitivity
   (plan 004), not part of the model. Real AZs used where they snap.
3. **Soma:** try one compartment + access resistances and tree
   realization, keep the better (milestone C).
4. **Axon sharing across spines:** no data; swept as a scenario parameter.
5. **Na/K channels:** soma and axon. The axon is unconfirmed; the
   candidate is part 1 (fewest spines), and both variants (no axon, part 1
   as axon) are carried through.
6. **Ephys:** in vitro current steps and in vivo intracellular, not from
   this cell, so fitting is population-level.

## Notes
