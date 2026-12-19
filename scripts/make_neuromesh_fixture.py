"""Write the small neuromesh output used by ``tests/test_neuromesh.py``.

This runs in **neuromesh's** environment, not cabaret's (cabaret does not
depend on neuromesh). From a checkout of neuromesh
(https://github.com/jmrfox/neuromesh):

    uv run --project <neuromesh> python scripts/make_neuromesh_fixture.py \
        tests/data/neuromesh_small

The fixture is neuromesh's synthetic neuron (a soma, two dendrites, one
ordinary spine and one spine with two necks, which gives a contact
junction) on a coarse mesh, partitioned with plane cuts and guided by a few
labelled points. Units are the synthetic neuron's own (treated as µm,
``scale=1``). Only the files cabaret reads are kept.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
from neuromesh.partition import partition_mesh
from neuromesh.partition import points as PT
from neuromesh.partition.synthetic import make_synthetic_neuron

KEEP = ("parts.json", "junctions.json", "points.json", "partition_log.txt", "parts")


def main(out: Path) -> None:
    """Partition the synthetic neuron and keep the files cabaret reads in ``out``."""
    syn = make_synthetic_neuron(
        spine_positions=((+1, 11.0, 0.0),),
        handle_spines=((+1, 16.0, 90.0),),
        edge_length=1.0,
    )
    off = 0.08
    rows = [("Synapses on Soma", np.array([0.0, syn.soma_radius + off, 0.0]))]
    r = syn.dendrite_radius + off
    rows += [("Synapses Dendrite 1", np.array([x, 0.0, -r])) for x in (8.0, 20.0)]
    rows += [("Synapses Dendrite 2", np.array([x, 0.0, r])) for x in (-8.0, -18.0)]
    for k, s in enumerate(syn.spines):
        top = s.base + s.axis * (s.neck_length + 1.8 * s.head_radius + off)
        rows.append((f"TS {k + 1} Synapses", top))
    names = [n for n, _ in rows]
    pts = PT.AnnotatedPoints(
        np.array([p for _, p in rows]), names, [PT.normalize_section(n) for n in names]
    )
    result = partition_mesh(
        syn.mesh, cut_mode="plane", points=pts, point_tie_distance=0.2
    )
    if not result.checks.ok:
        raise SystemExit(f"checks failed: {result.checks.failures}")
    tmp = out.with_name(out.name + "_full")
    shutil.rmtree(tmp, ignore_errors=True)
    result.save(tmp)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in KEEP:
        src = tmp / name
        if src.is_dir():
            shutil.copytree(src, out / name)
        else:
            shutil.copy2(src, out / name)
    shutil.rmtree(tmp)
    print(f"{len(result.parts)} parts, {len(result.junctions)} junctions -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
