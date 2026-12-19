from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from cabaret import neuromesh as nm
from cabaret import segmentation as sg

# neuromesh's synthetic neuron (soma, 2 dendrites, a spine and a spine with two
# necks); made by scripts/make_neuromesh_fixture.py, units treated as µm.
FIXTURE = Path(__file__).parent / "data" / "neuromesh_small"


@pytest.fixture(scope="module")
def run() -> nm.NeuromeshParts:
    return nm.load_neuromesh(FIXTURE, scale=1.0)


def test_graph_tree_and_contacts(run):
    g = sg.part_graph(run)
    kinds = Counter(d["kind"] for _, d in g.nodes(data=True))
    assert kinds == {"soma": 1, "dendrite": 2, "spine": 2}
    tree = nm.attachment_tree(g)
    assert g.graph["soma"] == 0 and tree.number_of_edges() == run.n_parts - 1
    (contact,) = nm.contacts(g)
    assert g.nodes[contact[1]]["kind"] == "spine"


def test_caps_match_junctions(run):
    for rec in nm.cap_report(run):
        assert rec["shared"] and rec["one_loop"], rec
        assert rec["rel_error"] < 1e-9, rec
        assert rec["normal_dot"] > 0.999, rec


def test_scale_converts_every_unit(run):
    s = 0.005
    px = nm.load_neuromesh(FIXTURE, scale=s)
    np.testing.assert_allclose(
        px.parts[3].mesh.vertices, run.parts[3].mesh.vertices * s
    )
    np.testing.assert_allclose(px.junctions[2].area, run.junctions[2].area * s**2)
    np.testing.assert_allclose(px.junctions[2].point, run.junctions[2].point * s)
    np.testing.assert_allclose(px.parts[0].volume, run.parts[0].volume * s**3)
    np.testing.assert_allclose(px.points[0]["position"], run.points[0]["position"] * s)
    # distance_nm follows the scale given, not neuromesh's own pixel size
    # (neuromesh wrote 0.4 nm for this point; at scale 1 it is 0.08 µm).
    np.testing.assert_allclose(run.points[0]["distance_nm"], 80.0)
    np.testing.assert_allclose(px.points[0]["distance_nm"], 80.0 * s)


def test_component_surfaces_close(run):
    g = sg.part_graph(run)
    tree = nm.attachment_tree(g)
    part = sg.per_part(g)
    total = 0.0
    for c in range(part.n_components):
        s = sg.component_surface(run, part, c)
        assert s.mesh.is_watertight and s.mesh.is_winding_consistent
        total += s.mesh.volume
        if c == 0:
            assert s.root is None
        else:
            # The root cap is the attachment from the part's parent.
            j = run.junctions[s.junctions[s.root]]
            assert j.kind == "attachment" and (j.parent, j.child) in tree.edges
            assert j.child == c
        np.testing.assert_allclose(
            [cap.area for cap in s.caps],
            [run.junctions[j].area for j in s.junctions],
            rtol=1e-9,
        )
    np.testing.assert_allclose(total, run.input_volume, rtol=1e-6)
    # Node areas are membrane only (parts.json's area includes the caps).
    membrane = sum(d["area"] for _, d in g.nodes(data=True))
    caps = sum(2 * j.area for j in run.junctions)
    np.testing.assert_allclose(
        membrane + caps, sum(p.area for p in run.parts), rtol=1e-9
    )
    # Grouping everything gives the whole cell back, with no caps left.
    whole = sg.component_surface(run, sg.merge_by_area(g, 1e9, keep=()), 0)
    assert whole.mesh.is_watertight and not whole.caps
    np.testing.assert_allclose(whole.mesh.volume, run.input_volume, rtol=1e-6)


def test_contacts_never_join_components(run):
    """A component must hang from one attachment, so it has one root cap."""
    g = sg.part_graph(run)
    spines = [p for p, d in g.nodes(data=True) if d["kind"] == "spine"]
    assert len(spines) == 2
    (j_a, j_b) = (
        j.id for j in run.junctions if j.kind == "attachment" and j.child in spines
    )
    # The two spines hang from different attachments. A contact between them
    # (as between two touching spine heads) must not let them merge.
    g.add_edge(*spines, kind="contact", parent=spines[0], child=spines[1])
    merged = sg.merge_by_area(g, 1e9, keep=("soma", "dendrite"))
    assert merged.component[spines[0]] != merged.component[spines[1]]
    both = np.arange(run.n_parts)
    both[spines[1]] = spines[0]
    with pytest.raises(ValueError, match="not connected"):
        sg.check_partition(g, sg.Partition(both))
    # component_surface refuses such a component rather than pick a root.
    with pytest.raises(ValueError, match=f"junctions \\[{j_a}, {j_b}\\]"):
        sg.component_surface(run, sg.Partition(both), spines[0])
