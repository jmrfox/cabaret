import networkx as nx
import numpy as np
import trimesh

from cabaret import segmentation as sg


def _capsule_in_three() -> sg.Segmentation:
    """A capsule along z, cut into three parts by face height."""
    mesh = trimesh.creation.capsule(height=4.0, radius=0.5, count=[24, 24])
    z = mesh.triangles_center[:, 2]
    labels = np.digitize(z, [-0.7, 0.7]).astype(np.int64)
    sdf = np.where(labels == 1, 0.5, 0.05)
    return sg.Segmentation(mesh, labels, sdf, {"soma_id": 1})


def test_interfaces_and_caps_close_the_volume():
    seg = _capsule_in_three()
    g = sg.part_graph(seg)
    assert sorted((a, b) for a, b in g.edges()) == [(0, 1), (1, 2)]
    for _, _, d in g.edges(data=True):
        assert d["closed"]
        # Cut loops follow face edges, so they are near the 0.5 µm circle.
        np.testing.assert_allclose(d["area"], np.pi * 0.25, rtol=0.05)
        np.testing.assert_allclose(d["normal"], [0, 0, 1], atol=0.05)
    part = sg.per_part(g)
    volumes = []
    for c in range(part.n_components):
        s = sg.component_surface(seg, part, c)
        assert s.mesh.is_watertight
        assert s.mesh.volume > 0
        volumes.append(s.mesh.volume)
    # Neighbouring caps fan from the same centroid, so the pieces sum exactly.
    np.testing.assert_allclose(sum(volumes), seg.mesh.volume, rtol=1e-9)
    assert sg.component_surface(seg, part, 1).neighbors.count(0) == 1


def test_labels_and_merging():
    seg = _capsule_in_three()
    lab = sg.label_parts(sg.part_graph(seg), soma_piece_area=0.0)
    assert nx.get_node_attributes(lab, "kind") == {0: "spine", 1: "soma", 2: "spine"}
    assert sg.per_unit(lab).n_components == 3
    merged = sg.merge_by_area(lab, max_area=1e3, keep=())
    assert merged.n_components == 1
