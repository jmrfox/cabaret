"""Tests for tetrahedral meshing."""

import numpy as np
import pytest
import trimesh

from cabaret.tet import TetMesh, tetrahedralize_cached


def test_collapsed_cached_mesh_is_rejected(tmp_path):
    """A mesh that lost its volume must not be used silently (plan 014)."""
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    tiny = 0.01 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    cache = tmp_path / "collapsed.npz"
    TetMesh(points=tiny, tets=np.array([[0, 1, 2, 3]])).save(cache)
    with pytest.raises(ValueError, match="volume"):
        tetrahedralize_cached(sphere, cache, edge_length=0.5)
