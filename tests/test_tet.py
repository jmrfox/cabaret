"""Tests for tetrahedral meshing."""

import numpy as np
import pytest
import trimesh

from cabaret.tet import TetMesh, _cache_key, _stored_key, tetrahedralize_cached


def test_collapsed_cached_mesh_is_rejected(tmp_path):
    """A mesh that lost its volume must not be used silently (plan 014)."""
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    tiny = 0.01 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    cache = tmp_path / "collapsed.npz"
    key = _cache_key(sphere, 0.5, None, True, False)
    TetMesh(points=tiny, tets=np.array([[0, 1, 2, 3]])).save(cache, key=key)
    with pytest.raises(ValueError, match="volume"):
        tetrahedralize_cached(sphere, cache, edge_length=0.5)


def test_cache_is_keyed_on_scale(tmp_path):
    """A mesh cached at one scale is never reused at another (decisions.md, D-5)."""
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    cache = tmp_path / "sphere.npz"
    first, _ = tetrahedralize_cached(sphere, cache, edge_length=0.5)
    again, _ = tetrahedralize_cached(sphere, cache, edge_length=0.5)
    np.testing.assert_array_equal(again.points, first.points)  # reused
    scaled = sphere.copy()
    scaled.apply_scale(1.006)  # 0.00503 instead of 0.005 µm per pixel
    rebuilt, _ = tetrahedralize_cached(scaled, cache, edge_length=0.5)
    # Rebuilt at the new size: volume up by 1.006³ ≈ 1.018, not reused.
    ratio = rebuilt.volumes().sum() / first.volumes().sum()
    np.testing.assert_allclose(ratio, 1.006**3, rtol=3e-3)
    assert _stored_key(cache) == _cache_key(scaled, 0.5, None, True, False)
