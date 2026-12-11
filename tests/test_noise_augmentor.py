from unittest import TestCase

import numpy as np

from alphasurf.protein.transforms import NoiseAugmentor

# One triangle plus a vertex no triangle uses, as a wire-only vertex is.
VERTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]], dtype=np.float32)
FACES = np.array([[0, 1, 2]])


class MeshNoiseTest(TestCase):
    def test_zero_mesh_sigma_leaves_wire_only_vertices_alone(self):
        for mode in ("independent", "joint_mesh", "alpha_joint_mesh"):
            augmentor = NoiseAugmentor(mode=mode, sigma_graph=0.3, sigma_mesh=0)
            np.testing.assert_array_equal(augmentor.apply_mesh_noise(VERTS, FACES), VERTS)

    def test_mesh_noise_leaves_wire_only_vertices_in_place(self):
        augmentor = NoiseAugmentor(mode="joint_mesh", sigma_graph=0.5, sigma_mesh=0.5)
        noisy = augmentor.apply_mesh_noise(VERTS, FACES)
        np.testing.assert_array_equal(noisy[3], VERTS[3])
        # The triangle lies in z = 0, so its vertices move along z only.
        np.testing.assert_allclose(noisy[:3, :2], VERTS[:3, :2])
        self.assertTrue(np.any(noisy[:3, 2] != 0))
