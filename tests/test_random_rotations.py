import torch
from torch_geometric.data import Data

from alphasurf.protein.transforms import random_rotations, rotate_normal_feats


def test_random_rotations_are_proper_rotations():
    torch.manual_seed(0)
    rotations = random_rotations(1000).double()
    eye = torch.eye(3, dtype=torch.float64).expand(1000, 3, 3)
    assert torch.allclose(rotations @ rotations.transpose(1, 2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rotations), torch.ones(1000, dtype=torch.float64), atol=1e-5)


def test_rotate_normal_feats_rotates_each_protein_rigidly():
    torch.manual_seed(0)
    normals = torch.nn.functional.normalize(torch.randn(10, 3), dim=1)
    other = torch.randn(10, 19)
    surface = Data(x=torch.cat([other, normals], dim=1), batch=torch.tensor([0] * 6 + [1] * 4))

    rotate_normal_feats(surface)

    assert torch.equal(surface.x[:, :-3], other)
    rotated = surface.x[:, -3:]
    assert torch.allclose(rotated.norm(dim=1), torch.ones(10), atol=1e-5)
    # One rotation per protein preserves the angles between its normals.
    for member in (slice(0, 6), slice(6, 10)):
        assert torch.allclose(rotated[member] @ rotated[member].T, normals[member] @ normals[member].T, atol=1e-5)
    assert not torch.allclose(rotated, normals, atol=1e-3)
