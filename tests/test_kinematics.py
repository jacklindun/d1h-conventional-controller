import unittest

import torch
import yaml

from d1h_controller.kinematics import polar
from d1h_controller.paths import PARAMS


class TestVMC(unittest.TestCase):
    def setUp(self):
        p = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))["assets"]
        self.length = torch.tensor([leg["lengths_m"] for leg in p["legs"]], dtype=torch.float64)
        self.thigh_axes = torch.tensor(p["base_zero_axes"], dtype=torch.float64)[[1, 5]]
        self.offset = torch.tensor([leg["zero_angle_rad"] for leg in p["legs"]], dtype=torch.float64)
        thigh_lo, thigh_hi = p["soft_joint_limits_rad"]["FL_thigh_joint"]
        # Keep angles away from the atan2 branch cut in the standing workspace.
        low = torch.tensor([max(0., thigh_lo), p["knee_range_rad"][0]], dtype=torch.float64)
        high = torch.tensor([min(1.6, thigh_hi), p["knee_range_rad"][1]], dtype=torch.float64)
        rng = torch.Generator().manual_seed(123)
        self.q = low + (high - low) * torch.rand(100, 2, 2, generator=rng, dtype=torch.float64)

    def test_centered_difference(self):
        error = jacobian_error(self.q, self.length, self.offset)
        self.assertLess(error, 1e-6)

    def test_virtual_power_and_directions(self):
        _, _, jacobian = polar(self.q, self.length, self.offset)
        for index in (0, 1):
            wrench = torch.zeros_like(self.q)
            wrench[..., index] = 1.0
            torque = (jacobian.transpose(-1, -2) @ wrench.unsqueeze(-1)).squeeze(-1)
            epsilon = 1e-6
            plus = torch.stack(polar(self.q + epsilon * torque, self.length, self.offset)[:2], -1)
            minus = torch.stack(polar(self.q - epsilon * torque, self.length, self.offset)[:2], -1)
            displacement = (plus - minus) / (2 * epsilon)
            self.assertTrue((displacement[..., index] > 0).all())
            torch.testing.assert_close(
                (wrench * displacement).sum(-1), torque.square().sum(-1), atol=1e-8, rtol=0
            )
            if index == 0:
                self.assertTrue((torque[..., 0] < 0).all())  # forward wheel swing (+theta)
                reaction = -torque[..., :1] * self.thigh_axes
                self.assertTrue((reaction[..., 1] > 0).all())  # positive +Y is nose-down
                self.assertTrue(((reaction[..., 0].abs() + reaction[..., 2].abs())
                                 < 5e-4 * reaction[..., 1]).all())


def jacobian_error(q, lengths, offset):
    _, _, analytical = polar(q, lengths, offset)
    epsilon = 1e-6
    columns = []
    for delta in epsilon * torch.eye(2, dtype=q.dtype):
        plus = torch.stack(polar(q + delta, lengths, offset)[:2], -1)
        minus = torch.stack(polar(q - delta, lengths, offset)[:2], -1)
        columns.append((plus - minus) / (2 * epsilon))
    return float((torch.stack(columns, -1) - analytical).abs().max())
