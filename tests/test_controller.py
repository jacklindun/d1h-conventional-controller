"""Unit tests for upgraded GSLQRVMCController (legacy parity, vectorized API, FSM)."""
import json
import os
import unittest
from pathlib import Path

import torch

from d1h_controller.gs_lqr_vmc_controller import (
    GSLQRVMCController,
    PHASE_AIRBORNE,
    PHASE_CROUCH,
    PHASE_GROUNDED,
)


class TestController(unittest.TestCase):
    def _nominal_state(self, n, dtype=torch.float64):
        quat = torch.tensor([[0., 0., 0., 1.]], dtype=dtype).expand(n, -1).clone()
        omega = torch.zeros((n, 3), dtype=dtype)
        q = torch.tensor([[0., 0.8, -1.5, 0., 0., 0.8, -1.5, 0.]], dtype=dtype).expand(n, -1).clone()
        dq = torch.zeros((n, 8), dtype=dtype)
        return quat, omega, q, dq

    def test_phase1_legacy_golden_exact_replay(self):
        fixture = os.environ.get("D1H_PHASE1_GOLDEN")
        if not fixture:
            self.skipTest("Set D1H_PHASE1_GOLDEN to replay an external Phase 1 trace")
        golden_path = Path(fixture)
        bundle = json.loads(golden_path.read_text())
        ctrl = GSLQRVMCController(1, dtype=torch.float64, legacy_phase1=True)
        rows = bundle["steps"]
        ctrl.memory[0] = ctrl.tensor(rows[0]["memory_before"])
        max_err = 0.0
        for row in rows:
            state = [ctrl.tensor([row[k]]) for k in ("base_quat_xyzw", "omega_world_rad_s", "q_rad", "dq_rad_s")]
            torque = ctrl(*state, *row["reference"])
            max_err = max(max_err, float((torque[0] - ctrl.tensor(row["torque_nm"])).abs().max()))
        self.assertLess(max_err, 1e-10)

    def test_vectorized_api_and_caps(self):
        n = 16
        ctrl = GSLQRVMCController(n, dtype=torch.float32)
        quat, omega, q, dq = self._nominal_state(n, dtype=torch.float32)

        # Scalar l_cmd, roll_cmd, symmetric hip_cmd, pitch_cmd
        tau1 = ctrl(quat, omega, q, dq, l_cmd=0.32, roll_cmd=0.15, hip_cmd=0.25, pitch_cmd=-0.05)
        self.assertEqual(tau1.shape, (n, 8))
        self.assertTrue(torch.isfinite(tau1).all())
        self.assertTrue((tau1.abs() <= ctrl.caps + 1e-6).all())

        # Independent [l_L, l_R] tuple and independent [FL_hip, FR_hip] tuple
        tau2 = ctrl(quat, omega, q, dq, l_cmd=(0.25, 0.40), hip_cmd=(0.30, -0.10))
        self.assertEqual(tau2.shape, (n, 8))
        self.assertTrue(torch.isfinite(tau2).all())

        # Per-env [N, 2] tensors + selective jump_cmd
        l_batch = torch.stack([
            torch.linspace(0.22, 0.40, n),
            torch.linspace(0.40, 0.22, n),
        ], dim=-1)
        hip_batch = torch.stack([
            torch.linspace(-0.2, 0.3, n),
            torch.linspace(0.2, -0.3, n),
        ], dim=-1)
        jump_mask = torch.arange(n) % 2 == 0
        tau3 = ctrl(quat, omega, q, dq, l_cmd=l_batch, hip_cmd=hip_batch, jump_cmd=jump_mask)
        self.assertTrue(torch.isfinite(tau3).all())
        self.assertTrue((ctrl.phase[jump_mask] == PHASE_CROUCH).all())
        self.assertTrue((ctrl.phase[~jump_mask] == PHASE_GROUNDED).all())

        # Selective reset
        reset_ids = torch.tensor([0, 2, 4])
        ctrl.reset(reset_ids)
        self.assertTrue((ctrl.phase[reset_ids] == PHASE_GROUNDED).all())
        self.assertEqual(int(ctrl.phase[6].item()), PHASE_CROUCH)

    def test_grounded_fast_path(self):
        n = 4
        ctrl = GSLQRVMCController(n, dtype=torch.float64, enable_jump_fsm=False)
        state = self._nominal_state(n)
        expected = ctrl(*state, vx_cmd=.50)
        ctrl.reset()
        observed = ctrl(*state, vx_cmd=.50, jump_cmd=True)
        torch.testing.assert_close(observed, expected, rtol=0., atol=0.)
        self.assertTrue((ctrl.phase == PHASE_GROUNDED).all())

    def test_hip_gravity_ff_direction(self):
        ctrl = GSLQRVMCController(1, dtype=torch.float64)
        quat, omega, q, dq = self._nominal_state(1, dtype=torch.float64)
        tau = ctrl(quat, omega, q, dq, hip_cmd=0.0)
        # FL wheel is at +Y, ground pushes UP (+Z) creating +X torque -> motor must oppose (-X)
        self.assertLess(float(tau[0, 0]), -5.0)
        # FR wheel is at -Y, ground pushes UP (+Z) creating -X torque -> motor must oppose (+X)
        self.assertGreater(float(tau[0, 4]), 5.0)
        self.assertAlmostEqual(float(tau[0, 0]), -float(tau[0, 4]), delta=0.5)

    def test_airborne_reaction_wheel_sign(self):
        ctrl = GSLQRVMCController(1, dtype=torch.float64)
        quat, omega, q, dq = self._nominal_state(1, dtype=torch.float64)
        # Pitch nose down (+0.2 rad around +Y)
        half = 0.1
        quat[0] = torch.tensor([0.0, torch.sin(torch.tensor(half)), 0.0, torch.cos(torch.tensor(half))], dtype=torch.float64)
        ctrl.phase[0] = PHASE_AIRBORNE
        tau = ctrl(quat, omega, q, dq)
        # Nose-down pitch > 0 needs -Y reaction on torso => +Y positive torque on wheels
        self.assertGreater(float(tau[0, 3]), 1.0)
        self.assertGreater(float(tau[0, 7]), 1.0)


if __name__ == "__main__":
    unittest.main()
