"""Shared D1H 400 Hz GS-LQR + VMC controller with full-envelope extensions.

Supports:
- Gain-scheduled sagittal LQR + VMC height/squat control across 21 leg-length nodes
- Independent left/right leg length commands OR terrain-adaptive mean height + roll leveling
- Active torso roll (`roll_cmd`) and pitch (`pitch_cmd`) tracking, plus optional cornering bank
- Hip abduction / splay (`hip_cmd`, symmetric or independent) with 3D static/dynamic gravity FF
- Clamped yaw-rate integral tracking and velocity/slope disturbance handling
- 5-state vectorized Jump & Airborne FSM (GROUNDED / CROUCH / LAUNCH / AIRBORNE / LANDING)
  with proprioceptive ground reaction force observer, active mid-air leg tuck, reaction-wheel
  pitch stabilization, unplanned drop-off detection, and compliant landing absorption.

All per-tick operations stay on the tensor device with zero CPU-GPU syncs.
"""
from pathlib import Path

import torch
import yaml

from .kinematics import polar
from .paths import PARAMS

# Vectorized locomotion / jump phase IDs
PHASE_GROUNDED = 0
PHASE_CROUCH = 1
PHASE_LAUNCH = 2
PHASE_AIRBORNE = 3
PHASE_LANDING = 4


def attitude(quat_xyzw, omega_world):
    """ZYX roll, pitch, yaw, and their rates from a world-frame angular velocity."""
    x, y, z, w = quat_xyzw.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    wx, wy, wz = omega_world.unbind(-1)
    cy, sy = yaw.cos(), yaw.sin()
    roll_rate = (cy * wx + sy * wy) / pitch.cos().clamp_min(.05)
    return roll, pitch, yaw, roll_rate, -sy * wx + cy * wy, wz + pitch.sin() * roll_rate


class GSLQRVMCController:
    """One call per 2.5 ms, canonical FL then FR, torque in N m.

    q/dq: [N, 8]. Quaternion XYZW and angular velocity in world XYZ.
    l_cmd: None (nominal), scalar/[N] (mean height + terrain-adaptive roll),
           or (l_L, l_R)/[N, 2] (independent left/right leg length targets in meters).
    theta_cmd: sagittal leg swing bias about static trim (+wheel forward, rad).
    vx_cmd: forward velocity reference (m/s), scalar or [N].
    yaw_cmd: yaw rate reference (rad/s), scalar or [N].
    roll_cmd: target torso roll (rad, +left up). None -> 0 in mean-height mode, or
              kinematically consistent roll in independent-leg mode.
    hip_cmd: hip abduction command (rad). Scalar/[N] -> symmetric outward splay (+outward);
             (FL, FR)/[N, 2] -> independent hip angles.
    jump_cmd: bool or float/[N] (>0 triggers jump; float scales jump intensity in [0.3, 1.5]).
    pitch_cmd: target torso pitch bias (rad, +nose down), scalar or [N].
    """

    def __init__(self, num_envs, device="cpu", dtype=torch.float32, params_path=PARAMS,
                 legacy_phase1=False, enable_jump_fsm=None):
        self.num_envs = num_envs
        self.device, self.dtype = torch.device(device), dtype
        self.legacy_phase1 = legacy_phase1
        self.params = yaml.safe_load(Path(params_path).read_text())
        p = self.params
        assets, lqr = p["assets"], p["lqr"]
        self.dt = p["dt_s"]
        self.gravity = p["gravity_m_s2"]
        self.nominal_length = assets["nominal_length_m"]
        self.low, self.high = assets["length_range_m"]
        self.radius = assets["legs"][0]["wheel_radius_m"]
        self.track = assets["track_m"]
        self.lengths = self.tensor([leg["lengths_m"] for leg in assets["legs"]])
        self.offset = self.tensor([leg["zero_angle_rad"] for leg in assets["legs"]])
        self.twolane = self.tensor([1., -1.])
        self.caps = self.tensor(assets["torque_caps_nm"])
        self.nodes = self.tensor(lqr["nodes_m"])
        table = [row + list(trim) for row, trim in zip(
            lqr["k_row_major"], zip(lqr["theta_trim_rad"], lqr["t_h_trim_nm"])
        )]
        self.table = self.tensor(table)
        self.gravity_table = self.tensor(p["vmc"]["link_gravity_ff_nodes_n"])
        self.spacing = (self.high - self.low) / (len(self.nodes) - 1)
        self.position_max = lqr["position_error_max_m"]
        self.velocity_blend = self.dt / (lqr["velocity_filter_tau_s"] + self.dt)
        self.c = dict(p["decoupling"])
        self.vmc = dict(p["vmc"])
        self.yaw_blend = self.dt / (self.c["yaw_rate_filter_tau_s"] + self.dt)
        self.weight_ff = (self.vmc["gravity_ff_coefficient"]
                          * assets["torso"]["mass_kg"] * self.gravity)

        # 3D hip-to-wheel geometry and static gravity feedforward derived from URDF assets
        hip_limits = [assets["soft_joint_limits_rad"][f"{s}_hip_joint"] for s in ("FL", "FR")]
        self.hip_limit = min(min(abs(lo), abs(hi)) for lo, hi in hip_limits) - 0.02
        self.y_hip_to_wheel_0 = self.tensor([leg["hip_to_wheel_zero_m"][1] for leg in assets["legs"]])
        self.y_hip_origin = self.tensor([
            leg["wheel_origin_m"][1] - leg["hip_to_wheel_zero_m"][1] for leg in assets["legs"]
        ])
        leg_masses = [sum(link["mass_kg"] for link in leg["links"].values()) for leg in assets["legs"]]
        total_mass = assets["torso"]["mass_kg"] + sum(leg_masses)
        f_normal_leg = 0.5 * total_mass * self.gravity
        hip_ff_cos = []
        hip_ff_sin = []
        wheel_eff_masses = []
        for leg in assets["legs"]:
            side = leg["side"]
            y0 = leg["hip_to_wheel_zero_m"][1]
            sign = 1.0 if side == "FL" else -1.0
            m_hip = leg["links"][f"{side}_hip"]["mass_kg"]
            m_thigh = leg["links"][f"{side}_thigh"]["mass_kg"]
            m_calf = leg["links"][f"{side}_calf"]["mass_kg"]
            m_foot = leg["links"][f"{side}_foot"]["mass_kg"]
            y_thigh_axis = leg["thigh_origin_m"][1] - (leg["wheel_origin_m"][1] - y0)
            y_hip_com = sign * abs(leg["links"][f"{side}_hip"]["com_m"][2])
            y_thigh_com = y_thigh_axis - sign * abs(leg["links"][f"{side}_thigh"]["com_m"][2])
            tau_0 = (f_normal_leg * y0
                     - m_foot * self.gravity * y0
                     - m_calf * self.gravity * y_thigh_axis
                     - m_thigh * self.gravity * y_thigh_com
                     - m_hip * self.gravity * y_hip_com)
            f_sin = (f_normal_leg - m_foot * self.gravity
                     - 0.75 * m_calf * self.gravity
                     - 0.20 * m_thigh * self.gravity)
            hip_ff_cos.append(tau_0)
            hip_ff_sin.append(f_sin)
            wheel_eff_masses.append(m_foot + 0.5 * m_calf)
        self.hip_ff_cos = self.tensor(hip_ff_cos)
        self.hip_ff_sin = self.tensor(hip_ff_sin)
        self.wheel_eff_mass = self.tensor(wheel_eff_masses)

        # Enhanced control & jump FSM parameters (overridable via YAML "advanced" / "jump")
        adv = p.get("advanced", {})
        self.roll_kp = float(adv.get("roll_kp", 1450.0))
        self.roll_kd = float(adv.get("roll_kd", 135.0))
        self.roll_ki = float(adv.get("roll_ki", 450.0))
        self.roll_int_max = float(adv.get("roll_int_max", 0.25))
        self.diff_length_kd = float(adv.get("diff_length_kd", 130.0))
        self.limit_margin_m = float(adv.get("limit_margin_m", 0.010))
        self.limit_barrier_kp = float(adv.get("limit_barrier_kp", 3200.0))
        self.hip_kp = float(adv.get("hip_kp", 340.0))
        self.hip_kd = float(adv.get("hip_kd", 16.0))
        self.hip_ki = float(adv.get("hip_ki", 240.0))
        self.hip_int_max = float(adv.get("hip_int_max", 0.30))
        self.yaw_kp = float(adv.get("yaw_kp", 10.0))
        self.yaw_ki = float(adv.get("yaw_ki", 2.0))
        self.yaw_kd = float(adv.get("yaw_kd", 0.12))
        self.yaw_int_max = float(adv.get("yaw_int_max", 0.35))
        self.yaw_blend_enh = self.dt / (float(adv.get("yaw_rate_filter_tau_s", 0.012)) + self.dt)
        self.yaw_torque_max = float(adv.get("yaw_torque_max_nm", 8.0))
        self.auto_bank = bool(adv.get("auto_bank", False))
        # ``None`` keeps old callers on the historical FSM default.  New
        # high-level RL callers pass False explicitly, and the YAML value is
        # the single source of truth for the deployment default.
        self.enable_jump_fsm = bool(
            adv.get("enable_jump_fsm", True) if enable_jump_fsm is None else enable_jump_fsm
        )
        self.position_max_enhanced = float(adv.get("position_error_max_m", 0.22))

        jmp = p.get("jump", {})
        self.crouch_length_m = float(jmp.get("crouch_length_m", 0.175))
        self.crouch_ramp_s = float(jmp.get("crouch_ramp_s", 0.20))
        self.crouch_max_s = float(jmp.get("crouch_max_s", 0.38))
        self.crouch_min_force_n = float(jmp.get("crouch_min_force_n", 20.0))
        self.takeoff_length_m = float(jmp.get("takeoff_length_m", 0.415))
        self.launch_min_s = float(jmp.get("launch_min_s", 0.05))
        self.launch_max_s = float(jmp.get("launch_max_s", 0.22))
        self.launch_base_force_n = float(jmp.get("launch_base_force_n", 480.0))
        self.launch_pitch_kp = float(jmp.get("launch_pitch_kp", 90.0))
        self.launch_pitch_kd = float(jmp.get("launch_pitch_kd", 12.0))
        self.tuck_length_m = float(jmp.get("tuck_length_m", 0.175))
        self.tuck_hold_s = float(jmp.get("tuck_hold_s", 0.18))
        self.land_ready_length_m = float(jmp.get("land_ready_length_m", 0.32))
        self.air_length_kp = float(jmp.get("air_length_kp", 1200.0))
        self.air_length_kd = float(jmp.get("air_length_kd", 85.0))
        self.air_theta_kp = float(jmp.get("air_theta_kp", 90.0))
        self.air_theta_kd = float(jmp.get("air_theta_kd", 8.0))
        self.air_leg_pitch_kp = float(jmp.get("air_leg_pitch_kp", 45.0))
        self.air_leg_pitch_kd = float(jmp.get("air_leg_pitch_kd", 7.0))
        self.air_pitch_kp = float(jmp.get("air_pitch_kp", 40.0))
        self.air_pitch_kd = float(jmp.get("air_pitch_kd", 7.0))
        self.air_wheel_kd = float(jmp.get("air_wheel_kd", 0.06))
        self.air_min_s = float(jmp.get("air_min_s", 0.10))
        self.air_max_s = float(jmp.get("air_max_s", 0.90))
        self.land_duration_s = float(jmp.get("land_duration_s", 0.24))
        self.land_kp_start = float(jmp.get("land_kp_start", 1400.0))
        self.land_kd_start = float(jmp.get("land_kd_start", 400.0))
        self.liftoff_force_n = float(jmp.get("liftoff_force_n", 15.0))
        self.touchdown_force_n = float(jmp.get("touchdown_force_n", 60.0))
        self.drop_detect_ticks = int(jmp.get("drop_detect_ticks", 3))
        self.jump_cooldown_s = float(jmp.get("jump_cooldown_s", 0.18))
        self.dd_l_blend = self.dt / (0.012 + self.dt)

        # Core Phase-1 memory: [position_err, velocity_ref, yaw_filtered]
        self.memory = self.tensor([[0., 0., 0.]]).expand(num_envs, -1).clone()
        # Extended per-env state buffers
        self.roll_int = torch.zeros(num_envs, device=self.device, dtype=self.dtype)
        self.yaw_int = torch.zeros(num_envs, device=self.device, dtype=self.dtype)
        self.hip_int = torch.zeros((num_envs, 2), device=self.device, dtype=self.dtype)
        self.phase = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.phase_t = torch.zeros(num_envs, device=self.device, dtype=self.dtype)
        self.jump_power = torch.ones(num_envs, device=self.device, dtype=self.dtype)
        self.jump_cooldown = torch.zeros(num_envs, device=self.device, dtype=self.dtype)
        self.unplanned_air = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.crouch_start_length = torch.full(
            (num_envs,), self.nominal_length, device=self.device, dtype=self.dtype
        )
        self.land_start_length = torch.full(
            (num_envs,), self.nominal_length, device=self.device, dtype=self.dtype
        )
        self.prev_dl = torch.zeros((num_envs, 2), device=self.device, dtype=self.dtype)
        self.dd_l_filt = torch.zeros((num_envs, 2), device=self.device, dtype=self.dtype)
        self.f_l_filt = torch.full(
            (num_envs, 2), self.weight_ff + float(self.gravity_table.mean()),
            device=self.device, dtype=self.dtype,
        )
        self.prev_f_l = self.f_l_filt.clone()
        self.f_ground_est = torch.full(
            (num_envs, 2), f_normal_leg, device=self.device, dtype=self.dtype
        )
        self.unloaded_ticks = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.prev_jump_cmd = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.length = None

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.memory.zero_()
            self.roll_int.zero_()
            self.yaw_int.zero_()
            self.hip_int.zero_()
            self.phase.zero_()
            self.phase_t.zero_()
            self.jump_power.fill_(1.0)
            self.jump_cooldown.zero_()
            self.unplanned_air.zero_()
            self.crouch_start_length.fill_(self.nominal_length)
            self.land_start_length.fill_(self.nominal_length)
            self.prev_dl.zero_()
            self.dd_l_filt.zero_()
            self.f_l_filt.zero_()
            self.prev_f_l.zero_()
            self.f_ground_est.zero_()
            self.unloaded_ticks.zero_()
            self.prev_jump_cmd.zero_()
            self.length = None
        else:
            self.memory[env_ids] = 0.
            self.roll_int[env_ids] = 0.
            self.yaw_int[env_ids] = 0.
            self.hip_int[env_ids] = 0.
            self.phase[env_ids] = PHASE_GROUNDED
            self.phase_t[env_ids] = 0.
            self.jump_power[env_ids] = 1.0
            self.jump_cooldown[env_ids] = 0.
            self.unplanned_air[env_ids] = False
            self.crouch_start_length[env_ids] = self.nominal_length
            self.land_start_length[env_ids] = self.nominal_length
            self.prev_dl[env_ids] = 0.
            self.dd_l_filt[env_ids] = 0.
            self.f_l_filt[env_ids] = 0.
            self.prev_f_l[env_ids] = 0.
            self.f_ground_est[env_ids] = 0.
            self.unloaded_ticks[env_ids] = 0
            self.prev_jump_cmd[env_ids] = False

    def reset_envs(self, env_ids):
        """Reset only the selected environments without host synchronization."""
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()
        self.reset(ids)

    def leg_state(self, q, dq):
        thigh_calf = q.reshape(-1, 2, 4)[..., 1:3]
        d_thigh_calf = dq.reshape(-1, 2, 4)[..., 1:3]
        theta, length, jac = polar(thigh_calf, self.lengths, self.offset)
        rates = (jac @ d_thigh_calf.unsqueeze(-1)).squeeze(-1)
        return theta, length, jac, rates

    def _as_env(self, value, n):
        if torch.is_tensor(value):
            t = value.to(device=self.device, dtype=self.dtype)
            return t.expand(n) if t.ndim == 0 else t.reshape(n)
        return torch.full((n,), float(value), device=self.device, dtype=self.dtype)

    def _parse_l_cmd(self, l_cmd, n):
        if l_cmd is None:
            return torch.full((n, 2), self.nominal_length, device=self.device, dtype=self.dtype), False
        if isinstance(l_cmd, (list, tuple)) and len(l_cmd) == 2 and not isinstance(l_cmd[0], (list, tuple)):
            t = self.tensor(l_cmd).clamp(self.low, self.high)
            return t.unsqueeze(0).expand(n, 2), True
        if torch.is_tensor(l_cmd):
            t = l_cmd.to(device=self.device, dtype=self.dtype).clamp(self.low, self.high)
            if t.ndim == 2 and t.shape[-1] == 2:
                return t, True
            if t.ndim == 2 and t.shape[-1] == 1:
                return t.expand(n, 2), False
            return t.reshape(n, 1).expand(n, 2), False
        val = min(max(float(l_cmd), self.low), self.high)
        return torch.full((n, 2), val, device=self.device, dtype=self.dtype), False

    def _parse_hip_cmd(self, hip_cmd, n):
        if isinstance(hip_cmd, (list, tuple)) and len(hip_cmd) == 2 and not isinstance(hip_cmd[0], (list, tuple)):
            t = self.tensor(hip_cmd).clamp(-self.hip_limit, self.hip_limit)
            return t.unsqueeze(0).expand(n, 2)
        if torch.is_tensor(hip_cmd):
            t = hip_cmd.to(device=self.device, dtype=self.dtype)
            if t.ndim == 2 and t.shape[-1] == 2:
                return t.clamp(-self.hip_limit, self.hip_limit)
            s = (t.expand(n) if t.ndim == 0 else t.reshape(n)).clamp(-self.hip_limit, self.hip_limit)
            return s[:, None] * self.twolane
        val = min(max(float(hip_cmd), -self.hip_limit), self.hip_limit)
        return torch.full((n, 1), val, device=self.device, dtype=self.dtype) * self.twolane

    def _legacy_call(self, quat, omega, q, dq, l_cmd=None, theta_cmd=0., vx_cmd=0., yaw_cmd=0.):
        roll, pitch, _, roll_rate, pitch_rate, yaw_rate = attitude(quat, omega)
        theta_body, self.length, jac, rates = self.leg_state(q, dq)
        theta = theta_body - pitch[:, None]
        theta_rate = rates[..., 0] - pitch_rate[:, None]
        dq_leg = dq.reshape(-1, 2, 4)
        s_dot = self.radius * (dq_leg[..., 1:].sum(-1).mean(-1) + pitch_rate)
        position, velocity_ref, yaw_filtered = self.memory.unbind(-1)
        velocity_ref = velocity_ref + self.velocity_blend * (vx_cmd - velocity_ref)
        velocity_error = s_dot - velocity_ref
        position = (position + self.dt * velocity_error).clamp(-self.position_max, self.position_max)
        yaw_next = torch.lerp(yaw_filtered, yaw_rate, self.yaw_blend)
        yaw_derivative = (yaw_next - yaw_filtered) / self.dt
        self.memory = torch.stack((position, velocity_ref, yaw_next), -1)

        index = ((self.length.mean(-1) - self.low) / self.spacing).clamp(0, len(self.nodes) - 1)
        left = index.long().clamp_max(len(self.nodes) - 2)
        values = torch.lerp(self.table[left], self.table[left + 1], (index - left)[:, None])
        gain = values[:, :12].reshape(-1, 2, 6)
        error = torch.stack((theta.mean(-1) - values[:, 12] - theta_cmd,
                             theta_rate.mean(-1), position, velocity_error, pitch, pitch_rate), -1)
        u = -(gain @ error.unsqueeze(-1)).squeeze(-1)
        tw, th = u[:, 0], u[:, 1] + values[:, 13]

        target = self.nominal_length if l_cmd is None else l_cmd
        if torch.is_tensor(target):
            target = target.clamp(self.low, self.high)[..., None]
        else:
            target = min(max(target, self.low), self.high)
        leg_index = ((self.length - self.low) / self.spacing).clamp(0, len(self.nodes) - 1)
        leg_left = leg_index.long().clamp_max(len(self.nodes) - 2)
        extra_ff = torch.lerp(self.gravity_table[leg_left], self.gravity_table[leg_left + 1],
                              leg_index - leg_left)
        force = (self.vmc["length_kp"] * (target - self.length)
                 - self.vmc["length_kd"] * rates[..., 1] + (self.weight_ff + extra_ff) * theta.cos())
        roll_force = self.c["roll_kp"] * roll + self.c["roll_kd"] * roll_rate
        force = force - roll_force[:, None] * self.twolane
        sync = (self.c["sync_kp"] * (theta[:, 1] - theta[:, 0])
                + self.c["sync_kd"] * (theta_rate[:, 1] - theta_rate[:, 0]))
        swing = .5 * th[:, None] + sync[:, None] * self.twolane
        leg_torque = (jac.transpose(-1, -2) @ torch.stack((swing, force), -1).unsqueeze(-1)).squeeze(-1)
        yaw_torque = (self.c["yaw_kp"] * (yaw_cmd - yaw_next)
                      - self.c["yaw_kd"] * yaw_derivative)
        yaw_torque = yaw_torque.clamp(-self.c["yaw_torque_max_nm"], self.c["yaw_torque_max_nm"])
        wheel = .5 * tw[:, None] - yaw_torque[:, None] * self.twolane
        hip = -self.c["hip_kp"] * q[:, ::4] - self.c["hip_kd"] * dq[:, ::4]
        torque = torch.cat((hip.unsqueeze(-1), leg_torque, wheel.unsqueeze(-1)), -1).reshape(-1, 8)
        self.requested_torque = torque
        return torch.maximum(torch.minimum(torque, self.caps), -self.caps)

    def _grounded_call(self, quat, omega, q, dq, l_cmd=None, theta_cmd=0., vx_cmd=0., yaw_cmd=0.,
                       roll_cmd=None, hip_cmd=0., pitch_cmd=0.):
        """Grounded-only 3D path used by high-rate RL rollouts."""
        n = q.shape[0]
        self.phase.zero_()
        self.phase_t.zero_()
        self.jump_cooldown.zero_()
        self.unplanned_air.zero_()
        self.unloaded_ticks.zero_()
        roll, pitch, _, roll_rate, pitch_rate, yaw_rate = attitude(quat, omega)
        theta_body, self.length, jac, rates = self.leg_state(q, dq)
        theta = theta_body - pitch[:, None]
        theta_rate = rates[..., 0] - pitch_rate[:, None]
        dl = rates[..., 1]
        q_hip = q[:, ::4]
        dq_hip = dq[:, ::4]
        dq_wheel = dq.reshape(-1, 2, 4)[..., 3]
        s_dot = self.radius * (dq.reshape(-1, 2, 4)[..., 1:].sum(-1).mean(-1) + pitch_rate)
        l_target, independent_legs = self._parse_l_cmd(l_cmd, n)
        hip_target = self._parse_hip_cmd(hip_cmd, n)
        theta_ref = self._as_env(theta_cmd, n)
        vx_ref_cmd = self._as_env(vx_cmd, n)
        yaw_ref_cmd = self._as_env(yaw_cmd, n)
        pitch_ref = self._as_env(pitch_cmd, n).clamp(-0.35, 0.35)
        y_rel = (self.y_hip_to_wheel_0 * q_hip.cos()
                 + self.length * theta_body.cos() * q_hip.sin())
        y_wheel = self.y_hip_origin + y_rel
        w_eff = (y_wheel[:, 0] - y_wheel[:, 1]).clamp_min(0.25)
        if roll_cmd is None:
            if independent_legs:
                roll_ref = torch.asin(((l_target[:, 0] - l_target[:, 1]) / w_eff).clamp(-0.55, 0.55))
            elif self.auto_bank:
                roll_ref = torch.atan((vx_ref_cmd * yaw_ref_cmd / self.gravity).clamp(-0.35, 0.35))
            else:
                roll_ref = torch.zeros(n, device=self.device, dtype=self.dtype)
        else:
            roll_ref = self._as_env(roll_cmd, n).clamp(-0.45, 0.45)

        position, velocity_ref, yaw_filtered = self.memory.unbind(-1)
        velocity_ref = velocity_ref + self.velocity_blend * (vx_ref_cmd - velocity_ref)
        velocity_error = s_dot - velocity_ref
        position = (position + self.dt * velocity_error).clamp(-self.position_max_enhanced, self.position_max_enhanced)
        yaw_next = torch.lerp(yaw_filtered, yaw_rate, self.yaw_blend_enh)
        yaw_derivative = (yaw_next - yaw_filtered) / self.dt
        self.memory = torch.stack((position, velocity_ref, yaw_next), -1)

        l_sched = (self.length * q_hip.cos()).mean(-1)
        index = ((l_sched - self.low) / self.spacing).clamp(0, len(self.nodes) - 1)
        left = index.long().clamp_max(len(self.nodes) - 2)
        values = torch.lerp(self.table[left], self.table[left + 1], (index - left)[:, None])
        gain = values[:, :12].reshape(-1, 2, 6)
        error = torch.stack((theta.mean(-1) - values[:, 12] - theta_ref, theta_rate.mean(-1),
                             position, velocity_error, pitch - pitch_ref, pitch_rate), -1)
        u = -(gain @ error.unsqueeze(-1)).squeeze(-1)
        tw_lqr, th_lqr = u[:, 0], u[:, 1] + values[:, 13]
        leg_index = ((self.length - self.low) / self.spacing).clamp(0, len(self.nodes) - 1)
        leg_left = leg_index.long().clamp_max(len(self.nodes) - 2)
        extra_ff = torch.lerp(self.gravity_table[leg_left], self.gravity_table[leg_left + 1], leg_index - leg_left)
        f_grav = (self.weight_ff + extra_ff) * theta.cos() * q_hip.cos()

        roll_err = roll - roll_ref
        near_limit = ((self.length < self.low + self.limit_margin_m)
                      | (self.length > self.high - self.limit_margin_m)).any(-1)
        unwinding = (roll_err * self.roll_int) < 0.0
        can_integrate_roll = (roll_rate.abs() < 0.25) & (~near_limit) | unwinding
        can_integrate_roll = can_integrate_roll & (~torch.as_tensor(independent_legs, device=self.device))
        self.roll_int = torch.where(
            can_integrate_roll,
            (self.roll_int + self.dt * roll_err).clamp(-self.roll_int_max, self.roll_int_max),
            self.roll_int,
        )
        roll_force = self.roll_kp * roll_err + self.roll_kd * roll_rate + self.roll_ki * self.roll_int
        low_pen = (self.low + self.limit_margin_m - self.length).clamp_min(0.0)
        high_pen = (self.length - (self.high - self.limit_margin_m)).clamp_min(0.0)
        f_barrier = self.limit_barrier_kp * (low_pen - high_pen)
        if independent_legs:
            force = (self.vmc["length_kp"] * (l_target - self.length)
                     - self.vmc["length_kd"] * dl - roll_force[:, None] * self.twolane + f_grav)
        else:
            f_common = self.vmc["length_kp"] * (l_target.mean(-1) - self.length.mean(-1)) - self.vmc["length_kd"] * dl.mean(-1)
            f_diff = -roll_force - self.diff_length_kd * 0.5 * (dl[:, 0] - dl[:, 1])
            force = f_common[:, None] + f_diff[:, None] * self.twolane + f_barrier + f_grav
        sync = self.c["sync_kp"] * (theta[:, 1] - theta[:, 0]) + self.c["sync_kd"] * (theta_rate[:, 1] - theta_rate[:, 0])
        swing = 0.5 * th_lqr[:, None] + sync[:, None] * self.twolane
        leg_torque = (jac.transpose(-1, -2) @ torch.stack((swing, force), -1).unsqueeze(-1)).squeeze(-1)
        yaw_err = yaw_ref_cmd - yaw_next
        self.yaw_int = (self.yaw_int + self.dt * yaw_err).clamp(-self.yaw_int_max, self.yaw_int_max)
        yaw_torque = (self.yaw_kp * yaw_err + self.yaw_ki * self.yaw_int - self.yaw_kd * yaw_derivative).clamp(-self.yaw_torque_max, self.yaw_torque_max)
        wheel = 0.5 * tw_lqr[:, None] - yaw_torque[:, None] * self.twolane
        hip_err = hip_target - q_hip
        self.hip_int = (self.hip_int + self.dt * hip_err).clamp(-self.hip_int_max, self.hip_int_max)
        phi_hip_world = q_hip + roll[:, None]
        tau_hip_static = -(self.hip_ff_cos * phi_hip_world.cos()
                           + self.hip_ff_sin * self.length * theta_body.cos() * phi_hip_world.sin()) * theta.cos()
        f_extra_load = (force - f_grav).clamp_min(0.0)
        tau_hip_ff = tau_hip_static - 0.80 * f_extra_load * y_rel * theta.cos()
        hip = self.hip_kp * hip_err + self.hip_ki * self.hip_int - self.hip_kd * dq_hip + tau_hip_ff
        torque = torch.cat((hip.unsqueeze(-1), leg_torque, wheel.unsqueeze(-1)), -1).reshape(-1, 8)
        return torch.maximum(torch.minimum(torque, self.caps), -self.caps)

    def __call__(self, quat, omega, q, dq, l_cmd=None, theta_cmd=0., vx_cmd=0., yaw_cmd=0.,
                 roll_cmd=None, hip_cmd=0., jump_cmd=False, pitch_cmd=0.):
        if self.legacy_phase1:
            return self._legacy_call(quat, omega, q, dq, l_cmd, theta_cmd, vx_cmd, yaw_cmd)
        if not self.enable_jump_fsm:
            return self._grounded_call(quat, omega, q, dq, l_cmd, theta_cmd, vx_cmd, yaw_cmd,
                                       roll_cmd, hip_cmd, pitch_cmd)

        n = q.shape[0]
        roll, pitch, _, roll_rate, pitch_rate, yaw_rate = attitude(quat, omega)
        theta_body, self.length, jac, rates = self.leg_state(q, dq)
        theta = theta_body - pitch[:, None]
        theta_rate = rates[..., 0] - pitch_rate[:, None]
        dl = rates[..., 1]

        q_hip = q[:, ::4]
        dq_hip = dq[:, ::4]
        dq_leg = dq.reshape(-1, 2, 4)
        dq_wheel = dq_leg[..., 3]
        s_dot = self.radius * (dq_leg[..., 1:].sum(-1).mean(-1) + pitch_rate)

        # Proprioceptive ground reaction force observer.  The RL fast path
        # intentionally leaves all observer/filter state untouched.
        if self.enable_jump_fsm:
            dd_l = (dl - self.prev_dl) / self.dt
            self.dd_l_filt = torch.lerp(self.dd_l_filt, dd_l, self.dd_l_blend)
            self.f_l_filt = torch.lerp(self.f_l_filt, self.prev_f_l, self.dd_l_blend)
            self.prev_dl = dl.clone()
            self.f_ground_est = (
                self.f_l_filt
                + self.wheel_eff_mass * (self.gravity * theta.cos() * q_hip.cos() - self.dd_l_filt)
            )

        # Parse commands
        l_target, independent_legs = self._parse_l_cmd(l_cmd, n)
        hip_target = self._parse_hip_cmd(hip_cmd, n)
        theta_ref = self._as_env(theta_cmd, n)
        vx_ref_cmd = self._as_env(vx_cmd, n)
        yaw_ref_cmd = self._as_env(yaw_cmd, n)
        pitch_ref = self._as_env(pitch_cmd, n).clamp(-0.35, 0.35)

        if torch.is_tensor(jump_cmd):
            j_val = jump_cmd.to(device=self.device, dtype=self.dtype)
            j_val = j_val.expand(n) if j_val.ndim == 0 else j_val.reshape(n)
        else:
            j_val = torch.full((n,), float(jump_cmd), device=self.device, dtype=self.dtype)
        jump_active = j_val > 0.05
        if not self.enable_jump_fsm:
            jump_active = torch.zeros_like(jump_active)

        # 3D hip-to-wheel lateral offset & effective track width
        y_rel = (self.y_hip_to_wheel_0 * q_hip.cos()
                 + self.length * theta_body.cos() * q_hip.sin())
        y_wheel = self.y_hip_origin + y_rel
        w_eff = (y_wheel[:, 0] - y_wheel[:, 1]).clamp_min(0.25)

        if roll_cmd is None:
            if independent_legs:
                roll_ref = torch.asin(((l_target[:, 0] - l_target[:, 1]) / w_eff).clamp(-0.55, 0.55))
            else:
                if self.auto_bank:
                    roll_ref = torch.atan(
                        (vx_ref_cmd * yaw_ref_cmd / self.gravity).clamp(-0.35, 0.35)
                    )
                else:
                    roll_ref = torch.zeros(n, device=self.device, dtype=self.dtype)
        else:
            roll_ref = self._as_env(roll_cmd, n).clamp(-0.45, 0.45)

        # ---- Jump & Airborne Finite State Machine (fully vectorized) ----
        # Keep the complete legacy branch intact when enabled.  In the RL
        # fast path, force every environment to GROUNDED and avoid all phase
        # transitions and observer-derived air detection.
        if not self.enable_jump_fsm:
            self.phase.zero_()
            self.phase_t.zero_()
            self.jump_cooldown.zero_()
            self.unplanned_air.zero_()
            self.unloaded_ticks.zero_()
            self.f_ground_est.fill_(self.weight_ff + float(self.gravity_table.mean()))
        self.phase_t = self.phase_t + self.dt
        self.jump_cooldown = (self.jump_cooldown - self.dt).clamp_min(0.0)
        l_mean = self.length.mean(-1)
        dl_mean = dl.mean(-1)

        is_gnd = self.phase == PHASE_GROUNDED
        is_crouch = self.phase == PHASE_CROUCH
        is_launch = self.phase == PHASE_LAUNCH
        is_air = self.phase == PHASE_AIRBORNE
        is_land = self.phase == PHASE_LANDING

        # Track consecutive unloaded ticks for unplanned drop-off detection
        # Suppressed during post-landing cooldown so rebound extension cannot false-trigger AIRBORNE
        unloaded_now = (
            is_gnd
            & (self.jump_cooldown <= 0.0)
            & (self.f_ground_est.max(-1).values < self.liftoff_force_n + 5.0)
            & (((l_mean > 0.33) & (dl_mean > 0.12)) | (l_mean > 0.405))
        )
        self.unloaded_ticks = torch.where(unloaded_now, self.unloaded_ticks + 1, torch.zeros_like(self.unloaded_ticks))

        # Transitions
        safe_to_jump = (pitch.abs() < 0.38) & (roll.abs() < 0.38)
        start_crouch = is_gnd & jump_active & (self.jump_cooldown <= 0.0) & safe_to_jump
        start_unplanned_air = is_gnd & (~start_crouch) & (self.unloaded_ticks >= self.drop_detect_ticks)

        crouch_target_l = (0.26 - 0.095 * self.jump_power).clamp(self.low + 0.035, 0.25)
        crouch_done = is_crouch & (
            ((self.phase_t >= self.crouch_ramp_s) & (l_mean <= crouch_target_l + 0.025) & (dl_mean > -0.20))
            | (self.phase_t >= self.crouch_max_s)
        )

        # In LAUNCH, rely on leg extension reaching takeoff length (or timeout) so torso upward accel
        # doesn't prematurely trick the ground force observer.
        launch_liftoff = (
            (l_mean >= self.takeoff_length_m)
            | ((self.phase_t >= self.launch_min_s) & (l_mean >= 0.36) & (self.f_ground_est.max(-1).values < self.liftoff_force_n))
            | (self.phase_t >= self.launch_max_s)
        )
        launch_done = is_launch & launch_liftoff

        # Only detect touchdown after tuck retraction finishes (or if strong ground impact occurs)
        tuck_hold = (0.08 + 0.10 * self.jump_power).clamp(0.08, 0.24)
        past_tuck = self.unplanned_air | (self.phase_t >= tuck_hold + 0.02)
        real_impact = (
            (self.f_ground_est.mean(-1) > self.touchdown_force_n)
            | (self.f_ground_est.max(-1).values > 1.7 * self.touchdown_force_n)
        ) & (dl_mean < -0.10)
        hard_compression = past_tuck & (l_mean < self.land_ready_length_m + 0.02) & (dl_mean < -0.55)
        touchdown = is_air & (self.phase_t >= self.air_min_s) & (
            (past_tuck & real_impact)
            | hard_compression
            | (self.f_ground_est.mean(-1) > 150.0)
            | (self.phase_t >= self.air_max_s)
        )

        land_done = is_land & (self.phase_t >= self.land_duration_s)

        # Apply state transitions
        next_phase = self.phase.clone()
        next_phase = torch.where(start_crouch, torch.full_like(next_phase, PHASE_CROUCH), next_phase)
        next_phase = torch.where(start_unplanned_air, torch.full_like(next_phase, PHASE_AIRBORNE), next_phase)
        next_phase = torch.where(crouch_done, torch.full_like(next_phase, PHASE_LAUNCH), next_phase)
        next_phase = torch.where(launch_done, torch.full_like(next_phase, PHASE_AIRBORNE), next_phase)
        next_phase = torch.where(touchdown, torch.full_like(next_phase, PHASE_LANDING), next_phase)
        next_phase = torch.where(land_done, torch.full_like(next_phase, PHASE_GROUNDED), next_phase)

        if not self.enable_jump_fsm:
            next_phase.zero_()

        changed = next_phase != self.phase
        self.phase_t = torch.where(changed, torch.zeros_like(self.phase_t), self.phase_t)
        self.jump_power = torch.where(start_crouch, j_val.clamp(0.35, 1.5), self.jump_power)
        self.unplanned_air = torch.where(start_unplanned_air, torch.ones_like(self.unplanned_air), self.unplanned_air)
        self.unplanned_air = torch.where(start_crouch | land_done, torch.zeros_like(self.unplanned_air), self.unplanned_air)
        self.crouch_start_length = torch.where(start_crouch, l_mean.clamp(self.low + 0.03, self.high - 0.03), self.crouch_start_length)
        self.land_start_length = torch.where(touchdown, l_mean.clamp(self.low + 0.03, self.high - 0.03), self.land_start_length)
        self.jump_cooldown = torch.where(land_done, torch.full_like(self.jump_cooldown, self.jump_cooldown_s), self.jump_cooldown)
        self.phase = next_phase
        self.prev_jump_cmd = jump_active

        if not self.enable_jump_fsm:
            self.phase_t.zero_()

        is_gnd = self.phase == PHASE_GROUNDED
        is_crouch = self.phase == PHASE_CROUCH
        is_launch = self.phase == PHASE_LAUNCH
        is_air = self.phase == PHASE_AIRBORNE
        is_land = self.phase == PHASE_LANDING

        # ---- Memory updates (LQR position/velocity, yaw filter, roll & yaw integrators) ----
        position, velocity_ref, yaw_filtered = self.memory.unbind(-1)
        velocity_ref = velocity_ref + self.velocity_blend * (vx_ref_cmd - velocity_ref)
        # On landing entry, match velocity reference to actual rolling speed for smooth catch
        velocity_ref = torch.where(touchdown, s_dot.clamp(-3.0, 3.0), velocity_ref)
        velocity_ref = torch.where(is_air, vx_ref_cmd, velocity_ref)

        velocity_error = s_dot - velocity_ref
        pos_max = self.position_max_enhanced
        position_next = (position + self.dt * velocity_error).clamp(-pos_max, pos_max)
        # Freeze / reset position integrator during launch & airborne (and on touchdown)
        position = torch.where(is_launch | is_air | touchdown, torch.zeros_like(position), position_next)

        yaw_next = torch.lerp(yaw_filtered, yaw_rate, self.yaw_blend_enh)
        yaw_derivative = (yaw_next - yaw_filtered) / self.dt
        self.memory = torch.stack((position, velocity_ref, yaw_next), -1)

        # ---- Gain-scheduled LQR indexed by effective vertical leg height ----
        l_sched = (self.length * q_hip.cos()).mean(-1)
        index = ((l_sched - self.low) / self.spacing).clamp(0, len(self.nodes) - 1)
        left = index.long().clamp_max(len(self.nodes) - 2)
        values = torch.lerp(self.table[left], self.table[left + 1], (index - left)[:, None])
        gain = values[:, :12].reshape(-1, 2, 6)

        # During LAUNCH, zero out s and s_dot error in LQR so wheels don't fight explosive takeoff
        vel_err_lqr = torch.where(is_launch, torch.zeros_like(velocity_error), velocity_error)
        error = torch.stack((
            theta.mean(-1) - values[:, 12] - theta_ref,
            theta_rate.mean(-1),
            position,
            vel_err_lqr,
            pitch - pitch_ref,
            pitch_rate,
        ), -1)
        u = -(gain @ error.unsqueeze(-1)).squeeze(-1)
        tw_lqr, th_lqr = u[:, 0], u[:, 1] + values[:, 13]

        # ---- Leg gravity feedforward ----
        leg_index = ((self.length - self.low) / self.spacing).clamp(0, len(self.nodes) - 1)
        leg_left = leg_index.long().clamp_max(len(self.nodes) - 2)
        extra_ff = torch.lerp(self.gravity_table[leg_left], self.gravity_table[leg_left + 1],
                              leg_index - leg_left)
        f_grav = (self.weight_ff + extra_ff) * theta.cos() * q_hip.cos()

        # ---- Roll control (with rate-gated anti-windup integral) ----
        roll_err = roll - roll_ref
        near_limit = ((self.length < self.low + self.limit_margin_m)
                      | (self.length > self.high - self.limit_margin_m)).any(-1)
        # Only integrate roll when near steady-state (|roll_rate| < 0.25) to avoid ramp overshoot,
        # and always allow unwinding if error opposes integral.
        unwinding = (roll_err * self.roll_int) < 0.0
        calm_roll = roll_rate.abs() < 0.25
        can_integrate_roll = is_gnd & ((calm_roll & (~near_limit)) | unwinding) & (not independent_legs)
        roll_int_next = (self.roll_int + self.dt * roll_err).clamp(-self.roll_int_max, self.roll_int_max)
        self.roll_int = torch.where(
            is_air | is_launch,
            torch.zeros_like(self.roll_int),
            torch.where(can_integrate_roll, roll_int_next, self.roll_int),
        )
        roll_force = self.roll_kp * roll_err + self.roll_kd * roll_rate + self.roll_ki * self.roll_int

        # Soft leg-length limit barrier (prevents slamming into knee stops on extreme slopes)
        low_pen = (self.low + self.limit_margin_m - self.length).clamp_min(0.0)
        high_pen = (self.length - (self.high - self.limit_margin_m)).clamp_min(0.0)
        f_barrier = self.limit_barrier_kp * (low_pen - high_pen)

        # ---- Grounded / Crouch / Landing radial force ----
        l_target_use = l_target.clone()
        # Smooth ramp during CROUCH so feet stay planted on the ground (no self-induced free-fall!)
        crouch_l_end = (0.26 - 0.095 * self.jump_power).clamp(self.low + 0.035, 0.25)
        crouch_s = (self.phase_t / self.crouch_ramp_s).clamp(0.0, 1.0)
        crouch_l = torch.lerp(self.crouch_start_length, crouch_l_end, crouch_s)
        l_target_use = torch.where(is_crouch[:, None], crouch_l[:, None].expand(n, 2), l_target_use)

        # Smooth blend during LANDING
        land_s = (self.phase_t / self.land_duration_s).clamp(0.0, 1.0)
        l_land_blend = torch.lerp(self.land_start_length[:, None], l_target, land_s[:, None])
        l_target_use = torch.where(is_land[:, None], l_land_blend, l_target_use)

        kp_l = torch.where(
            is_land,
            torch.lerp(torch.full_like(land_s, self.land_kp_start),
                       torch.full_like(land_s, self.vmc["length_kp"]), land_s),
            torch.full_like(land_s, self.vmc["length_kp"]),
        )
        kd_l = torch.where(
            is_land,
            torch.lerp(torch.full_like(land_s, self.land_kd_start),
                       torch.full_like(land_s, self.vmc["length_kd"]), land_s),
            torch.full_like(land_s, self.vmc["length_kd"]),
        )

        if independent_legs:
            force_gnd = (kp_l[:, None] * (l_target_use - self.length)
                         - kd_l[:, None] * dl
                         - roll_force[:, None] * self.twolane
                         + f_grav)
        else:
            f_common = kp_l * (l_target_use.mean(-1) - l_mean) - kd_l * dl_mean
            dl_diff = 0.5 * (dl[:, 0] - dl[:, 1])
            f_diff = -roll_force - self.diff_length_kd * dl_diff
            force_gnd = f_common[:, None] + f_diff[:, None] * self.twolane + f_barrier + f_grav

        # Never yank wheels off the ground during CROUCH
        force_gnd = torch.where(
            is_crouch[:, None],
            force_gnd.clamp_min(self.crouch_min_force_n),
            force_gnd,
        )

        # ---- LAUNCH radial force ----
        f_launch_mag = (170.0 + 310.0 * self.jump_power).clamp(220.0, 620.0)
        force_launch = f_launch_mag[:, None] - roll_force[:, None] * self.twolane

        # ---- AIRBORNE radial force (zero gravity FF, active leg tuck -> pre-landing extension) ----
        tuck_hold_now = (0.08 + 0.10 * self.jump_power).clamp(0.08, 0.24)
        in_tuck = (~self.unplanned_air) & (self.phase_t < tuck_hold_now)
        l_air_ready = l_target.mean(-1).clamp(0.24, self.land_ready_length_m)
        l_air_target = torch.where(in_tuck, torch.full_like(l_air_ready, self.tuck_length_m), l_air_ready)
        force_air = self.air_length_kp * (l_air_target[:, None] - self.length) - self.air_length_kd * dl

        force = torch.where(is_launch[:, None], force_launch, force_gnd)
        force = torch.where(is_air[:, None], force_air, force)

        # ---- Sagittal swing torque ----
        sync = (self.c["sync_kp"] * (theta[:, 1] - theta[:, 0])
                + self.c["sync_kd"] * (theta_rate[:, 1] - theta_rate[:, 0]))
        swing_gnd = 0.5 * th_lqr[:, None] + sync[:, None] * self.twolane

        # Extra torso pitch stabilization during explosive LAUNCH
        swing_launch = (
            swing_gnd
            - 0.5 * (self.launch_pitch_kp * (pitch - pitch_ref) + self.launch_pitch_kd * pitch_rate)[:, None]
        )

        # Airborne: passive body-frame leg hold + negative-feedback torso pitch stabilization
        # Note: +swing rotates leg forward (+theta_body) AND pitches torso nose-down (+pitch),
        # so both (-theta_body) and (-pitch) are strictly negative feedback in free-fall!
        theta_body_air = values[:, 12] + theta_ref + (0.06 * vx_ref_cmd).clamp(-0.12, 0.12)
        sync_body = (self.c["sync_kp"] * (theta_body[:, 1] - theta_body[:, 0])
                     + self.c["sync_kd"] * (rates[:, 1, 0] - rates[:, 0, 0]))
        swing_air = (
            -self.air_theta_kp * (theta_body - theta_body_air[:, None])
            - self.air_theta_kd * rates[..., 0]
            - self.air_leg_pitch_kp * (pitch - pitch_ref)[:, None]
            - self.air_leg_pitch_kd * pitch_rate[:, None]
            + sync_body[:, None] * self.twolane
        )
        swing = torch.where(is_launch[:, None], swing_launch, swing_gnd)
        swing = torch.where(is_air[:, None], swing_air, swing)

        leg_torque = (jac.transpose(-1, -2) @ torch.stack((swing, force), -1).unsqueeze(-1)).squeeze(-1)

        # ---- Yaw & Wheel torque ----
        yaw_err = yaw_ref_cmd - yaw_next
        yaw_int_next = (self.yaw_int + self.dt * yaw_err).clamp(-self.yaw_int_max, self.yaw_int_max)
        self.yaw_int = torch.where(
            is_gnd | is_crouch,
            yaw_int_next,
            torch.where(is_air | is_launch, torch.zeros_like(self.yaw_int), self.yaw_int),
        )
        yaw_torque = (
            self.yaw_kp * yaw_err
            + self.yaw_ki * self.yaw_int
            - self.yaw_kd * yaw_derivative
        ).clamp(-self.yaw_torque_max, self.yaw_torque_max)
        yaw_torque = torch.where(is_launch | is_air, torch.zeros_like(yaw_torque), yaw_torque)

        wheel_gnd = 0.5 * tw_lqr[:, None] - yaw_torque[:, None] * self.twolane
        # Airborne reaction-wheel pitch stabilization (+wheel torque => -Y nose-up torso reaction)
        wheel_air = (
            self.air_pitch_kp * (pitch - pitch_ref)[:, None]
            + self.air_pitch_kd * pitch_rate[:, None]
            - self.air_wheel_kd * dq_wheel
        )
        wheel = torch.where(is_air[:, None], wheel_air, wheel_gnd)

        # ---- Hip abduction / splay torque with exact 3D gravity + dynamic load FF + anti-stiction I ----
        hip_err = hip_target - q_hip
        hip_int_next = (self.hip_int + self.dt * hip_err).clamp(-self.hip_int_max, self.hip_int_max)
        self.hip_int = torch.where(
            is_gnd[:, None],
            hip_int_next,
            torch.where((is_air | is_launch)[:, None], torch.zeros_like(self.hip_int), self.hip_int),
        )
        phi_hip_world = q_hip + roll[:, None]
        tau_hip_static = -(
            self.hip_ff_cos * phi_hip_world.cos()
            + self.hip_ff_sin * self.length * theta_body.cos() * phi_hip_world.sin()
        ) * theta.cos()
        f_extra_load = (force - f_grav).clamp_min(0.0)
        tau_hip_dyn = -0.80 * f_extra_load * y_rel * theta.cos()
        tau_hip_ff = torch.where(is_air[:, None], torch.zeros_like(tau_hip_static), tau_hip_static + tau_hip_dyn)
        hip = self.hip_kp * hip_err + self.hip_ki * self.hip_int - self.hip_kd * dq_hip + tau_hip_ff

        torque = torch.cat((hip.unsqueeze(-1), leg_torque, wheel.unsqueeze(-1)), -1).reshape(-1, 8)
        torque = torch.maximum(torch.minimum(torque, self.caps), -self.caps)

        # Recover actual saturated radial force for next tick's ground-force observer
        tau_leg_sat = torque.reshape(-1, 2, 4)[..., 1:3]
        dtheta_j = jac[..., 0, 1]
        dlen_j = jac[..., 1, 1]
        safe_dl = torch.where(
            dlen_j.abs() > 1e-4, dlen_j, torch.copysign(torch.full_like(dlen_j, 1e-4), dlen_j)
        )
        if self.enable_jump_fsm:
            self.prev_f_l = (tau_leg_sat[..., 1] + dtheta_j * tau_leg_sat[..., 0]) / safe_dl
        return torque
