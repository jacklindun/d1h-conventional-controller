"""Fit the 400 Hz LQR table of the symmetric, frozen-length D1H model."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, solve_discrete_are
import yaml

from .paths import PARAMS


def rotate(angle, point):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]) @ point


def leg_inertias(legs, length):
    leg_data = []
    for leg in legs:
        a, b = leg["lengths_m"]
        delta = np.arccos(np.clip((length**2 - a*a - b*b) / (2*a*b), -1, 1))
        z1, z2 = leg["zero_angle_rad"]
        thigh = np.arctan2(b*np.sin(delta), a+b*np.cos(delta)) + z1
        calf = z2 - z1 - delta
        knee = rotate(-thigh, np.array([a*np.sin(z1), -a*np.cos(z1)]))
        for i, (part, q) in enumerate((("thigh", thigh), ("calf", thigh + calf))):
            center = rotate(-q, leg["thigh_calf_com_zero_xz_m"][i])
            center += (knee if i else 0) + np.array([0., length])
            link = leg["links"][f"{leg['side']}_{part}"]
            leg_data.append((link["mass_kg"], center, leg["thigh_calf_inertia_y"][i]))

    return leg_data


def linearize(assets, length, dt, gravity):
    """Coordinates r=(s, theta, alpha), rotations in the world X-Z plane.

    The thigh root is at (s-l*sin(theta), R+l*cos(theta)).
    Each leg COM relative to the wheel is rotated by +theta in X-Z.
    The trunk COM relative to the thigh root is rotated by -alpha in X-Z.
    The Jacobian of each COM gives M=sum(m J.T J)+rotational terms.
    At rest C vanishes and dG/dr is the Hessian of sum(m*g*z).
    The input follows dq_w=ds/R+dtheta and dtheta_body=dtheta+dalpha.
    """
    legs = assets["legs"]
    torso = assets["torso_with_locked_hips"]
    hinge_xz = np.mean([leg["thigh_origin_m"] for leg in legs], axis=0)[[0, 2]]
    body_x, body_z = np.array(torso["com_m"])[[0, 2]] - hinge_xz
    body_mass = torso["mass_kg"]
    radius = legs[0]["wheel_radius_m"]
    leg_data = leg_inertias(legs, length)

    # At alpha=0, trim theta to put the aggregate COM directly over the axle.
    mx = sum(m * p[0] for m, p, _ in leg_data)
    mz = body_mass * length + sum(m * p[1] for m, p, _ in leg_data)
    amp = np.hypot(mx, mz)
    theta = np.arctan2(mx, mz) + np.arcsin(body_mass * body_x / amp)
    # T_h contributes equally to theta and alpha.
    trim_t_h = -body_mass * gravity * body_x

    inertia = np.zeros((3, 3))
    hessian = np.zeros((3, 3))
    for leg in legs:
        wheel = leg["links"][f"{leg['side']}_foot"]
        inertia[0, 0] += wheel["mass_kg"] + leg["wheel_spin_inertia"] / radius**2
    for mass, point, spin_i in leg_data:
        x, z = rotate(theta, point)
        jac = np.array([[1., -z, 0.], [0., x, 0.]])
        inertia += mass * jac.T @ jac
        inertia[1, 1] += spin_i
        hessian[1, 1] -= mass * gravity * z

    jac = np.array([[1., -length*np.cos(theta), body_z],
                    [0., -length*np.sin(theta), -body_x]])
    inertia += body_mass * jac.T @ jac
    inertia[2, 2] += torso["inertia_kg_m2"][1][1]
    hessian[1, 1] -= body_mass * gravity * length * np.cos(theta)
    hessian[2, 2] -= body_mass * gravity * body_z
    actuation = np.array([[1/radius, 0.], [1., 1.], [0., 1.]])

    order = [2, 0, 4]  # positions (s, theta, alpha) within the paper state order
    rates = [3, 1, 5]
    a, b = np.zeros((6, 6)), np.zeros((6, 2))
    a[order, rates] = 1.
    a[np.ix_(rates, order)] = -np.linalg.solve(inertia, hessian)
    b[rates] = np.linalg.solve(inertia, actuation)
    transition = np.zeros((8, 8))
    transition[:6, :6], transition[:6, 6:] = a, b
    discrete = expm(transition * dt)
    return discrete[:6, :6], discrete[:6, 6:], theta, trim_t_h


def refit(config):
    """Recompute gains and gravity feedforward from the YAML mechanical data."""
    assets = config["assets"]
    schedule = config["lqr"]
    dt, gravity = config["dt_s"], config["gravity_m_s2"]
    nodes = np.asarray(schedule["nodes_m"])
    q, r = np.diag(schedule["q_diagonal"]), np.diag(schedule["r_diagonal"])
    gains, trim, radii = [], [], []
    for length in nodes:
        a, b, theta, torque = linearize(assets, length, dt, gravity)
        p = solve_discrete_are(a, b, q, r)
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        gains.append(k)
        trim.append((float(theta), float(torque)))
        radii.append(float(np.abs(np.linalg.eigvals(a - b @ k)).max()))

    midpoint_radii = []
    for index, length in enumerate((nodes[1:] + nodes[:-1]) / 2):
        a, b, _, _ = linearize(assets, length, dt, gravity)
        k = (gains[index] + gains[index+1]) / 2
        midpoint_radii.append(float(np.abs(np.linalg.eigvals(a - b @ k)).max()))
    if max(radii + midpoint_radii) >= 1.:
        raise ValueError("Unstable frozen model at a gain node or midpoint")

    def leg_height_moment(length):
        return sum(mass * location[1] for mass, location, _ in leg_inertias(assets["legs"], length))

    epsilon = 1e-5
    extra_mass = assets["torso_with_locked_hips"]["mass_kg"] - assets["torso"]["mass_kg"]
    gravity_forces = [
        float(.5 * gravity * (extra_mass + (
            leg_height_moment(length + epsilon) - leg_height_moment(length - epsilon)
        ) / (2 * epsilon)))
        for length in nodes
    ]
    table = np.asarray(gains).reshape(len(nodes), 12)
    diagnostics = {
        "nodes": len(nodes),
        "node_max_pole_modulus": max(radii),
        "midpoint_max_pole_modulus": max(midpoint_radii),
        "max_gain_delta": float(np.abs(table - schedule["k_row_major"]).max()),
    }
    schedule.update(k_row_major=table.tolist(), theta_trim_rad=[t[0] for t in trim],
                    t_h_trim_nm=[t[1] for t in trim])
    config["vmc"]["link_gravity_ff_nodes_n"] = gravity_forces
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=PARAMS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    diagnostics = refit(config)
    with args.output.open("x", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
