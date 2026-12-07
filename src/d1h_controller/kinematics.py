"""Sagittal wheel center and VMC, with +theta pointing the wheel forward."""
import torch


def polar(q, lengths, offset):
    # base_link: +X forward, +Y left, +Z up. +Y joint rotation points
    # the wheel backward. +theta rotates the downward leg toward +X.
    # q shape [..., 2] is thigh, calf; output and Jacobian rows are theta, l.
    first, second = (offset - torch.cumsum(q, dim=-1)).unbind(-1)
    a, b = lengths.unbind(-1)
    x2, d2 = b * second.sin(), b * second.cos()
    x, down = a * first.sin() + x2, a * first.cos() + d2
    length = torch.sqrt(x.square() + down.square()).clamp_min(1e-9)
    theta = torch.atan2(x, down)

    # For column i, dtheta=(down*dx-x*ddown)/l²,
    # dl=(x*dx+down*ddown)/l. The thigh rotates the whole leg.
    dtheta = (-down * d2 - x * x2) / length.square()
    dlength = (-x * d2 + down * x2) / length
    jacobian = torch.stack((-torch.ones_like(length), dtheta,
                            torch.zeros_like(length), dlength), dim=-1)
    return theta, length, jacobian.reshape(*q.shape[:-1], 2, 2)
