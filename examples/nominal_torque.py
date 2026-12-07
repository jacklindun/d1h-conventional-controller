"""Evaluate one control tick at the nominal joint pose."""

import torch

from d1h_controller import GSLQRVMCController


def main():
    controller = GSLQRVMCController(1, dtype=torch.float64, enable_jump_fsm=False)
    quat = controller.tensor([[0., 0., 0., 1.]])
    omega = controller.tensor([[0., 0., 0.]])
    q = controller.tensor([controller.params["assets"]["standing_q"]])
    torque = controller(quat, omega, q, torch.zeros_like(q), vx_cmd=0.)
    print("Joint order:", controller.params["assets"]["joint_order"])
    print("Torque (N m):", torque[0].tolist())


if __name__ == "__main__":
    main()
