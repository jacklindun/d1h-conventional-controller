# D1H Conventional Controller

D1H 双轮足机器人的 **400 Hz 传统控制器**。提供增益调度 LQR（GS-LQR）、虚拟模型控制（VMC）、偏航差速与髋重力前馈。代码可在 CPU 和 CUDA 上批量计算力矩，运行依赖 PyTorch 和 PyYAML。

## 快速运行

```bash
python -m pip install -e .
python examples/nominal_torque.py
python -m unittest discover -s tests -v
```

示例用名义站立关节角计算一拍力矩，可用于核对关节顺序和符号。

## 控制结构

1. **状态和虚拟腿。** 由机身姿态和每腿 thigh/calf 的角度与速度计算摆角 $\theta$、腿长 $l$ 以及两者的速度。轮半径与轮、腿关节速度用于估计纵向滚动速度，速度误差积分给出带限幅的位置误差。
2. **矢状面 GS-LQR。** 状态顺序为 $[\theta, \dot\theta, s, \dot s, \alpha, \dot\alpha]$，其中 $\alpha$ 是机身俯仰。以腿长索引 21 个增益节点，线性插值后输出双轮合力矩 $T_w$ 和双腿合摆动力矩 $T_h$。
3. **VMC 和三维解耦。** 腿长 PD、重力前馈、横滚差动力及双腿摆角同步共同给出每腿虚拟力矩和径向力。通过 $\tau_{\rm leg}=J^\mathsf{T}[T_\theta,F_l]^\mathsf{T}$ 转为 thigh/calf 力矩。偏航修正分配到双轮，髋关节独立施加位置控制和重力前馈。
4. **运行模式。** `enable_jump_fsm=False` 走持续接地的 3D 控制路径。`legacy_phase1=True` 使用原 Phase 1 控制律。可选腾空状态机包含接地、下蹲、起跳、腾空与落地五个阶段。

## 接口

| 输入或输出 | 形状与单位 |
|---|---|
| `quat` | `[N, 4]`，机身姿态四元数，顺序 XYZW |
| `omega` | `[N, 3]`，世界坐标中的机身角速度，rad/s |
| `q`、`dq` | `[N, 8]`，关节角和角速度，rad 与 rad/s |
| `l_cmd` | 标量或 `[N]` 指定平均腿长，`[N, 2]` 指定左右腿，m |
| `vx_cmd`、`yaw_cmd` | 前向速度 m/s 与偏航速度 rad/s |
| 返回力矩 | `[N, 8]`，N·m，腿关节限幅 ±80，轮关节限幅 ±12 |

每隔 **2.5 ms** 调用一次。始终使用同一控制器实例保存跨步状态。环境复位时调用 `controller.reset_envs(env_ids)`，整批复位时调用 `controller.reset()`。其余角度指令见控制器的类文档。

关节顺序为 `FL_hip, FL_thigh, FL_calf, FL_foot, FR_hip, FR_thigh, FR_calf, FR_foot`，正式关节名带 `_joint` 后缀，foot 为轮轴关节。机身坐标采用 +X 前、+Y 左、+Z 上。

## 目录与增益重算

| 路径 | 内容 |
|---|---|
| `src/d1h_controller/gs_lqr_vmc_controller.py` | 常规控制器、三维补偿和控制器状态 |
| `src/d1h_controller/kinematics.py` | 虚拟腿运动学和解析雅可比 |
| `src/d1h_controller/config/d1h_gs_lqr_params.yaml` | 几何、质量和惯量、增益表与控制参数 |
| `src/d1h_controller/design_lqr.py` | 冻结腿长线性化、零阶保持离散化与 DARE 求解 |

```bash
python -m pip install -e '.[design]'
python -m d1h_controller.design_lqr --output refit_params.yaml
```

重算工具读取仓库内的数值模型，验证增益节点和插值中点的闭环极点，再写入新文件。自定义参数可以通过 `GSLQRVMCController(..., params_path="refit_params.yaml")` 加载。

测试覆盖雅可比中心差分、虚功方向、力矩限幅、选择性复位、接地模式、髋补偿与腾空反作用轮方向。另可用已有 Phase 1 轨迹进行数值回放。

```bash
D1H_PHASE1_GOLDEN=/path/to/phase1_lqr_golden_200steps.json python -m unittest discover -s tests -v
```

本仓库交付控制算法、参数和离线验证工具。仿真场景、机器人模型文件、策略权重和训练产物留在原项目。许可证见 [LICENSE](LICENSE)。
