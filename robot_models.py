# -*- coding: utf-8 -*-
"""
最小化的机器人模型实现，用于在示例脚本中提供必要接口。

包含：
- `RobotArmModel`：`forward_kinematics`, `calculate_joint_torques`, 属性 `shoulder_height`
- `RobotLegModel`：用于占位的简单实现
- `RobotWholeBodyModel`：占位实现

如果你有更精确的模型，请用原始模型替换本文件。
"""
import numpy as np

class RobotArmModel:
    def __init__(self, link_lengths=None):
        # 简单的两连杆模型，单位米
        if link_lengths is None:
            self.link_lengths = [0.25, 0.25, 0.15]
        else:
            self.link_lengths = link_lengths

        # 肩部高度（用于绘图参考）
        self.shoulder_height = 0.2

    def forward_kinematics(self, joint_angles):
        """返回一个字典，包含末端执行器位置 `end_effector`（3 元组）。

        joint_angles 假设以度为单位：[肩, 肘, 腕]
        使用非常简化的平面几何计算（x-z 平面），y 设为 0。
        """
        # 取前两个关节做平面运动
        theta1 = np.deg2rad(joint_angles[0])
        theta2 = np.deg2rad(joint_angles[1]) if len(joint_angles) > 1 else 0.0

        l1 = self.link_lengths[0]
        l2 = self.link_lengths[1]

        x = l1 * np.cos(theta1) + l2 * np.cos(theta1 + theta2)
        z = self.shoulder_height + l1 * np.sin(theta1) + l2 * np.sin(theta1 + theta2)
        y = 0.0

        return {'end_effector': np.array([x, y, z])}

    def calculate_joint_torques(self, joint_angles, joint_velocities):
        """返回各关节扭矩的列表（N·m），这里用简单的估算值作为占位。

        为避免影响主流程，输出数量与关节数对应。
        """
        n = max(len(joint_angles), 3)
        # 简单占位：肩关节最大扭矩，随着角度增加略增
        torques = []
        for i in range(n):
            angle = joint_angles[i] if i < len(joint_angles) else 0.0
            torque = 5.0 + 0.05 * abs(angle)  # N·m
            torques.append(torque)

        return torques


class RobotLegModel:
    def __init__(self):
        # 添加髋关节高度属性
        self.hip_height = 0.4  # 默认高度值，单位米

    def forward_kinematics(self, joint_angles):
        # 返回占位的腿端位置
        return {'end_effector': np.array([0.0, 0.0, 0.0])}

    def calculate_joint_torques(self, *args, **kwargs):
        return [1.0, 1.0, 1.0]


class RobotWholeBodyModel:
    def __init__(self):
        self.arm = RobotArmModel()
        self.leg = RobotLegModel()
        # 添加躯干长度属性（单位：米）
        self.torso_length = 0.8  # 合理的躯干长度默认值

    def compute_whole_body_state(self):
        return {}
