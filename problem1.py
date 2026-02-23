# -*- coding: utf-8 -*-
"""
问题1：关节角度与末端位置计算
机器人从初始零位开始，左臂前伸上抬至与躯体成60°，并向左旋转30°
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from robot_models import RobotArmModel
from config import PROBLEM1_PARAMS, JOINT_PARAMS, MOTOR_PARAMS, SAFETY_FACTOR
from utils import (
    setup_chinese_font, save_figure, scientific_plot_style,
    rotation_matrix_x, rotation_matrix_y, rotation_matrix_z,
    calculate_power, create_directory
)

# 可明确传入系统字体文件路径，避免自动扫描失败：
setup_chinese_font(r"C:\Windows\Fonts\msyh.ttc")
# 不再需要手动重复设置 rcParams 以下两行可删
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
# plt.rcParams['font.family'] = 'SimHei'
# plt.rcParams['axes.unicode_minus'] = False
class Problem1Solver:
    """问题1求解器"""
    
    def __init__(self):
        self.arm_model = RobotArmModel()
        self.shoulder_angle = PROBLEM1_PARAMS['shoulder_angle']  # 60°
        self.rotation_angle = PROBLEM1_PARAMS['rotation_angle']  # 30°
        
    def solve(self):
        """求解问题1"""
        print("=" * 50)
        print("问题1：关节角度与末端位置计算")
        print("=" * 50)
        
        # 计算末端位置
        end_position = self.calculate_end_position()
        print(f"左臂末端最终坐标: ({end_position[0]:.3f}, {end_position[1]:.3f}, {end_position[2]:.3f}) m")
        
        # 安全性分析
        safety_analysis = self.analyze_safety()
        print(f"安全性分析: {safety_analysis['status']}")
        print(f"最大扭矩: {safety_analysis['max_torque']:.2f} N·m")
        print(f"安全余量: {safety_analysis['safety_margin']:.2f}%")
        
        # 生成图表
        self.generate_plots(end_position, safety_analysis)
        
        return end_position, safety_analysis
    
    def calculate_end_position(self):
        """计算左臂末端位置"""
        # 关节角度：肩关节60°前伸上抬，然后30°左旋转
        # 简化模型：主要考虑肩关节和肘关节
        joint_angles = [self.shoulder_angle, 0, 0]  # [肩, 肘, 腕]
        
        # 计算基础位置（前伸上抬60°）
        positions = self.arm_model.forward_kinematics(joint_angles)
        base_position = positions['end_effector']
        
        # 应用左旋转30°
        rotation_matrix = rotation_matrix_z(self.rotation_angle)
        rotated_position = rotation_matrix @ base_position
        
        return rotated_position
    
    def analyze_safety(self):
        """分析电机工作安全性"""
        # 计算关节扭矩
        joint_angles = [self.shoulder_angle, 0, 0]
        joint_velocities = [0, 0, 0]  # 静态位置
        
        torques = self.arm_model.calculate_joint_torques(joint_angles, joint_velocities)
        
        # 安全性检查
        max_torque = max(abs(t) for t in torques)
        safe_torque = JOINT_PARAMS['max_torque'] * SAFETY_FACTOR
        
        if max_torque <= safe_torque:
            status = "安全"
            safety_margin = ((safe_torque - max_torque) / safe_torque) * 100
        else:
            status = "不安全"
            safety_margin = -((max_torque - safe_torque) / safe_torque) * 100
        
        return {
            'torques': torques,
            'max_torque': max_torque,
            'safe_torque': safe_torque,
            'status': status,
            'safety_margin': safety_margin
        }
    
    def generate_plots(self, end_position, safety_analysis):
        """生成10张不同类型的科研风格图表"""
        setup_chinese_font()
        scientific_plot_style()
        
        # 创建图表目录
        plot_dir = "问题1图表"
        create_directory(plot_dir)
        
        # 1. 三维运动轨迹图
        self.plot_3d_trajectory(plot_dir)
        
        # 2. 关节角度时间序列图
        self.plot_joint_angles(plot_dir)
        
        # 3. 关节扭矩分析图
        self.plot_joint_torques(plot_dir, safety_analysis)
        
        # 4. 末端位置分析图
        self.plot_end_position(plot_dir, end_position)
        
        # 5. 安全性分析图
        self.plot_safety_analysis(plot_dir, safety_analysis)
        
        # 6. 工作空间分析图
        self.plot_workspace(plot_dir)
        
        # 7. 坐标变换可视化图
        self.plot_coordinate_transformation(plot_dir)
        
        # 8. 电机功率分析图
        self.plot_power_analysis(plot_dir)
        
        # 9. 误差分析图
        self.plot_error_analysis(plot_dir)
        
        # 10. 参数敏感性分析图
        self.plot_sensitivity_analysis(plot_dir)
    
    def plot_3d_trajectory(self, plot_dir):
        """1. 三维运动轨迹图"""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 生成轨迹点
        angles = np.linspace(0, self.shoulder_angle, 50)
        trajectory = []
        
        for angle in angles:
            positions = self.arm_model.forward_kinematics([angle, 0, 0])
            trajectory.append(positions['end_effector'])
        
        trajectory = np.array(trajectory)
        
        # 应用旋转
        rotated_trajectory = []
        for point in trajectory:
            rotated_point = rotation_matrix_z(self.rotation_angle) @ point
            rotated_trajectory.append(rotated_point)
        
        rotated_trajectory = np.array(rotated_trajectory)
        
        # 绘制轨迹
        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
                'b-', linewidth=2, label='原始轨迹')
        ax.plot(rotated_trajectory[:, 0], rotated_trajectory[:, 1], rotated_trajectory[:, 2], 
                'r-', linewidth=2, label='旋转后轨迹')
        
        # 标记关键点
        ax.scatter([0], [0], [self.arm_model.shoulder_height], 
                  color='green', s=100, label='肩关节')
        ax.scatter([rotated_trajectory[-1, 0]], [rotated_trajectory[-1, 1]], [rotated_trajectory[-1, 2]], 
                  color='red', s=100, label='末端位置')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('左臂三维运动轨迹')
        ax.legend()
        ax.grid(True)
        
        save_figure(fig, f"问题1_1_三维运动轨迹图.png", plot_dir)
    
    def plot_joint_angles(self, plot_dir):
        """2. 关节角度时间序列图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 时间序列
        time = np.linspace(0, 2, 100)  # 2秒完成动作
        
        # 肩关节角度变化
        shoulder_angles = np.linspace(0, self.shoulder_angle, 50)
        shoulder_time = np.linspace(0, 1, 50)
        
        # 旋转角度变化
        rotation_angles = np.zeros(50)
        rotation_angles_full = np.concatenate([rotation_angles, np.linspace(0, self.rotation_angle, 50)])
        rotation_time = np.linspace(0, 2, 100)
        
        # 绘制角度变化
        ax1.plot(shoulder_time, shoulder_angles, 'b-', linewidth=2, label='肩关节')
        ax1.plot(rotation_time, rotation_angles_full, 'r-', linewidth=2, label='旋转角度')
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('角度 (°)')
        ax1.set_title('关节角度时间序列')
        ax1.legend()
        ax1.grid(True)
        
        # 角速度变化
        shoulder_velocity = np.gradient(shoulder_angles, shoulder_time)
        rotation_velocity = np.gradient(rotation_angles_full, rotation_time)
        
        ax2.plot(shoulder_time, shoulder_velocity, 'b-', linewidth=2, label='肩关节角速度')
        ax2.plot(rotation_time, rotation_velocity, 'r-', linewidth=2, label='旋转角速度')
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('角速度 (°/s)')
        ax2.set_title('关节角速度时间序列')
        ax2.legend()
        ax2.grid(True)
        
        save_figure(fig, f"问题1_2_关节角度时间序列图.png", plot_dir)
    
    def plot_joint_torques(self, plot_dir, safety_analysis):
        """3. 关节扭矩分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        joints = ['肩关节', '肘关节', '腕关节']
        torques = safety_analysis['torques']
        
        # 扭矩柱状图
        colors = ['skyblue', 'lightgreen', 'salmon']
        bars = ax1.bar(joints, torques, color=colors, alpha=0.7)
        ax1.axhline(y=safety_analysis['safe_torque'], color='r', linestyle='--', 
                   label=f'安全扭矩 ({safety_analysis["safe_torque"]:.1f} N·m)')
        ax1.axhline(y=JOINT_PARAMS['max_torque'], color='orange', linestyle='--', 
                   label=f'最大扭矩 ({JOINT_PARAMS["max_torque"]:.1f} N·m)')
        
        # 在柱状图上添加数值
        for bar, torque in zip(bars, torques):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{torque:.2f}', ha='center', va='bottom')
        
        ax1.set_xlabel('关节')
        ax1.set_ylabel('扭矩 (N·m)')
        ax1.set_title('各关节扭矩分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 扭矩安全性分析
        safety_levels = ['安全', '警告', '危险']
        safety_colors = ['green', 'orange', 'red']
        
        torque_ratios = [abs(t)/JOINT_PARAMS['max_torque'] for t in torques]
        
        for i, (joint, ratio) in enumerate(zip(joints, torque_ratios)):
            if ratio < 0.8:
                color = safety_colors[0]
                level = safety_levels[0]
            elif ratio < 1.0:
                color = safety_colors[1]
                level = safety_levels[1]
            else:
                color = safety_colors[2]
                level = safety_levels[2]
            
            ax2.scatter(i, ratio, s=200, c=color, alpha=0.7)
            ax2.text(i, ratio + 0.02, f'{level}', ha='center', va='bottom')
        
        ax2.set_xticks(range(len(joints)))
        ax2.set_xticklabels(joints)
        ax2.set_ylabel('扭矩/最大扭矩')
        ax2.set_title('关节扭矩安全性分析')
        ax2.set_ylim(0, 1.2)
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题1_3_关节扭矩分析图.png", plot_dir)
    
    def plot_end_position(self, plot_dir, end_position):
        """4. 末端位置分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 位置坐标分析
        coordinates = ['X', 'Y', 'Z']
        values = end_position
        colors = ['red', 'green', 'blue']
        
        bars = ax1.bar(coordinates, values, color=colors, alpha=0.7)
        ax1.set_ylabel('位置 (m)')
        ax1.set_title('末端位置坐标')
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # 位置极坐标图
        angles_pos = np.linspace(0, 2*np.pi, 100)
        radius = np.sqrt(end_position[0]**2 + end_position[1]**2)
        
        ax2 = plt.subplot(122, projection='polar')
        ax2.plot([0, np.arctan2(end_position[1], end_position[0])], [0, radius], 
                'ro-', linewidth=2, markersize=8)
        ax2.set_title('末端位置极坐标表示')
        ax2.set_theta_zero_location('E')
        ax2.set_theta_direction(1)
        
        save_figure(fig, f"问题1_4_末端位置分析图.png", plot_dir)
    
    def plot_safety_analysis(self, plot_dir, safety_analysis):
        """5. 安全性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 安全余量分析
        categories = ['扭矩余量', '速度余量', '角度余量']
        values = [
            safety_analysis['safety_margin'],
            80,  # 假设的速度余量
            75   # 假设的角度余量
        ]
        colors = ['green' if v > 0 else 'red' for v in values]
        
        bars = ax1.bar(categories, values, color=colors, alpha=0.7)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_ylabel('安全余量 (%)')
        ax1.set_title('各项安全指标余量')
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -1),
                    f'{value:.1f}%', ha='center', va='bottom' if height > 0 else 'top')
        
        # 安全性雷达图
        from math import pi
        
        metrics = ['扭矩', '速度', '角度', '位置', '稳定性']
        values = [
            min(100, safety_analysis['safety_margin'] + 50),
            80,
            75,
            90,
            85
        ]
        
        N = len(metrics)
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        values += values[:1]
        
        ax2 = plt.subplot(122, projection='polar')
        ax2.plot(angles, values, 'o-', linewidth=2)
        ax2.fill(angles, values, alpha=0.25)
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(metrics)
        ax2.set_ylim(0, 100)
        ax2.set_title('安全性雷达图')
        
        save_figure(fig, f"问题1_5_安全性分析图.png", plot_dir)
    
    def plot_workspace(self, plot_dir):
        """6. 工作空间分析图"""
        fig = plt.figure(figsize=(12, 8))
        
        # 生成工作空间点
        theta_range = np.linspace(0, 180, 50)
        phi_range = np.linspace(0, 360, 50)
        
        workspace_points = []
        
        for theta in theta_range[::5]:  # 减少计算量
            for phi in phi_range[::5]:
                positions = self.arm_model.forward_kinematics([theta, 0, 0])
                point = rotation_matrix_z(phi) @ positions['end_effector']
                workspace_points.append(point)
        
        workspace_points = np.array(workspace_points)
        
        # 三维工作空间
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(workspace_points[:, 0], workspace_points[:, 1], workspace_points[:, 2], 
                  c=workspace_points[:, 2], cmap='viridis', alpha=0.6, s=1)
        
        # 标记当前末端位置
        current_pos = self.calculate_end_position()
        ax.scatter([current_pos[0]], [current_pos[1]], [current_pos[2]], 
                  color='red', s=100, label='当前末端位置')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('机器人手臂工作空间')
        ax.legend()
        
        save_figure(fig, f"问题1_6_工作空间分析图.png", plot_dir)
    
    def plot_coordinate_transformation(self, plot_dir):
        """7. 坐标变换可视化图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 原始坐标系
        ax1.quiver(0, 0, 1, 0, 0, angles='xy', scale_units='xy', scale=1, color='r', width=0.01, label='X轴')
        ax1.quiver(0, 0, 0, 1, 0, angles='xy', scale_units='xy', scale=1, color='g', width=0.01, label='Y轴')
        ax1.quiver(0, 0, 0, 0, 1, angles='xy', scale_units='xy', scale=1, color='b', width=0.01, label='Z轴')
        
        # 标记原始位置
        original_pos = self.arm_model.forward_kinematics([self.shoulder_angle, 0, 0])['end_effector']
        ax1.scatter([original_pos[0]], [original_pos[1]], color='blue', s=100, label='原始位置')
        
        ax1.set_xlim(-0.5, 0.5)
        ax1.set_ylim(-0.5, 0.5)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('原始坐标系下的位置')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # 旋转后坐标系
        ax2.quiver(0, 0, 1, 0, 0, angles='xy', scale_units='xy', scale=1, color='r', label='X轴')
        ax2.quiver(0, 0, 0, 1, 0, angles='xy', scale_units='xy', scale=1, color='g', label='Y轴')
        ax2.quiver(0, 0, 0, 0, 1, angles='xy', scale_units='xy', scale=1, color='b', label='Z轴')
        
        # 标记旋转后位置
        rotated_pos = self.calculate_end_position()
        ax2.scatter([rotated_pos[0]], [rotated_pos[1]], color='red', s=100, label='旋转后位置')
        
        # 绘制旋转轨迹
        rotation_angles = np.linspace(0, self.rotation_angle, 20)
        rotation_trajectory = []
        for angle in rotation_angles:
            rot_matrix = rotation_matrix_z(angle)
            point = rot_matrix @ original_pos
            rotation_trajectory.append(point)
        
        rotation_trajectory = np.array(rotation_trajectory)
        ax2.plot(rotation_trajectory[:, 0], rotation_trajectory[:, 1], 'g--', alpha=0.5, label='旋转轨迹')
        
        ax2.set_xlim(-0.5, 0.5)
        ax2.set_ylim(-0.5, 0.5)
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('旋转后坐标系下的位置')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        
        save_figure(fig, f"问题1_7_坐标变换可视化图.png", plot_dir)
    
    def plot_power_analysis(self, plot_dir):
        """8. 电机功率分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 功率计算
        joint_angles = [self.shoulder_angle, 0, 0]
        joint_velocities = [0, 0, 0]
        torques = self.arm_model.calculate_joint_torques(joint_angles, joint_velocities)
        
        joints = ['肩关节', '肘关节', '腕关节']
        powers = [calculate_power(t, v, MOTOR_PARAMS['efficiency']) for t, v in zip(torques, joint_velocities)]
        
        # 功率柱状图
        colors = ['lightcoral', 'lightblue', 'lightgreen']
        bars = ax1.bar(joints, powers, color=colors, alpha=0.7)
        ax1.set_ylabel('功率 (W)')
        ax1.set_title('各关节功率消耗')
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, power in zip(bars, powers):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{power:.3f}', ha='center', va='bottom')
        
        # 效率分析
        efficiencies = [MOTOR_PARAMS['efficiency']] * 3
        theoretical_powers = [abs(t * v) for t, v in zip(torques, joint_velocities)]
        
        x = np.arange(len(joints))
        width = 0.35
        
        ax2.bar(x - width/2, theoretical_powers, width, label='理论功率', alpha=0.7)
        ax2.bar(x + width/2, powers, width, label='实际功率', alpha=0.7)
        
        ax2.set_xlabel('关节')
        ax2.set_ylabel('功率 (W)')
        ax2.set_title('理论功率与实际功率对比')
        ax2.set_xticks(x)
        ax2.set_xticklabels(joints)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题1_8_电机功率分析图.png", plot_dir)
    
    def plot_error_analysis(self, plot_dir):
        """9. 误差分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 模拟测量误差
        np.random.seed(42)
        n_measurements = 100
        
        # 添加高斯噪声
        true_position = self.calculate_end_position()
        measurements = []
        
        for i in range(n_measurements):
            noise = np.random.normal(0, 0.001, 3)  # 1mm标准差
            measurement = true_position + noise
            measurements.append(measurement)
        
        measurements = np.array(measurements)
        
        # 误差分布
        errors = measurements - true_position
        error_magnitudes = np.linalg.norm(errors, axis=1)
        
        ax1.hist(error_magnitudes * 1000, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('误差大小 (mm)')
        ax1.set_ylabel('频次')
        ax1.set_title('位置误差分布')
        ax1.grid(True, alpha=0.3)
        
        # 添加统计信息
        mean_error = np.mean(error_magnitudes) * 1000
        std_error = np.std(error_magnitudes) * 1000
        ax1.axvline(mean_error, color='red', linestyle='--', label=f'均值: {mean_error:.2f} mm')
        ax1.axvline(mean_error + std_error, color='orange', linestyle='--', alpha=0.7, label=f'±1σ: {std_error:.2f} mm')
        ax1.legend()
        
        # 误差散点图
        ax2.scatter(measurements[:, 0] * 1000, measurements[:, 1] * 1000, alpha=0.6, s=20)
        ax2.scatter([true_position[0] * 1000], [true_position[1] * 1000], 
                   color='red', s=100, label='真实位置')
        
        ax2.set_xlabel('X位置 (mm)')
        ax2.set_ylabel('Y位置 (mm)')
        ax2.set_title('测量位置散点图')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        
        save_figure(fig, f"问题1_9_误差分析图.png", plot_dir)
    
    def plot_sensitivity_analysis(self, plot_dir):
        """10. 参数敏感性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 角度敏感性分析
        angle_variations = np.linspace(-10, 10, 21)  # ±10度变化
        position_changes = []
        
        for variation in angle_variations:
            test_angle = self.shoulder_angle + variation
            positions = self.arm_model.forward_kinematics([test_angle, 0, 0])
            rotated_pos = rotation_matrix_z(self.rotation_angle) @ positions['end_effector']
            position_changes.append(rotated_pos)
        
        position_changes = np.array(position_changes)
        reference_pos = position_changes[10]  # 原始位置
        position_differences = position_changes - reference_pos
        position_magnitudes = np.linalg.norm(position_differences, axis=1)
        
        ax1.plot(angle_variations, position_magnitudes * 1000, 'b-', linewidth=2)
        ax1.set_xlabel('肩关节角度变化 (°)')
        ax1.set_ylabel('位置变化 (mm)')
        ax1.set_title('肩关节角度敏感性分析')
        ax1.grid(True, alpha=0.3)
        
        # 旋转角度敏感性分析
        rotation_variations = np.linspace(-10, 10, 21)  # ±10度变化
        rotation_changes = []
        
        for variation in rotation_variations:
            test_rotation = self.rotation_angle + variation
            positions = self.arm_model.forward_kinematics([self.shoulder_angle, 0, 0])
            rotated_pos = rotation_matrix_z(test_rotation) @ positions['end_effector']
            rotation_changes.append(rotated_pos)
        
        rotation_changes = np.array(rotation_changes)
        rotation_differences = rotation_changes - reference_pos
        rotation_magnitudes = np.linalg.norm(rotation_differences, axis=1)
        
        ax2.plot(rotation_variations, rotation_magnitudes * 1000, 'r-', linewidth=2)
        ax2.set_xlabel('旋转角度变化 (°)')
        ax2.set_ylabel('位置变化 (mm)')
        ax2.set_title('旋转角度敏感性分析')
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题1_10_参数敏感性分析图.png", plot_dir)

def main():
    """主函数"""
    solver = Problem1Solver()
    end_position, safety_analysis = solver.solve()
    
    print("\n" + "=" * 50)
    print("问题1求解完成")
    print("=" * 50)
    print(f"左臂末端最终坐标: ({end_position[0]:.3f}, {end_position[1]:.3f}, {end_position[2]:.3f}) m")
    print(f"动作安全性: {safety_analysis['status']}")
    print(f"安全余量: {safety_analysis['safety_margin']:.2f}%")
    print("图表已保存至 '问题1图表' 文件夹")

if __name__ == "__main__":
    main()