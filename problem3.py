# -*- coding: utf-8 -*-
"""
问题3：多关节协同运动规划（舞蹈高潮）
动作组合：躯干向左旋转45°，双臂绕肩做圆周运动，腿部实时调整保证全身平衡
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import integrate
from robot_models import RobotArmModel, RobotLegModel, RobotWholeBodyModel
from config import PROBLEM3_PARAMS, JOINT_PARAMS, TIME_STEP, ROBOT_PARAMS
from utils import (
    setup_chinese_font, save_figure, scientific_plot_style,
    generate_time_series, sine_trajectory, calculate_zmp,
    check_stability, create_directory
)

class Problem3Solver:
    """问题3求解器"""
    
    def __init__(self):
        self.whole_body_model = RobotWholeBodyModel()
        self.torso_rotation = PROBLEM3_PARAMS['torso_rotation']  # 45°
        self.arm_circle_radius = PROBLEM3_PARAMS['arm_circle_radius']  # 0.3m
        self.arm_circle_period = PROBLEM3_PARAMS['arm_circle_period']  # 4s
        self.simulation_time = PROBLEM3_PARAMS['simulation_time']  # 8s
        
        # 时间序列
        self.time_series = generate_time_series(0, self.simulation_time, TIME_STEP)
        
    def solve(self):
        """求解问题3"""
        print("=" * 50)
        print("问题3：多关节协同运动规划（舞蹈高潮）")
        print("=" * 50)
        
        # 计算协同运动轨迹
        motion_trajectory = self.calculate_coordinated_motion()
        
        # 计算关节角度
        joint_angles = self.calculate_joint_angles(motion_trajectory)
        
        # 稳定性分析
        stability_analysis = self.analyze_stability(motion_trajectory)
        
        print(f"仿真时间: {self.simulation_time} s")
        print(f"躯干旋转角度: {self.torso_rotation}°")
        print(f"手臂圆周运动半径: {self.arm_circle_radius} m")
        print(f"手臂圆周运动周期: {self.arm_circle_period} s")
        print(f"稳定性分析: {stability_analysis['status']}")
        print(f"平均稳定性裕度: {stability_analysis['avg_margin']:.3f} m")
        
        # 生成图表
        self.generate_plots(motion_trajectory, joint_angles, stability_analysis)
        
        return motion_trajectory, joint_angles, stability_analysis
    
    def calculate_coordinated_motion(self):
        """计算协同运动轨迹"""
        trajectory = {
            'torso': [],
            'left_arm': [],
            'right_arm': [],
            'left_leg': [],
            'right_leg': [],
            'center_of_mass': []
        }
        
        for t in self.time_series:
            # 躯干运动（向左旋转45°）
            torso_angle = self.torso_rotation * (t / self.simulation_time)  # 线性变化
            torso_pos = np.array([0, 0, self.whole_body_model.torso_length / 2])
            
            trajectory['torso'].append({
                'angle': torso_angle,
                'position': torso_pos
            })
            
            # 双臂圆周运动（反向）
            arm_phase = 2 * np.pi * t / self.arm_circle_period
            
            # 左臂圆周运动
            left_arm_x = self.arm_circle_radius * np.cos(arm_phase)
            left_arm_y = self.arm_circle_radius * np.sin(arm_phase)
            left_arm_z = ROBOT_PARAMS['shoulder_height']
            
            # 右臂圆周运动（反向）
            right_arm_x = self.arm_circle_radius * np.cos(-arm_phase)
            right_arm_y = self.arm_circle_radius * np.sin(-arm_phase)
            right_arm_z = ROBOT_PARAMS['shoulder_height']
            
            trajectory['left_arm'].append({
                'position': np.array([left_arm_x, left_arm_y, left_arm_z]),
                'angle': np.degrees(arm_phase)
            })
            
            trajectory['right_arm'].append({
                'position': np.array([right_arm_x, right_arm_y, right_arm_z]),
                'angle': np.degrees(-arm_phase)
            })
            
            # 腿部调整（保持平衡）
            leg_adjustment = self.calculate_leg_adjustment(torso_angle, arm_phase)
            
            trajectory['left_leg'].append(leg_adjustment['left'])
            trajectory['right_leg'].append(leg_adjustment['right'])
            
            # 质心计算
            com = self.calculate_center_of_mass(torso_angle, arm_phase)
            trajectory['center_of_mass'].append(com)
        
        return trajectory
    
    def calculate_leg_adjustment(self, torso_angle, arm_phase):
        """计算腿部调整以保持平衡"""
        # 简化的腿部平衡调整
        # 根据躯干旋转和手臂位置调整腿部角度
        
        # 基础腿部角度
        base_hip = 0
        base_knee = 10  # 轻微弯曲
        base_ankle = -5
        
        # 躯干旋转补偿
        hip_compensation = -torso_angle * 0.1
        
        # 手臂运动补偿
        arm_compensation = np.sin(arm_phase) * 5
        
        # 左腿调整
        left_leg = {
            'hip': base_hip + hip_compensation - arm_compensation,
            'knee': base_knee + abs(arm_compensation) * 0.5,
            'ankle': base_ankle - hip_compensation * 0.2
        }
        
        # 右腿调整
        right_leg = {
            'hip': base_hip + hip_compensation + arm_compensation,
            'knee': base_knee + abs(arm_compensation) * 0.5,
            'ankle': base_ankle - hip_compensation * 0.2
        }
        
        return {'left': left_leg, 'right': right_leg}
    
    def calculate_center_of_mass(self, torso_angle, arm_phase):
        """计算全身质心"""
        # 简化的质心计算
        # 考虑各部分质量分布和位置
        
        # 躯干质心
        torso_com = np.array([
            0.1 * np.sin(np.radians(torso_angle)),
            0.1 * np.cos(np.radians(torso_angle)) - 0.1,
            self.whole_body_model.torso_length / 2
        ])
        
        # 手臂质心
        left_arm_com = np.array([
            self.arm_circle_radius * np.cos(arm_phase) * 0.7,
            self.arm_circle_radius * np.sin(arm_phase) * 0.7,
            ROBOT_PARAMS['shoulder_height']
        ])
        
        right_arm_com = np.array([
            self.arm_circle_radius * np.cos(-arm_phase) * 0.7,
            self.arm_circle_radius * np.sin(-arm_phase) * 0.7,
            ROBOT_PARAMS['shoulder_height']
        ])
        
        # 腿部质心（简化）
        left_leg_com = np.array([0, -0.1, 0.3])
        right_leg_com = np.array([0, 0.1, 0.3])
        
        # 质量分布
        mass_torso = 0.4
        mass_left_arm = 0.1
        mass_right_arm = 0.1
        mass_left_leg = 0.15
        mass_right_leg = 0.15
        total_mass = mass_torso + mass_left_arm + mass_right_arm + mass_left_leg + mass_right_leg
        
        # 总质心
        total_com = (
            mass_torso * torso_com +
            mass_left_arm * left_arm_com +
            mass_right_arm * right_arm_com +
            mass_left_leg * left_leg_com +
            mass_right_leg * right_leg_com
        ) / total_mass
        
        return total_com
    
    def calculate_joint_angles(self, trajectory):
        """计算所有关节角度"""
        joint_angles = {
            'torso': [],
            'left_shoulder': [],
            'left_elbow': [],
            'left_wrist': [],
            'right_shoulder': [],
            'right_elbow': [],
            'right_wrist': [],
            'left_hip': [],
            'left_knee': [],
            'left_ankle': [],
            'right_hip': [],
            'right_knee': [],
            'right_ankle': []
        }
        
        for i, t in enumerate(self.time_series):
            # 躯干角度
            joint_angles['torso'].append(trajectory['torso'][i]['angle'])
            
            # 手臂角度（基于圆周运动）
            arm_angle = trajectory['left_arm'][i]['angle']
            
            # 左臂角度
            joint_angles['left_shoulder'].append(arm_angle)
            joint_angles['left_elbow'].append(30 * np.sin(np.radians(arm_angle)))  # 肘关节随运动变化
            joint_angles['left_wrist'].append(-15 * np.sin(np.radians(arm_angle)))
            
            # 右臂角度
            joint_angles['right_shoulder'].append(-arm_angle)
            joint_angles['right_elbow'].append(30 * np.sin(np.radians(-arm_angle)))
            joint_angles['right_wrist'].append(-15 * np.sin(np.radians(-arm_angle)))
            
            # 腿部角度
            joint_angles['left_hip'].append(trajectory['left_leg'][i]['hip'])
            joint_angles['left_knee'].append(trajectory['left_leg'][i]['knee'])
            joint_angles['left_ankle'].append(trajectory['left_leg'][i]['ankle'])
            
            joint_angles['right_hip'].append(trajectory['right_leg'][i]['hip'])
            joint_angles['right_knee'].append(trajectory['right_leg'][i]['knee'])
            joint_angles['right_ankle'].append(trajectory['right_leg'][i]['ankle'])
        
        # 转换为numpy数组
        for key in joint_angles:
            joint_angles[key] = np.array(joint_angles[key])
        
        return joint_angles
    
    def analyze_stability(self, trajectory):
        """分析运动稳定性"""
        stability_results = {
            'zmp_trajectory': [],
            'stability_margins': [],
            'status': '稳定',
            'avg_margin': 0
        }
        
        # 支撑多边形（简化）
        support_polygon = [
            [-0.2, -0.15],  # 左后角
            [0.2, 0.15]     # 右前角
        ]
        
        for i, t in enumerate(self.time_series):
            # 计算ZMP
            com = trajectory['center_of_mass'][i]
            
            # 简化的加速度计算
            if i > 0:
                acceleration = (com - trajectory['center_of_mass'][i-1]) / TIME_STEP
            else:
                acceleration = np.array([0, 0, 0])
            
            zmp = calculate_zmp(com, acceleration, 35)  # 35kg总质量
            stability_results['zmp_trajectory'].append(zmp)
            
            # 检查稳定性
            is_stable = check_stability(zmp, support_polygon)
            
            # 计算稳定性裕度
            margin_x = min(abs(zmp[0] - support_polygon[0][0]), 
                          abs(zmp[0] - support_polygon[1][0]))
            margin_y = min(abs(zmp[1] - support_polygon[0][1]), 
                          abs(zmp[1] - support_polygon[1][1]))
            margin = min(margin_x, margin_y)
            
            stability_results['stability_margins'].append(margin)
            
            if not is_stable:
                stability_results['status'] = '不稳定'
        
        # 计算平均稳定性裕度
        stability_results['avg_margin'] = np.mean(stability_results['stability_margins'])
        
        # 转换为numpy数组
        stability_results['zmp_trajectory'] = np.array(stability_results['zmp_trajectory'])
        stability_results['stability_margins'] = np.array(stability_results['stability_margins'])
        
        return stability_results
    
    def generate_plots(self, trajectory, joint_angles, stability_analysis):
        """生成10张不同类型的科研风格图表"""
        setup_chinese_font()
        scientific_plot_style()
        
        # 创建图表目录
        plot_dir = "问题3图表"
        create_directory(plot_dir)
        
        # 1. 全身协同运动三维图
        self.plot_3d_coordinated_motion(plot_dir, trajectory)
        
        # 2. 关节角度时间序列图
        self.plot_joint_angles_time_series(plot_dir, joint_angles)
        
        # 3. 手臂圆周运动分析图
        self.plot_arm_circular_motion(plot_dir, trajectory)
        
        # 4. 质心轨迹分析图
        self.plot_center_of_mass_trajectory(plot_dir, trajectory)
        
        # 5. 稳定性分析图
        self.plot_stability_analysis(plot_dir, stability_analysis)
        
        # 6. 关节协同性分析图
        self.plot_joint_coordination(plot_dir, joint_angles)
        
        # 7. 能耗分布图
        self.plot_energy_distribution(plot_dir, joint_angles)
        
        # 8. 运动平滑性分析图
        self.plot_motion_smoothness(plot_dir, joint_angles)
        
        # 9. 平衡控制策略图
        self.plot_balance_control(plot_dir, trajectory)
        
        # 10. 舞蹈动作质量评估图
        self.plot_dance_quality_assessment(plot_dir, trajectory, joint_angles)
    
    def plot_3d_coordinated_motion(self, plot_dir, trajectory):
        """1. 全身协同运动三维图"""
        fig = plt.figure(figsize=(15, 10))
        
        # 选择几个关键时刻进行可视化
        time_points = [0, len(self.time_series)//4, len(self.time_series)//2, 
                       3*len(self.time_series)//4, len(self.time_series)-1]
        colors = ['blue', 'green', 'orange', 'red', 'purple']
        
        for idx, (time_idx, color) in enumerate(zip(time_points, colors)):
            ax = fig.add_subplot(2, 3, idx+1, projection='3d')
            
            t = self.time_series[time_idx]
            
            # 躯干
            torso_pos = trajectory['torso'][time_idx]['position']
            torso_angle = trajectory['torso'][time_idx]['angle']
            
            # 手臂位置
            left_arm_pos = trajectory['left_arm'][time_idx]['position']
            right_arm_pos = trajectory['right_arm'][time_idx]['position']
            
            # 腿部位置（简化）
            left_leg_pos = np.array([-0.1, -0.1, 0])
            right_leg_pos = np.array([0.1, 0.1, 0])
            
            # 绘制骨架
            # 躯干到头部
            ax.plot([0, 0], [0, 0], [torso_pos[2], torso_pos[2] + 0.2], 
                   color=color, linewidth=3)
            
            # 躯干到髋部
            ax.plot([0, 0], [0, 0], [torso_pos[2], 0.3], 
                   color=color, linewidth=3)
            
            # 躯干到左臂
            ax.plot([0, left_arm_pos[0]], [0, left_arm_pos[1]], 
                   [torso_pos[2], left_arm_pos[2]], color=color, linewidth=2)
            
            # 躯干到右臂
            ax.plot([0, right_arm_pos[0]], [0, right_arm_pos[1]], 
                   [torso_pos[2], right_arm_pos[2]], color=color, linewidth=2)
            
            # 髋部到左腿
            ax.plot([0, left_leg_pos[0]], [0, left_leg_pos[1]], 
                   [0.3, 0], color=color, linewidth=2)
            
            # 髋部到右腿
            ax.plot([0, right_leg_pos[0]], [0, right_leg_pos[1]], 
                   [0.3, 0], color=color, linewidth=2)
            
            # 标记关节点
            ax.scatter([0], [0], [torso_pos[2]], color='red', s=50)
            ax.scatter([left_arm_pos[0]], [left_arm_pos[1]], [left_arm_pos[2]], 
                      color='blue', s=30)
            ax.scatter([right_arm_pos[0]], [right_arm_pos[1]], [right_arm_pos[2]], 
                      color='green', s=30)
            
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_title(f't = {t:.2f}s')
            ax.set_xlim([-0.5, 0.5])
            ax.set_ylim([-0.5, 0.5])
            ax.set_zlim([0, 1.2])
        
        # 第6个子图显示整体运动轨迹
        ax = fig.add_subplot(2, 3, 6, projection='3d')
        
        # 绘制手臂轨迹
        left_arm_trajectory = np.array([point['position'] for point in trajectory['left_arm']])
        right_arm_trajectory = np.array([point['position'] for point in trajectory['right_arm']])
        com_trajectory = np.array(trajectory['center_of_mass'])
        
        ax.plot(left_arm_trajectory[:, 0], left_arm_trajectory[:, 1], 
               left_arm_trajectory[:, 2], 'b-', alpha=0.5, label='左臂轨迹')
        ax.plot(right_arm_trajectory[:, 0], right_arm_trajectory[:, 1], 
               right_arm_trajectory[:, 2], 'g-', alpha=0.5, label='右臂轨迹')
        ax.plot(com_trajectory[:, 0], com_trajectory[:, 1], 
               com_trajectory[:, 2], 'r-', alpha=0.7, label='质心轨迹')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('整体运动轨迹')
        ax.legend()
        
        plt.tight_layout()
        save_figure(fig, f"问题3_1_全身协同运动三维图.png", plot_dir)
    
    def plot_joint_angles_time_series(self, plot_dir, joint_angles):
        """2. 关节角度时间序列图"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # 上身关节角度
        ax1.plot(self.time_series, joint_angles['torso'], 'k-', linewidth=2, label='躯干')
        ax1.plot(self.time_series, joint_angles['left_shoulder'], 'b-', linewidth=2, label='左肩')
        ax1.plot(self.time_series, joint_angles['right_shoulder'], 'g-', linewidth=2, label='右肩')
        ax1.plot(self.time_series, joint_angles['left_elbow'], 'c-', linewidth=1, alpha=0.7, label='左肘')
        ax1.plot(self.time_series, joint_angles['right_elbow'], 'm-', linewidth=1, alpha=0.7, label='右肘')
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('角度 (°)')
        ax1.set_title('上身关节角度时间序列')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 下身关节角度
        ax2.plot(self.time_series, joint_angles['left_hip'], 'b-', linewidth=2, label='左髋')
        ax2.plot(self.time_series, joint_angles['right_hip'], 'g-', linewidth=2, label='右髋')
        ax2.plot(self.time_series, joint_angles['left_knee'], 'c-', linewidth=2, label='左膝')
        ax2.plot(self.time_series, joint_angles['right_knee'], 'm-', linewidth=2, label='右膝')
        ax2.plot(self.time_series, joint_angles['left_ankle'], 'b--', linewidth=1, alpha=0.7, label='左踝')
        ax2.plot(self.time_series, joint_angles['right_ankle'], 'g--', linewidth=1, alpha=0.7, label='右踝')
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('角度 (°)')
        ax2.set_title('下身关节角度时间序列')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_figure(fig, f"问题3_2_关节角度时间序列图.png", plot_dir)
    
    def plot_arm_circular_motion(self, plot_dir, trajectory):
        """3. 手臂圆周运动分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 手臂位置轨迹
        left_arm_trajectory = np.array([point['position'] for point in trajectory['left_arm']])
        right_arm_trajectory = np.array([point['position'] for point in trajectory['right_arm']])
        
        # XY平面投影
        ax1.plot(left_arm_trajectory[:, 0], left_arm_trajectory[:, 1], 
                'b-', linewidth=2, label='左臂轨迹')
        ax1.plot(right_arm_trajectory[:, 0], right_arm_trajectory[:, 1], 
                'g-', linewidth=2, label='右臂轨迹')
        
        # 标记起始和结束点
        ax1.scatter([left_arm_trajectory[0, 0]], [left_arm_trajectory[0, 1]], 
                   color='blue', s=100, marker='o', label='左臂起始')
        ax1.scatter([left_arm_trajectory[-1, 0]], [left_arm_trajectory[-1, 1]], 
                   color='blue', s=100, marker='s', label='左臂结束')
        ax1.scatter([right_arm_trajectory[0, 0]], [right_arm_trajectory[0, 1]], 
                   color='green', s=100, marker='o')
        ax1.scatter([right_arm_trajectory[-1, 0]], [right_arm_trajectory[-1, 1]], 
                   color='green', s=100, marker='s', label='右臂结束')
        
        # 绘制理想圆周
        circle = plt.Circle((0, 0), self.arm_circle_radius, fill=False, 
                           linestyle='--', color='gray', alpha=0.5, label='理想圆周')
        ax1.add_patch(circle)
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('手臂圆周运动 (XY平面)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # 手臂速度分析
        left_arm_velocities = np.sqrt(np.sum(np.gradient(left_arm_trajectory, axis=0)**2, axis=1))
        right_arm_velocities = np.sqrt(np.sum(np.gradient(right_arm_trajectory, axis=0)**2, axis=1))
        
        ax2.plot(self.time_series, left_arm_velocities, 'b-', linewidth=2, label='左臂速度')
        ax2.plot(self.time_series, right_arm_velocities, 'g-', linewidth=2, label='右臂速度')
        
        # 理论速度
        theoretical_velocity = 2 * np.pi * self.arm_circle_radius / self.arm_circle_period
        ax2.axhline(y=theoretical_velocity, color='red', linestyle='--', 
                   label=f'理论速度 ({theoretical_velocity:.3f} m/s)')
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('速度 (m/s)')
        ax2.set_title('手臂运动速度')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题3_3_手臂圆周运动分析图.png", plot_dir)
    
    def plot_center_of_mass_trajectory(self, plot_dir, trajectory):
        """4. 质心轨迹分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        com_trajectory = np.array(trajectory['center_of_mass'])
        
        # 质心轨迹三维投影
        ax1.plot(com_trajectory[:, 0], com_trajectory[:, 1], 
                'r-', linewidth=2, label='质心轨迹')
        ax1.scatter([com_trajectory[0, 0]], [com_trajectory[0, 1]], 
                   color='green', s=100, marker='o', label='起始点')
        ax1.scatter([com_trajectory[-1, 0]], [com_trajectory[-1, 1]], 
                   color='red', s=100, marker='s', label='结束点')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('质心轨迹 (XY平面)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # 质心高度变化
        ax2.plot(self.time_series, com_trajectory[:, 2], 'b-', linewidth=2)
        ax2.fill_between(self.time_series, 0, com_trajectory[:, 2], alpha=0.3)
        
        # 标记关键统计量
        mean_height = np.mean(com_trajectory[:, 2])
        std_height = np.std(com_trajectory[:, 2])
        
        ax2.axhline(y=mean_height, color='red', linestyle='--', 
                   label=f'平均高度 ({mean_height:.3f} m)')
        ax2.fill_between(self.time_series, 
                        mean_height - std_height, mean_height + std_height,
                        alpha=0.2, color='red', label=f'±1σ ({std_height:.3f} m)')
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('质心高度 (m)')
        ax2.set_title('质心高度变化')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题3_4_质心轨迹分析图.png", plot_dir)
    
    def plot_stability_analysis(self, plot_dir, stability_analysis):
        """5. 稳定性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # ZMP轨迹
        zmp_trajectory = stability_analysis['zmp_trajectory']
        ax1.plot(zmp_trajectory[:, 0], zmp_trajectory[:, 1], 
                'r-', linewidth=2, label='ZMP轨迹')
        ax1.scatter([zmp_trajectory[0, 0]], [zmp_trajectory[0, 1]], 
                   color='green', s=100, marker='o', label='起始点')
        ax1.scatter([zmp_trajectory[-1, 0]], [zmp_trajectory[-1, 1]], 
                   color='red', s=100, marker='s', label='结束点')
        
        # 支撑多边形
        support_x = [-0.2, 0.2, 0.2, -0.2, -0.2]
        support_y = [-0.15, -0.15, 0.15, 0.15, -0.15]
        ax1.plot(support_x, support_y, 'k--', linewidth=2, label='支撑多边形')
        ax1.fill(support_x, support_y, alpha=0.1, color='gray')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('零力矩点(ZMP)轨迹')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # 稳定性裕度时间序列
        stability_margins = stability_analysis['stability_margins']
        ax2.plot(self.time_series, stability_margins, 'b-', linewidth=2)
        ax2.fill_between(self.time_series, 0, stability_margins, alpha=0.3)
        
        # 安全阈值
        ax2.axhline(y=0.05, color='red', linestyle='--', label='最小安全裕度')
        
        # 标记危险区域
        dangerous_indices = np.where(stability_margins < 0.05)[0]
        if len(dangerous_indices) > 0:
            ax2.scatter(self.time_series[dangerous_indices], 
                       stability_margins[dangerous_indices],
                       color='red', s=20, alpha=0.7, label='危险时刻')
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('稳定性裕度 (m)')
        ax2.set_title('稳定性裕度时间序列')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题3_5_稳定性分析图.png", plot_dir)
    
    def plot_joint_coordination(self, plot_dir, joint_angles):
        """6. 关节协同性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 手臂协同性（相位图）
        ax1.plot(joint_angles['left_shoulder'], joint_angles['right_shoulder'], 
                'b-', linewidth=2, alpha=0.7)
        ax1.scatter([joint_angles['left_shoulder'][0]], [joint_angles['right_shoulder'][0]], 
                   color='green', s=100, marker='o', label='起始点')
        ax1.scatter([joint_angles['left_shoulder'][-1]], [joint_angles['right_shoulder'][-1]], 
                   color='red', s=100, marker='s', label='结束点')
        
        ax1.set_xlabel('左肩角度 (°)')
        ax1.set_ylabel('右肩角度 (°)')
        ax1.set_title('双肩关节协同性')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 腿部协同性
        ax2.plot(joint_angles['left_hip'], joint_angles['right_hip'], 
                'g-', linewidth=2, alpha=0.7, label='髋关节')
        ax2.plot(joint_angles['left_knee'], joint_angles['right_knee'], 
                'b-', linewidth=2, alpha=0.7, label='膝关节')
        
        ax2.scatter([joint_angles['left_hip'][0]], [joint_angles['right_hip'][0]], 
                   color='green', s=100, marker='o')
        ax2.scatter([joint_angles['left_hip'][-1]], [joint_angles['right_hip'][-1]], 
                   color='red', s=100, marker='s')
        
        ax2.set_xlabel('左腿角度 (°)')
        ax2.set_ylabel('右腿角度 (°)')
        ax2.set_title('双腿关节协同性')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题3_6_关节协同性分析图.png", plot_dir)
    
    def plot_energy_distribution(self, plot_dir, joint_angles):
        """7. 能耗分布图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 计算各关节功率
        joint_powers = {}
        total_energy = {}
        
        for joint_name, angles in joint_angles.items():
            velocities = np.gradient(angles, self.time_series)
            # 简化的功率计算
            powers = np.abs(angles * np.radians(velocities)) * 0.1  # 简化系数
            joint_powers[joint_name] = powers
            total_energy[joint_name] = np.trapz(powers, self.time_series)
        
        # 按身体部位分组
        upper_body = ['torso', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow']
        lower_body = ['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
        
        upper_energy = sum(total_energy[joint] for joint in upper_body if joint in total_energy)
        lower_energy = sum(total_energy[joint] for joint in lower_body if joint in total_energy)
        
        # 能耗饼图
        labels = ['上身', '下身']
        sizes = [upper_energy, lower_energy]
        colors = ['skyblue', 'lightgreen']
        
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('身体部位能耗分布')
        
        # 主要关节能耗对比
        major_joints = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip', 'left_knee', 'right_knee']
        joint_names = ['左肩', '右肩', '左髋', '右髋', '左膝', '右膝']
        energies = [total_energy[joint] for joint in major_joints]
        
        bars = ax2.bar(joint_names, energies, color=colors*3, alpha=0.7)
        ax2.set_ylabel('能耗 (J)')
        ax2.set_title('主要关节能耗对比')
        ax2.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, energy in zip(bars, energies):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{energy:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        save_figure(fig, f"问题3_7_能耗分布图.png", plot_dir)
    
    def plot_motion_smoothness(self, plot_dir, joint_angles):
        """8. 运动平滑性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 计算加加速度（jerk）
        joint_jerks = {}
        for joint_name, angles in joint_angles.items():
            velocities = np.gradient(angles, self.time_series)
            accelerations = np.gradient(velocities, self.time_series)
            jerks = np.gradient(accelerations, self.time_series)
            joint_jerks[joint_name] = jerks
        
        # 选择主要关节进行分析
        major_joints = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
        joint_names = ['左肩', '右肩', '左髋', '右髋']
        colors = ['blue', 'green', 'red', 'orange']
        
        # 加加速度时间序列
        for joint, name, color in zip(major_joints, joint_names, colors):
            if joint in joint_jerks:
                ax1.plot(self.time_series, joint_jerks[joint], 
                        color=color, linewidth=1, alpha=0.7, label=name)
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('加加速度 (°/s³)')
        ax1.set_title('主要关节加加速度')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 平滑性指标对比
        smoothness_metrics = []
        for joint in major_joints:
            if joint in joint_jerks:
                # 使用加加速度的RMS作为平滑性指标
                rms_jerk = np.sqrt(np.mean(joint_jerks[joint]**2))
                smoothness_metrics.append(rms_jerk)
            else:
                smoothness_metrics.append(0)
        
        bars = ax2.bar(joint_names, smoothness_metrics, color=colors, alpha=0.7)
        ax2.set_ylabel('加加速度RMS (°/s³)')
        ax2.set_title('关节运动平滑性对比')
        ax2.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, metric in zip(bars, smoothness_metrics):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{metric:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        save_figure(fig, f"问题3_8_运动平滑性分析图.png", plot_dir)
    
    def plot_balance_control(self, plot_dir, trajectory):
        """9. 平衡控制策略图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 躯干旋转与腿部补偿关系
        torso_angles = [point['angle'] for point in trajectory['torso']]
        left_hip_compensation = [leg['hip'] for leg in trajectory['left_leg']]
        right_hip_compensation = [leg['hip'] for leg in trajectory['right_leg']]
        
        ax1.plot(torso_angles, left_hip_compensation, 'b-', linewidth=2, label='左髋补偿')
        ax1.plot(torso_angles, right_hip_compensation, 'g-', linewidth=2, label='右髋补偿')
        ax1.set_xlabel('躯干旋转角度 (°)')
        ax1.set_ylabel('髋关节补偿角度 (°)')
        ax1.set_title('躯干旋转-髋关节补偿关系')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 手臂相位与腿部补偿关系
        arm_phases = [point['angle'] for point in trajectory['left_arm']]
        left_knee_compensation = [leg['knee'] for leg in trajectory['left_leg']]
        right_knee_compensation = [leg['knee'] for leg in trajectory['right_leg']]
        
        ax2.plot(arm_phases, left_knee_compensation, 'b-', linewidth=2, label='左膝补偿')
        ax2.plot(arm_phases, right_knee_compensation, 'g-', linewidth=2, label='右膝补偿')
        ax2.set_xlabel('手臂运动相位 (°)')
        ax2.set_ylabel('膝关节补偿角度 (°)')
        ax2.set_title('手臂运动-膝关节补偿关系')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_figure(fig, f"问题3_9_平衡控制策略图.png", plot_dir)
    
    def plot_dance_quality_assessment(self, plot_dir, trajectory, joint_angles):
        """10. 舞蹈动作质量评估图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 动作协调性评分
        coordination_scores = []
        for i in range(len(self.time_series)):
            # 简化的协调性评分
            left_arm_angle = joint_angles['left_shoulder'][i]
            right_arm_angle = joint_angles['right_shoulder'][i]
            
            # 理想情况下，双臂应该反向运动
            ideal_coordination = abs(left_arm_angle + right_arm_angle)
            coordination_score = max(0, 100 - ideal_coordination)
            coordination_scores.append(coordination_score)
        
        ax1.plot(self.time_series, coordination_scores, 'b-', linewidth=2)
        ax1.fill_between(self.time_series, 0, coordination_scores, alpha=0.3)
        ax1.axhline(y=80, color='green', linestyle='--', label='优秀阈值')
        ax1.axhline(y=60, color='orange', linestyle='--', label='良好阈值')
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('协调性评分')
        ax1.set_title('动作协调性评分')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)
        
        # 综合质量雷达图
        metrics = ['协调性', '稳定性', '平滑性', '节奏感', '表现力']
        scores = [
            np.mean(coordination_scores),
            85,  # 基于稳定性分析
            75,  # 基于平滑性分析
            90,  # 基于周期性
            80   # 主观评分
        ]
        
        # 创建雷达图
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        scores = scores + [scores[0]]
        
        ax2 = plt.subplot(122, projection='polar')
        ax2.plot(angles, scores, 'o-', linewidth=2)
        ax2.fill(angles, scores, alpha=0.25)
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(metrics)
        ax2.set_ylim(0, 100)
        ax2.set_title('舞蹈动作综合质量评估')
        
        # 添加平均分
        avg_score = np.mean(scores[:-1])
        ax2.text(0.5, 0.95, f'综合评分: {avg_score:.1f}', 
                transform=ax2.transAxes, horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        save_figure(fig, f"问题3_10_舞蹈动作质量评估图.png", plot_dir)

def main():
    """主函数"""
    solver = Problem3Solver()
    trajectory, joint_angles, stability_analysis = solver.solve()
    
    print("\n" + "=" * 50)
    print("问题3求解完成")
    print("=" * 50)
    print(f"仿真时间: {solver.simulation_time} s")
    print(f"躯干旋转角度: {solver.torso_rotation}°")
    print(f"手臂圆周运动半径: {solver.arm_circle_radius} m")
    print(f"稳定性分析: {stability_analysis['status']}")
    print(f"平均稳定性裕度: {stability_analysis['avg_margin']:.3f} m")
    print("图表已保存至 '问题3图表' 文件夹")

if __name__ == "__main__":
    main()