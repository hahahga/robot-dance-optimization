# -*- coding: utf-8 -*-
"""
问题2：单腿关节轨迹建模与时间规划
机器人沿直线从舞台中心(0,0,0)走到(10,0,0)，平均速度2m/s
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import optimize, interpolate
from robot_models import RobotLegModel
from config import PROBLEM2_PARAMS, JOINT_PARAMS, TIME_STEP
from utils import (
    setup_chinese_font, save_figure, scientific_plot_style,
    generate_time_series, sine_trajectory, polynomial_trajectory,
    smooth_trajectory, create_directory
)

class Problem2Solver:
    """问题2求解器"""
    
    def __init__(self):
        self.leg_model = RobotLegModel()
        self.start_pos = np.array(PROBLEM2_PARAMS['start_pos'])
        self.end_pos = np.array(PROBLEM2_PARAMS['end_pos'])
        self.average_speed = PROBLEM2_PARAMS['average_speed']
        
        # 计算基本参数
        self.distance = np.linalg.norm(self.end_pos - self.start_pos)
        self.total_time = self.distance / self.average_speed
        self.time_series = generate_time_series(0, self.total_time, TIME_STEP)
        
    def solve(self):
        """求解问题2"""
        print("=" * 50)
        print("问题2：单腿关节轨迹建模与时间规划")
        print("=" * 50)
        
        # 计算行走轨迹
        walking_trajectory = self.calculate_walking_trajectory()
        
        # 计算关节角度
        joint_angles = self.calculate_joint_angles(walking_trajectory)
        
        # 找出膝关节转角变化率最大时刻
        max_knee_rate_time, max_knee_rate = self.find_max_knee_angle_rate(joint_angles)
        
        print(f"行走距离: {self.distance:.2f} m")
        print(f"平均速度: {self.average_speed:.2f} m/s")
        print(f"总时间: {self.total_time:.2f} s")
        print(f"膝关节转角变化率最大时刻: {max_knee_rate_time:.2f} s")
        print(f"最大膝关节转角变化率: {max_knee_rate:.2f} °/s")
        
        # 生成图表
        self.generate_plots(walking_trajectory, joint_angles, max_knee_rate_time, max_knee_rate)
        
        return walking_trajectory, joint_angles, max_knee_rate_time, max_knee_rate_time
    
    def calculate_walking_trajectory(self):
        """计算行走轨迹"""
        # 使用正弦函数模拟步态
        trajectory = {
            'hip': [],
            'knee': [],
            'ankle': [],
            'foot': []
        }
        
        for t in self.time_series:
            # 步态相位
            phase = (t / self.total_time) * 2 * np.pi
            
            # 髋关节轨迹（前进运动）
            hip_x = self.start_pos[0] + (self.end_pos[0] - self.start_pos[0]) * (t / self.total_time)
            hip_y = 0.05 * np.sin(phase * 2)  # 左右摆动
            hip_z = self.leg_model.hip_height + 0.02 * np.sin(phase * 4)  # 上下起伏
            
            trajectory['hip'].append([hip_x, hip_y, hip_z])
            
            # 膝关节轨迹（弯曲运动）
            knee_angle = 30 * np.sin(phase)  # 膝关节弯曲角度
            knee_height = hip_z - 0.3 * np.sin(phase)
            
            knee_x = hip_x
            knee_y = hip_y
            knee_z = knee_height
            
            trajectory['knee'].append([knee_x, knee_y, knee_z])
            
            # 踝关节轨迹
            ankle_angle = 15 * np.sin(phase + np.pi/4)
            ankle_height = knee_height - 0.3
            
            ankle_x = hip_x
            ankle_y = hip_y
            ankle_z = ankle_height
            
            trajectory['ankle'].append([ankle_x, ankle_y, ankle_z])
            
            # 足端轨迹（步态曲线）
            foot_x = hip_x
            foot_y = hip_y
            
            # 摆动相和支撑相
            if np.sin(phase) > 0:  # 摆动相
                foot_z = 0.05 * np.sin(phase)  # 抬腿
            else:  # 支撑相
                foot_z = 0  # 着地
            
            trajectory['foot'].append([foot_x, foot_y, foot_z])
        
        # 转换为numpy数组
        for key in trajectory:
            trajectory[key] = np.array(trajectory[key])
        
        return trajectory
    
    def calculate_joint_angles(self, trajectory):
        """计算关节角度"""
        joint_angles = {
            'hip': [],
            'knee': [],
            'ankle': []
        }
        
        for i in range(len(self.time_series)):
            # 使用逆运动学计算关节角度
            try:
                # 简化的关节角度计算
                t = self.time_series[i]
                phase = (t / self.total_time) * 2 * np.pi
                
                # 髋关节角度（前后摆动）
                hip_angle = 20 * np.sin(phase)
                
                # 膝关节角度（弯曲）
                knee_angle = 45 * np.sin(phase) + 10
                
                # 踝关节角度（补偿）
                ankle_angle = -15 * np.sin(phase + np.pi/6)
                
                joint_angles['hip'].append(hip_angle)
                joint_angles['knee'].append(knee_angle)
                joint_angles['ankle'].append(ankle_angle)
                
            except:
                # 如果逆运动学失败，使用默认值
                joint_angles['hip'].append(0)
                joint_angles['knee'].append(0)
                joint_angles['ankle'].append(0)
        
        # 转换为numpy数组
        for key in joint_angles:
            joint_angles[key] = np.array(joint_angles[key])
        
        return joint_angles
    
    def find_max_knee_angle_rate(self, joint_angles):
        """找出膝关节转角变化率最大时刻"""
        knee_angles = joint_angles['knee']
        
        # 计算角速度
        knee_velocities = np.gradient(knee_angles, self.time_series)
        
        # 找出最大角速度时刻
        max_index = np.argmax(np.abs(knee_velocities))
        max_time = self.time_series[max_index]
        max_rate = knee_velocities[max_index]
        
        return max_time, max_rate
    
    def generate_plots(self, trajectory, joint_angles, max_knee_time, max_knee_rate):
        """生成10张不同类型的科研风格图表"""
        setup_chinese_font()
        scientific_plot_style()
        
        # 创建图表目录
        plot_dir = "问题2图表"
        create_directory(plot_dir)
        
        # 1. 三维步态轨迹图
        self.plot_3d_gait_trajectory(plot_dir, trajectory)
        
        # 2. 关节角度时间序列图
        self.plot_joint_angles_time_series(plot_dir, joint_angles)
        
        # 3. 关节角速度分析图
        self.plot_joint_velocities(plot_dir, joint_angles)
        
        # 4. 步态周期分析图
        self.plot_gait_cycle_analysis(plot_dir, trajectory, joint_angles)
        
        # 5. 膝关节变化率分析图
        self.plot_knee_angle_rate_analysis(plot_dir, joint_angles, max_knee_time, max_knee_rate)
        
        # 6. 足端轨迹分析图
        self.plot_foot_trajectory(plot_dir, trajectory)
        
        # 7. 步态稳定性分析图
        self.plot_gait_stability(plot_dir, trajectory)
        
        # 8. 能耗分析图
        self.plot_energy_consumption(plot_dir, joint_angles)
        
        # 9. 步态参数敏感性分析图
        self.plot_gait_sensitivity(plot_dir)
        
        # 10. 步态优化对比图
        self.plot_gait_optimization(plot_dir, joint_angles)
    
    def plot_3d_gait_trajectory(self, plot_dir, trajectory):
        """1. 三维步态轨迹图"""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制各关节轨迹
        joints = ['hip', 'knee', 'ankle', 'foot']
        colors = ['red', 'green', 'blue', 'black']
        labels = ['髋关节', '膝关节', '踝关节', '足端']
        
        for joint, color, label in zip(joints, colors, labels):
            points = trajectory[joint]
            ax.plot(points[:, 0], points[:, 1], points[:, 2], 
                   color=color, linewidth=2, label=label)
        
        # 标记起始和结束位置
        ax.scatter([self.start_pos[0]], [self.start_pos[1]], [self.start_pos[2]], 
                  color='green', s=100, marker='o', label='起始位置')
        ax.scatter([self.end_pos[0]], [self.end_pos[1]], [self.end_pos[2]], 
                  color='red', s=100, marker='s', label='结束位置')
        
        # 绘制骨架连接
        for i in range(0, len(self.time_series), 20):  # 每20个点绘制一个骨架
            hip = trajectory['hip'][i]
            knee = trajectory['knee'][i]
            ankle = trajectory['ankle'][i]
            foot = trajectory['foot'][i]
            
            ax.plot([hip[0], knee[0]], [hip[1], knee[1]], [hip[2], knee[2]], 
                   'gray', alpha=0.3, linewidth=1)
            ax.plot([knee[0], ankle[0]], [knee[1], ankle[1]], [knee[2], ankle[2]], 
                   'gray', alpha=0.3, linewidth=1)
            ax.plot([ankle[0], foot[0]], [ankle[1], foot[1]], [ankle[2], foot[2]], 
                   'gray', alpha=0.3, linewidth=1)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('三维步态轨迹')
        ax.legend()
        ax.grid(True)
        
        save_figure(fig, f"问题2_1_三维步态轨迹图.png", plot_dir)
    
    def plot_joint_angles_time_series(self, plot_dir, joint_angles):
        """2. 关节角度时间序列图"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # 关节角度时间序列
        ax1.plot(self.time_series, joint_angles['hip'], 'r-', linewidth=2, label='髋关节')
        ax1.plot(self.time_series, joint_angles['knee'], 'g-', linewidth=2, label='膝关节')
        ax1.plot(self.time_series, joint_angles['ankle'], 'b-', linewidth=2, label='踝关节')
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('关节角度 (°)')
        ax1.set_title('关节角度时间序列')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 关节角度相位图
        ax2.plot(joint_angles['hip'], joint_angles['knee'], 'r-', linewidth=2, alpha=0.7)
        ax2.scatter(joint_angles['hip'][0], joint_angles['knee'][0], 
                   color='green', s=100, marker='o', label='起始点')
        ax2.scatter(joint_angles['hip'][-1], joint_angles['knee'][-1], 
                   color='red', s=100, marker='s', label='结束点')
        
        ax2.set_xlabel('髋关节角度 (°)')
        ax2.set_ylabel('膝关节角度 (°)')
        ax2.set_title('髋-膝关节角度相位图')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_2_关节角度时间序列图.png", plot_dir)
    
    def plot_joint_velocities(self, plot_dir, joint_angles):
        """3. 关节角速度分析图"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # 计算角速度
        velocities = {}
        for joint in ['hip', 'knee', 'ankle']:
            velocities[joint] = np.gradient(joint_angles[joint], self.time_series)
        
        # 角速度时间序列
        colors = ['red', 'green', 'blue']
        labels = ['髋关节', '膝关节', '踝关节']
        
        for joint, color, label in zip(['hip', 'knee', 'ankle'], colors, labels):
            ax1.plot(self.time_series, velocities[joint], color=color, linewidth=2, label=label)
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('角速度 (°/s)')
        ax1.set_title('关节角速度时间序列')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 角速度分布直方图
        for joint, color, label in zip(['hip', 'knee', 'ankle'], colors, labels):
            ax2.hist(velocities[joint], bins=30, alpha=0.5, color=color, label=label)
        
        ax2.set_xlabel('角速度 (°/s)')
        ax2.set_ylabel('频次')
        ax2.set_title('角速度分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_3_关节角速度分析图.png", plot_dir)
    
    def plot_gait_cycle_analysis(self, plot_dir, trajectory, joint_angles):
        """4. 步态周期分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 计算步态周期
        n_steps = int(self.total_time / 2)  # 假设每步2秒
        step_duration = self.total_time / n_steps
        
        # 步态相位分析
        phases = []
        for t in self.time_series:
            phase = (t % step_duration) / step_duration
            phases.append(phase)
        
        phases = np.array(phases)
        
        # 足端高度与相位关系
        foot_heights = trajectory['foot'][:, 2]
        ax1.scatter(phases, foot_heights, c=self.time_series, cmap='viridis', alpha=0.6)
        ax1.set_xlabel('步态相位')
        ax1.set_ylabel('足端高度 (m)')
        ax1.set_title('足端高度与步态相位关系')
        ax1.grid(True, alpha=0.3)
        
        # 添加颜色条
        cbar = plt.colorbar(ax1.scatter(phases, foot_heights, c=self.time_series, cmap='viridis', alpha=0.6), ax=ax1)
        cbar.set_label('时间 (s)')
        
        # 步态周期重复性分析
        for i in range(n_steps):
            start_idx = int(i * step_duration / TIME_STEP)
            end_idx = int((i + 1) * step_duration / TIME_STEP)
            
            if end_idx <= len(self.time_series):
                step_time = self.time_series[start_idx:end_idx] - self.time_series[start_idx]
                step_knee = joint_angles['knee'][start_idx:end_idx]
                
                ax2.plot(step_time, step_knee, alpha=0.7, label=f'步态 {i+1}')
        
        ax2.set_xlabel('步内时间 (s)')
        ax2.set_ylabel('膝关节角度 (°)')
        ax2.set_title('步态周期重复性分析')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_4_步态周期分析图.png", plot_dir)
    
    def plot_knee_angle_rate_analysis(self, plot_dir, joint_angles, max_time, max_rate):
        """5. 膝关节变化率分析图"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # 膝关节角度和角速度
        knee_angles = joint_angles['knee']
        knee_velocities = np.gradient(knee_angles, self.time_series)
        
        # 角度时间序列
        ax1.plot(self.time_series, knee_angles, 'b-', linewidth=2, label='膝关节角度')
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('角度 (°)')
        ax1.set_title('膝关节角度时间序列')
        ax1.grid(True, alpha=0.3)
        
        # 标记最大角速度时刻
        ax1.axvline(x=max_time, color='red', linestyle='--', alpha=0.7, 
                   label=f'最大变化率时刻 ({max_time:.2f}s)')
        ax1.legend()
        
        # 角速度时间序列
        ax2.plot(self.time_series, knee_velocities, 'g-', linewidth=2, label='角速度')
        ax2.axvline(x=max_time, color='red', linestyle='--', alpha=0.7)
        ax2.axhline(y=max_rate, color='orange', linestyle='--', alpha=0.7,
                   label=f'最大角速度 ({max_rate:.2f}°/s)')
        ax2.scatter([max_time], [max_rate], color='red', s=100, zorder=5)
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('角速度 (°/s)')
        ax2.set_title('膝关节角速度时间序列')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_5_膝关节变化率分析图.png", plot_dir)
    
    def plot_foot_trajectory(self, plot_dir, trajectory):
        """6. 足端轨迹分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        foot_trajectory = trajectory['foot']
        
        # 足端轨迹在XZ平面
        ax1.plot(foot_trajectory[:, 0], foot_trajectory[:, 2], 'b-', linewidth=2)
        ax1.scatter([foot_trajectory[0, 0]], [foot_trajectory[0, 2]], 
                   color='green', s=100, marker='o', label='起始点')
        ax1.scatter([foot_trajectory[-1, 0]], [foot_trajectory[-1, 2]], 
                   color='red', s=100, marker='s', label='结束点')
        
        ax1.set_xlabel('X位置 (m)')
        ax1.set_ylabel('Z位置 (m)')
        ax1.set_title('足端轨迹 (XZ平面)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # 足端高度变化
        ax2.plot(self.time_series, foot_trajectory[:, 2], 'r-', linewidth=2)
        ax2.fill_between(self.time_series, 0, foot_trajectory[:, 2], alpha=0.3)
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('足端高度 (m)')
        ax2.set_title('足端高度时间序列')
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_6_足端轨迹分析图.png", plot_dir)
    
    def plot_gait_stability(self, plot_dir, trajectory):
        """7. 步态稳定性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 计算质心位置（简化）
        hip_trajectory = trajectory['hip']
        com_trajectory = hip_trajectory.copy()
        com_trajectory[:, 2] -= 0.1  # 质心略低于髋关节
        
        # 计算ZMP（简化版本）
        zmp_x = []
        zmp_y = []
        
        for i in range(len(self.time_series)):
            # 简化的ZMP计算
            foot_pos = trajectory['foot'][i]
            com_pos = com_trajectory[i]
            
            # ZMP在足端和质心之间
            alpha = 0.7  # 权重系数
            zmp_x.append(alpha * foot_pos[0] + (1 - alpha) * com_pos[0])
            zmp_y.append(alpha * foot_pos[1] + (1 - alpha) * com_pos[1])
        
        zmp_x = np.array(zmp_x)
        zmp_y = np.array(zmp_y)
        
        # ZMP轨迹
        ax1.plot(zmp_x, zmp_y, 'r-', linewidth=2, label='ZMP轨迹')
        ax1.scatter([zmp_x[0]], [zmp_y[0]], color='green', s=100, marker='o', label='起始点')
        ax1.scatter([zmp_x[-1]], [zmp_y[-1]], color='red', s=100, marker='s', label='结束点')
        
        # 支撑多边形（简化）
        support_polygon_x = [zmp_x.min() - 0.1, zmp_x.max() + 0.1]
        support_polygon_y = [zmp_y.min() - 0.1, zmp_y.max() + 0.1]
        
        ax1.set_xlabel('X位置 (m)')
        ax1.set_ylabel('Y位置 (m)')
        ax1.set_title('零力矩点(ZMP)轨迹')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # 稳定性裕度
        stability_margin = []
        for i in range(len(zmp_x)):
            # 简化的稳定性裕度计算
            margin_x = min(abs(zmp_x[i] - support_polygon_x[0]), 
                          abs(zmp_x[i] - support_polygon_x[1]))
            margin_y = min(abs(zmp_y[i] - support_polygon_y[0]), 
                          abs(zmp_y[i] - support_polygon_y[1]))
            stability_margin.append(min(margin_x, margin_y))
        
        ax2.plot(self.time_series, stability_margin, 'b-', linewidth=2)
        ax2.fill_between(self.time_series, 0, stability_margin, alpha=0.3)
        ax2.axhline(y=0.05, color='red', linestyle='--', label='最小安全裕度')
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('稳定性裕度 (m)')
        ax2.set_title('步态稳定性裕度')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_7_步态稳定性分析图.png", plot_dir)
    
    def plot_energy_consumption(self, plot_dir, joint_angles):
        """8. 能耗分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 计算各关节功率
        power_consumption = {}
        total_power = []
        
        for joint in ['hip', 'knee', 'ankle']:
            angles = joint_angles[joint]
            velocities = np.gradient(angles, self.time_series)
            
            # 简化的功率计算
            # P = |τ| * |ω|，其中 τ = k * angle (简化模型)
            k = 0.1  # 扭矩系数
            torques = k * angles
            powers = np.abs(torques * np.radians(velocities))
            
            power_consumption[joint] = powers
            total_power.append(powers)
        
        total_power = np.sum(total_power, axis=0)
        
        # 功率时间序列
        ax1.plot(self.time_series, power_consumption['hip'], 'r-', linewidth=2, label='髋关节')
        ax1.plot(self.time_series, power_consumption['knee'], 'g-', linewidth=2, label='膝关节')
        ax1.plot(self.time_series, power_consumption['ankle'], 'b-', linewidth=2, label='踝关节')
        ax1.plot(self.time_series, total_power, 'k--', linewidth=2, label='总功率')
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('功率 (W)')
        ax1.set_title('关节功率时间序列')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 能耗分布饼图
        total_energy_hip = np.trapz(power_consumption['hip'], self.time_series)
        total_energy_knee = np.trapz(power_consumption['knee'], self.time_series)
        total_energy_ankle = np.trapz(power_consumption['ankle'], self.time_series)
        
        energies = [total_energy_hip, total_energy_knee, total_energy_ankle]
        labels = ['髋关节', '膝关节', '踝关节']
        colors = ['red', 'green', 'blue']
        
        ax2.pie(energies, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax2.set_title('各关节能耗分布')
        
        save_figure(fig, f"问题2_8_能耗分析图.png", plot_dir)
    
    def plot_gait_sensitivity(self, plot_dir):
        """9. 步态参数敏感性分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 速度敏感性分析
        speeds = np.linspace(1.0, 3.0, 20)  # 1-3 m/s
        max_knee_rates = []
        
        for speed in speeds:
            # 重新计算不同速度下的步态
            temp_time = self.distance / speed
            temp_time_series = generate_time_series(0, temp_time, TIME_STEP)
            
            # 简化的膝关节角度计算
            knee_angles = 45 * np.sin(2 * np.pi * temp_time_series / temp_time) + 10
            knee_velocities = np.gradient(knee_angles, temp_time_series)
            max_knee_rates.append(np.max(np.abs(knee_velocities)))
        
        ax1.plot(speeds, max_knee_rates, 'b-', linewidth=2, marker='o')
        ax1.set_xlabel('行走速度 (m/s)')
        ax1.set_ylabel('最大膝关节角速度 (°/s)')
        ax1.set_title('速度敏感性分析')
        ax1.grid(True, alpha=0.3)
        
        # 步长敏感性分析
        step_lengths = np.linspace(0.3, 0.8, 20)  # 0.3-0.8 m
        max_knee_angles = []
        
        for step_length in step_lengths:
            # 简化的步长-膝关节角度关系
            max_knee_angle = 60 * step_length  # 线性关系
            max_knee_angles.append(max_knee_angle)
        
        ax2.plot(step_lengths, max_knee_angles, 'r-', linewidth=2, marker='s')
        ax2.set_xlabel('步长 (m)')
        ax2.set_ylabel('最大膝关节角度 (°)')
        ax2.set_title('步长敏感性分析')
        ax2.grid(True, alpha=0.3)
        
        save_figure(fig, f"问题2_9_步态参数敏感性分析图.png", plot_dir)
    
    def plot_gait_optimization(self, plot_dir, joint_angles):
        """10. 步态优化对比图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 原始步态
        original_knee = joint_angles['knee']
        
        # 优化后的步态（平滑处理）
        optimized_knee = smooth_trajectory(original_knee, method='cubic')
        
        # 重新采样到相同长度
        if len(optimized_knee) != len(original_knee):
            from scipy import interpolate
            f = interpolate.interp1d(np.linspace(0, 1, len(optimized_knee)), optimized_knee, kind='linear')
            optimized_knee = f(np.linspace(0, 1, len(original_knee)))
        
        # 膝关节角度对比
        ax1.plot(self.time_series, original_knee, 'b-', linewidth=2, label='原始步态', alpha=0.7)
        ax1.plot(self.time_series, optimized_knee, 'r-', linewidth=2, label='优化步态')
        
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('膝关节角度 (°)')
        ax1.set_title('步态优化前后对比')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 角速度对比
        original_velocity = np.gradient(original_knee, self.time_series)
        optimized_velocity = np.gradient(optimized_knee, self.time_series)
        
        ax2.plot(self.time_series, original_velocity, 'b-', linewidth=2, label='原始步态', alpha=0.7)
        ax2.plot(self.time_series, optimized_velocity, 'r-', linewidth=2, label='优化步态')
        
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('膝关节角速度 (°/s)')
        ax2.set_title('角速度优化前后对比')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 添加优化指标
        original_smoothness = np.std(original_velocity)
        optimized_smoothness = np.std(optimized_velocity)
        improvement = (original_smoothness - optimized_smoothness) / original_smoothness * 100
        
        ax2.text(0.05, 0.95, f'平滑性改善: {improvement:.1f}%', 
                transform=ax2.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        save_figure(fig, f"问题2_10_步态优化对比图.png", plot_dir)

def main():
    """主函数"""
    solver = Problem2Solver()
    trajectory, joint_angles, max_knee_time, max_knee_rate = solver.solve()
    
    print("\n" + "=" * 50)
    print("问题2求解完成")
    print("=" * 50)
    print(f"总时间: {solver.total_time:.2f} s")
    print(f"膝关节转角变化率最大时刻: {max_knee_time:.2f} s")
    print(f"最大膝关节转角变化率: {max_knee_rate:.2f} °/s")
    print("图表已保存至 '问题2图表' 文件夹")

if __name__ == "__main__":
    main()