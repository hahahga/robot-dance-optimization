# -*- coding: utf-8 -*-
"""
项目配置文件（默认值）

如果你已有具体参数，请替换这些默认值以匹配实际模型。
"""

PROBLEM1_PARAMS = {
    'shoulder_angle': 60.0,   # deg
    'rotation_angle': 30.0     # deg
}

PROBLEM2_PARAMS = {
    'start_pos': [0.0, 0.0, 0.0],
    'end_pos': [0.5, 0.0, 0.0],
    'average_speed': 1.0,
    'total_time': 2.0
}

PROBLEM3_PARAMS = {
    'torso_rotation': 45.0,
    'arm_circle_radius': 0.3,
    'arm_circle_period': 4.0,
    'simulation_time': 8.0
}

JOINT_PARAMS = {
    'max_torque': 90.0  # N·m
}

MOTOR_PARAMS = {
    'efficiency': 0.9,
    'capacity': 15.0,   # Ah
    'voltage': 67.2     # V
}

ROBOT_PARAMS = {
    'shoulder_height': 0.2  # m
}

TIME_STEP = 0.01

SAFETY_FACTOR = 0.9
