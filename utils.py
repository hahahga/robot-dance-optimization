# -*- coding: utf-8 -*-
"""
通用工具函数（已重写）
- 强制设置中文字体 setup_chinese_font
- 科研风格绘图 scientific_plot_style
- 保存图片 save_figure（确保保存时字体生效）
- 旋转矩阵、时间序列、功率/能量计算、创建目录等辅助函数
"""
import os
import shutil
import math
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import numpy as np

# 记录已选中的字体文件和字体名，供 save_figure 使用
_SELECTED_FONT = {'path': None, 'name': None}

def setup_chinese_font(font_path: str = None):
    """
    优先尝试家族名 SimHei，若不可用则自动扫描并注册系统中文字体文件或使用传入 font_path。
    成功时更新模块级 _SELECTED_FONT 并设置 rcParams 为该字体名。
    返回 (path, name) 或 None。
    """
    import os
    import shutil
    import matplotlib as mpl
    import numpy as np

    # 先尝试家族名
    mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    mpl.rcParams['font.family'] = 'SimHei'
    mpl.rcParams['axes.unicode_minus'] = False

    try:
        known = set(f.name for f in fm.fontManager.ttflist)
    except Exception:
        known = set()
    if 'SimHei' in known or any('simhei' in n.lower() for n in known):
        _SELECTED_FONT['path'] = None
        _SELECTED_FONT['name'] = 'SimHei'
        print("[utils.font] 使用已识别的 SimHei 家族名。")
        return (None, 'SimHei')

    # 构建候选（优先传入路径）
    candidates = []
    if font_path and os.path.exists(font_path):
        candidates.append(font_path)

    keywords = ('msyh', 'msyhbd', 'yahei', 'simhei', 'simsun', 'noto', 'wqy')
    for p in fm.findSystemFonts(fontpaths=None, fontext=None):
        nl = os.path.basename(p).lower()
        if any(k in nl for k in keywords):
            candidates.append(p)

    # 去重保持顺序
    seen = set(); cand_order = []
    for p in candidates:
        if p and p not in seen:
            seen.add(p); cand_order.append(p)

    print(f"[utils.font] 候选字体文件数量: {len(cand_order)}（前10项）：")
    for p in cand_order[:10]:
        print("  -", p)

    for p in cand_order:
        try:
            if not os.path.exists(p):
                continue
            fm.fontManager.addfont(p)
            # 尝试刷新字体缓存
            try:
                fm._rebuild()
            except Exception:
                cache_dir = mpl.get_cachedir()
                try:
                    shutil.rmtree(cache_dir, ignore_errors=True)
                except Exception:
                    pass
            prop = FontProperties(fname=p)
            name = prop.get_name()
            if name:
                mpl.rcParams['font.family'] = name
                mpl.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
                mpl.rcParams['axes.unicode_minus'] = False
                # 记录已选中字体
                _SELECTED_FONT['path'] = p
                _SELECTED_FONT['name'] = name
                print(f"[utils.font] 注册并设置字体: {name} 来自文件 {p}")
                return (p, name)
        except Exception as e:
            print(f"[utils.font] 注册失败 {p}: {e}")
            continue

    print("[utils.font] 未能注册到合适中文字体，保留家族名设置（可能仍回退到 Arial）。")
    _SELECTED_FONT['path'] = None
    _SELECTED_FONT['name'] = mpl.rcParams.get('font.family')
    return None

def scientific_plot_style():
    """设置科研风格的 matplotlib 参数（兼容性回退）。"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    preferred = [
        'seaborn-whitegrid',
        'seaborn-v0_8-whitegrid',
        'seaborn',
        'seaborn-darkgrid',
        'ggplot',
        'classic'
    ]
    used = None
    for name in preferred:
        if name in plt.style.available:
            try:
                plt.style.use(name)
                used = name
                break
            except Exception:
                continue
    if used is None:
        # 若都不可用，打印提示并使用默认 rcParams
        print("[utils.style] 未找到首选样式，使用默认样式并更新 rcParams。")
    else:
        print(f"[utils.style] 使用样式: {used}")

    mpl.rcParams.update({
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.dpi': 120,
        'savefig.dpi': 300,
        'font.size': 11,
        'axes.unicode_minus': False,
        'figure.autolayout': False,
    })

def save_figure(fig, filename, directory='.'):
    """
    保存图片：在保存前强制把已选字体应用到图中所有文本对象，避免在保存时回退到 Arial。
    """
    import os
    create_directory(directory)
    path = os.path.join(directory, filename)

    # 如果 setup_chinese_font 已记录字体文件路径，则构造 FontProperties
    fp = None
    sel = _SELECTED_FONT.get('path') or _SELECTED_FONT.get('name')
    if sel:
        try:
            if _SELECTED_FONT.get('path'):
                fp = FontProperties(fname=_SELECTED_FONT['path'])
            else:
                fp = FontProperties(family=_SELECTED_FONT['name'])
            # 也把 rcParams 临时设置为选中文字体名以兼容内部查找
            if fp.get_name():
                mpl.rcParams['font.family'] = fp.get_name()
        except Exception:
            fp = None

    try:
        # 尝试把 FontProperties 应用到图中所有文本对象
        if fp is not None:
            try:
                # 所有 Text 对象
                for txt in fig.findobj(match=lambda o: isinstance(o, mpl.text.Text)):
                    try:
                        txt.set_fontproperties(fp)
                    except Exception:
                        pass
                # 也处理各轴的刻度标签和三维轴的 z 轴标签
                for ax in fig.axes:
                    try:
                        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                            lbl.set_fontproperties(fp)
                    except Exception:
                        pass
                    try:
                        leg = ax.get_legend()
                        if leg:
                            for text in leg.get_texts():
                                text.set_fontproperties(fp)
                    except Exception:
                        pass
                # 全局 suptitle
                try:
                    st = getattr(fig, '_suptitle', None)
                    if st is not None:
                        st.set_fontproperties(fp)
                except Exception:
                    pass
            except Exception:
                pass

        try:
            fig.tight_layout()
        except Exception:
            pass

        fig.savefig(path, bbox_inches='tight', dpi=300)
        print(f"[utils.save] 已保存: {path}")
    except Exception as e:
        print(f"[utils.save] 保存失败: {e}")
    finally:
        plt.close(fig)

def rotation_matrix_x(angle_deg):
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])

def rotation_matrix_y(angle_deg):
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]])

def rotation_matrix_z(angle_deg):
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])

def generate_time_series(start, end, dt):
    """返回从 start 到 end 的时间序列（包含 end，防止漏最后一点）。"""
    import numpy as np
    if dt is None or dt <= 0:
        raise ValueError("dt must be positive")
    if end < start:
        return np.array([])
    return np.arange(start, end + 1e-12, dt)

def calculate_power(torque, angular_velocity, efficiency=0.9, friction_coeff=0.0):
    """返回实际消耗功率（W）。torque (N·m), angular_velocity (rad/s)"""
    # 简单模型：电机输出功率 = torque * omega; 考虑效率和摩擦损耗
    mech = torque * angular_velocity
    loss = friction_coeff * abs(angular_velocity)
    electrical = abs(mech) / max(efficiency, 1e-6) + loss
    return electrical

def calculate_energy(power, time_series_or_dt):
    """如果 power 为序列，time_series_or_dt 为时间步数组或 dt 值"""
    p = np.asarray(power)
    if np.ndim(time_series_or_dt) == 0:
        dt = float(time_series_or_dt)
        return np.trapz(p, dx=dt)
    else:
        t = np.asarray(time_series_or_dt)
        return np.trapz(p, t)

def create_directory(path):
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        print(f"[utils.mkdir] 创建目录失败 {path}: {e}")


def sine_trajectory(start, end, duration, time_series, amplitude=0.1, frequency=1.0):
    """生成正弦轨迹"""
    t = np.array(time_series)
    progress = t / duration
    linear_part = start + (end - start) * progress
    sine_part = amplitude * np.sin(2 * np.pi * frequency * progress)
    return linear_part + sine_part


def polynomial_trajectory(start, end, duration, time_series, degree=3):
    """生成多项式轨迹"""
    t = np.array(time_series)
    # 使用五次多项式确保起始和结束点的速度和加速度为零
    if degree >= 5:
        # 五次多项式系数
        a0 = start
        a1 = 0
        a2 = 0
        a3 = 10 * (end - start) / duration**3
        a4 = -15 * (end - start) / duration**4
        a5 = 6 * (end - start) / duration**5
        trajectory = a0 + a1 * t + a2 * t**2 + a3 * t**3 + a4 * t**4 + a5 * t**5
    else:
        # 三次多项式
        a0 = start
        a1 = 0
        a2 = 3 * (end - start) / duration**2
        a3 = -2 * (end - start) / duration**3
        trajectory = a0 + a1 * t + a2 * t**2 + a3 * t**3
    return trajectory


def smooth_trajectory(trajectory, window_size=5, method='moving_average'):
    """平滑轨迹数据"""
    # 支持多种平滑方法
    if method == 'moving_average' or method not in ['cubic', 'gaussian']:
        # 默认使用移动平均滤波
        if window_size % 2 == 0:
            window_size += 1  # 确保窗口大小为奇数
        window = np.ones(window_size) / window_size
        # 处理三维轨迹
        if len(np.shape(trajectory)) > 1:
            smoothed = np.copy(trajectory)
            for i in range(trajectory.shape[1]):
                smoothed[:, i] = np.convolve(trajectory[:, i], window, mode='same')
            return smoothed
        else:
            # 处理一维轨迹
            return np.convolve(trajectory, window, mode='same')
    elif method == 'cubic':
        # 三次样条平滑
        try:
            from scipy import interpolate
            trajectory = np.array(trajectory)
            if len(np.shape(trajectory)) > 1:
                smoothed = np.copy(trajectory)
                for i in range(trajectory.shape[1]):
                    x = np.arange(len(trajectory))
                    tck = interpolate.splrep(x, trajectory[:, i], s=0.1)
                    smoothed[:, i] = interpolate.splev(x, tck)
                return smoothed
            else:
                x = np.arange(len(trajectory))
                tck = interpolate.splrep(x, trajectory, s=0.1)
                return interpolate.splev(x, tck)
        except ImportError:
            # 如果scipy不可用，回退到移动平均
            print("[utils.smooth] scipy不可用，回退到移动平均")
            return smooth_trajectory(trajectory, window_size, method='moving_average')


def calculate_zmp(com_position, com_velocity, com_acceleration, total_mass=1.0, gravity=9.81):
    """计算零力矩点(ZMP)
    
    参数:
        com_position: 质心位置 [x, y, z] (m)
        com_velocity: 质心速度 [vx, vy, vz] (m/s)
        com_acceleration: 质心加速度 [ax, ay, az] (m/s^2) 或标量
        total_mass: 总质量 (kg), 默认1.0
        gravity: 重力加速度 (m/s^2), 默认9.81
    
    返回:
        ZMP位置 [x, y] (m)
    """
    # 确保输入是numpy数组
    com_pos = np.array(com_position)
    
    # 处理com_acceleration可能是标量的情况
    if np.isscalar(com_acceleration):
        # 如果是标量，假设只有x和y方向有相同的加速度
        com_acc_x = float(com_acceleration)
        com_acc_y = float(com_acceleration)
    else:
        # 如果是数组，正常处理
        com_acc = np.array(com_acceleration)
        if com_acc.ndim == 0:
            # 0维数组转换为标量
            com_acc_x = float(com_acc)
            com_acc_y = float(com_acc)
        elif len(com_acc) >= 2:
            # 完整的加速度数组
            com_acc_x = com_acc[0]
            com_acc_y = com_acc[1]
        else:
            # 长度不足，用0填充
            com_acc_x = float(com_acc[0]) if len(com_acc) > 0 else 0.0
            com_acc_y = 0.0
    
    # ZMP计算（简化版本，忽略角动量）
    # ZMP_x = x_cm - (z_cm / g) * a_cm_x
    # ZMP_y = y_cm - (z_cm / g) * a_cm_y
    
    # 防止除零错误
    if com_pos.ndim == 0:
        # 处理com_pos是标量的极端情况
        return np.array([0.0, 0.0])
    
    z_coord = com_pos[2] if len(com_pos) >= 3 else 1e-6
    if z_coord < 1e-6:
        z_coord = 1e-6
    
    x_coord = com_pos[0] if len(com_pos) > 0 else 0.0
    y_coord = com_pos[1] if len(com_pos) > 1 else 0.0
    
    zmp_x = x_coord - (z_coord / gravity) * com_acc_x
    zmp_y = y_coord - (z_coord / gravity) * com_acc_y
    
    return np.array([zmp_x, zmp_y])


def check_stability(zmp_positions, support_polygons):
    """检查机器人行走稳定性
    
    参数:
        zmp_positions: ZMP位置序列，形状为 [n_steps, 2] 或标量
        support_polygons: 每个时间步的支撑多边形顶点列表，形状为 [n_steps, n_vertices, 2]
    
    返回:
        stability_results: 字典包含稳定性指标
            - is_stable: 整体是否稳定
            - stability_margins: 每个时间步的稳定性裕度
            - unstable_steps: 不稳定的时间步索引列表
    """
    # 默认返回值
    default_result = {
        'is_stable': False,
        'stability_margins': np.array([]),
        'unstable_steps': []
    }
    
    # 输入验证和错误处理
    try:
        # 确保输入是numpy数组
        zmp_positions = np.array(zmp_positions)
        
        # 检查zmp_positions是否有效
        if zmp_positions.size == 0:
            return default_result
            
        stability_margins = []
        unstable_steps = []
        
        # 遍历每个时间步（处理可能的不同长度情况）
        n_steps = max(len(zmp_positions), len(support_polygons))
        for i in range(n_steps):
            try:
                zmp = zmp_positions[i] if i < len(zmp_positions) else np.zeros(2)
                polygon = support_polygons[i] if i < len(support_polygons) else []
                
                # 计算ZMP到支撑多边形边界的最小距离
                margin = point_to_polygon_distance(zmp, polygon)
                stability_margins.append(margin)
                
                # 如果裕度为负，说明ZMP在支撑多边形外，不稳定
                if margin < 0:
                    unstable_steps.append(i)
            except (IndexError, ValueError, TypeError):
                # 单个时间步处理失败，添加默认不稳定裕度
                stability_margins.append(-1.0)
                unstable_steps.append(i)
        
        # 整体稳定性判断
        is_stable = len(unstable_steps) == 0
        
        return {
            'is_stable': is_stable,
            'stability_margins': np.array(stability_margins),
            'unstable_steps': unstable_steps
        }
    except (ValueError, TypeError, Exception):
        # 任何异常情况下都返回默认结果
        return default_result


def point_to_polygon_distance(point, polygon):
    """计算点到多边形的距离（多边形内部为正，外部为负）
    
    参数:
        point: 点坐标 [x, y] 或标量
        polygon: 多边形顶点列表，形状为 [n_vertices, 2]
    
    返回:
        distance: 距离值（内部为正，外部为负）
    """
    # 安全处理输入
    try:
        # 首先检查多边形是否有效
        polygon_array = np.array(polygon)
        if len(polygon_array) < 3:
            return 0.0  # 无效多边形返回默认值
    except (ValueError, TypeError):
        return 0.0  # 多边形格式错误返回默认值
    
    # 检查点是否在多边形内部
    if is_point_inside_polygon(point, polygon_array):
        # 计算到各边的最小距离
        min_distance = np.inf
        n = len(polygon_array)
        for i in range(n):
            j = (i + 1) % n
            # 计算点到线段的距离
            distance = point_to_segment_distance(point, polygon_array[i], polygon_array[j])
            if distance < min_distance and distance < np.inf:
                min_distance = distance
        # 如果没有找到有效距离，返回默认值
        return min_distance if min_distance < np.inf else 0.0
    else:
        # 计算到多边形边界的最小距离（负值）
        min_distance = np.inf
        n = len(polygon_array)
        for i in range(n):
            j = (i + 1) % n
            distance = point_to_segment_distance(point, polygon_array[i], polygon_array[j])
            if distance < min_distance and distance < np.inf:
                min_distance = distance
        # 如果没有找到有效距离，返回默认值
        return -min_distance if min_distance < np.inf else 0.0


def is_point_inside_polygon(point, polygon):
    """使用射线法判断点是否在多边形内部
    
    参数:
        point: 点坐标 [x, y] 或标量
        polygon: 多边形顶点列表，形状为 [n_vertices, 2]
    
    返回:
        is_inside: 布尔值，表示点是否在多边形内部
    """
    # 安全处理点坐标
    try:
        point_array = np.array(point)
        # 处理0维数组或标量
        if point_array.ndim == 0:
            return False  # 标量点无法判断是否在多边形内
        # 确保至少有两个坐标
        if len(point_array) < 2:
            return False
        x, y = float(point_array[0]), float(point_array[1])
    except (ValueError, TypeError):
        return False  # 转换失败，返回False
    
    # 安全处理多边形
    try:
        polygon_array = np.array(polygon)
        if len(polygon_array) < 3:
            return False  # 多边形至少需要3个顶点
        n = len(polygon_array)
    except (ValueError, TypeError):
        return False
    
    inside = False
    
    for i in range(n):
        j = (i + 1) % n
        try:
            # 安全获取多边形顶点
            pi = polygon_array[i]
            pj = polygon_array[j]
            xi, yi = float(pi[0]), float(pi[1])
            xj, yj = float(pj[0]), float(pj[1])
            
            # 避免除零错误
            if yj == yi:
                continue
                
            # 检查点是否在边的上方或下方
            intersect = ((yi > y) != (yj > y))
            # 检查射线是否与边相交
            if intersect:
                # 计算交点的x坐标
                x_intersect = ((y - yi) * (xj - xi)) / (yj - yi) + xi
                if x < x_intersect:
                    inside = not inside
        except (IndexError, ValueError, TypeError):
            continue  # 跳过无效的顶点
    
    return inside


def point_to_segment_distance(point, p1, p2):
    """计算点到线段的最短距离
    
    参数:
        point: 点坐标 [x, y] 或标量
        p1: 线段起点 [x1, y1]
        p2: 线段终点 [x2, y2]
    
    返回:
        distance: 点到线段的最短距离
    """
    # 安全处理点坐标
    try:
        point_array = np.array(point)
        # 处理0维数组或标量
        if point_array.ndim == 0:
            return np.inf
        if len(point_array) < 2:
            return np.inf
        point = point_array[:2].astype(float)
    except (ValueError, TypeError):
        return np.inf
    
    # 安全处理线段端点
    try:
        p1_array = np.array(p1)[:2].astype(float)
        p2_array = np.array(p2)[:2].astype(float)
    except (ValueError, TypeError):
        return np.inf
    
    # 向量计算
    v = p2_array - p1_array
    w = point - p1_array
    
    # 计算投影长度
    try:
        c1 = np.dot(w, v)
        if c1 <= 0:
            # 投影在p1之外
            return np.linalg.norm(w)
        
        c2 = np.dot(v, v)
        if c2 <= c1:
            # 投影在p2之外
            return np.linalg.norm(point - p2_array)
        
        # 投影在线段内部
        b = c1 / c2
        pb = p1_array + b * v
        return np.linalg.norm(point - pb)
    except Exception:
        # 计算过程出错，返回点到端点的最小距离
        return min(np.linalg.norm(point - p1_array), np.linalg.norm(point - p2_array))
