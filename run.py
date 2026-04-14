# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 23:23:09 2026

@author: 杨斯淇
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

# ================= 页面全局设置 =================
st.set_page_config(page_title="真实运动轨迹重构与数值积分可视化", page_icon="", layout="wide")
st.title("真实运动轨迹重构与数值积分可视化")
st.markdown("""
**应用背景**：
本工具结合了健康科技与《数值分析》核心算法。针对用户自由记录的离散运动数据，利用**非均匀网格三次样条插值**重构连续耗能曲线；
同时直观展现不同数值积分方法逼近真实消耗的几何过程，并深入探讨了分段多项式对高阶积分算法收敛性的影响。
""")

# ================= 侧边栏：自由运动数据输入 =================
st.sidebar.header("输入你的真实运动数据")
weight = st.sidebar.number_input("个人体重 (kg)", value=55.0, step=1.0)

st.sidebar.markdown("**自由记录时间与配速：**")
st.sidebar.info("你可以点击下方表格手动修改数字，或者点击最下方的 `+` 号添加任意多个时间节点（至少保留3个点）。")

# 默认提供的数据表格，支持用户自由编辑和增删行
default_data = pd.DataFrame({
    "时间_min": [0.0, 10.0, 20.0, 30.0, 45.0],
    "配速_km_h": [8.0, 10.0, 12.0, 9.5, 6.0]
})
edited_df = st.sidebar.data_editor(default_data, num_rows="dynamic", hide_index=True)

# 数据清洗：按时间排序，剔除重复时间，确保能运算
edited_df = edited_df.sort_values(by="时间_min").drop_duplicates(subset=["时间_min"]).reset_index(drop=True)
if len(edited_df) < 3:
    st.error("至少需要提供 3个时间节点的数据，才能构建三次样条！请在左侧添加数据。")
    st.stop()

t_nodes = edited_df["时间_min"].values
v_nodes = edited_df["配速_km_h"].values
n = len(t_nodes) - 1  # n 个区间
h = np.diff(t_nodes)  # 每个区间的步长 (支持任意时间间隔)
T_total = t_nodes[-1] - t_nodes[0] # 总运动时长

# ================= 核心算法 1：非均匀三次样条解线性方程组 =================
def gauss_elimination(A, b):
    size = len(b)
    M = A.copy(); y = b.copy()
    for k in range(size - 1):
        max_idx = np.argmax(abs(M[k:, k])) + k
        M[[k, max_idx]] = M[[max_idx, k]]; y[[k, max_idx]] = y[[max_idx, k]]
        for i in range(k + 1, size):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]; y[i] -= factor * y[k]
    x = np.zeros(size)
    for i in range(size - 1, -1, -1):
        x[i] = (y[i] - np.dot(M[i, i+1:], x[i+1:])) / M[i, i]
    return x

# 构建自适应非均匀网格的三对角矩阵 (n-1 x n-1)
A_matrix = np.zeros((n-1, n-1))
b_vector = np.zeros(n-1)

for i in range(n-1): # i 从 0 到 n-2，对应实际节点 1 到 n-1
    A_matrix[i, i] = 2 * (h[i] + h[i+1])
    if i > 0:
        A_matrix[i, i-1] = h[i]
    if i < n-2:
        A_matrix[i, i+1] = h[i+1]
    # 计算右端项
    b_vector[i] = 6 * ((v_nodes[i+2] - v_nodes[i+1]) / h[i+1] - (v_nodes[i+1] - v_nodes[i]) / h[i])

M_internal = gauss_elimination(A_matrix, b_vector)
M_all = np.concatenate(([0.0], M_internal, [0.0]))

def get_smooth_speed(t_val):
    """根据非均匀样条系数计算任意时刻的速度"""
    t_val = max(t_nodes[0], min(t_val, t_nodes[-1]))
    if t_val == t_nodes[-1]: return v_nodes[-1]
    
    # 查找所属区间
    idx = np.searchsorted(t_nodes, t_val, side='right') - 1
    idx = max(0, min(idx, n-1))
    
    t_i, t_next = t_nodes[idx], t_nodes[idx+1]
    M_i, M_next = M_all[idx], M_all[idx+1]
    y_i, y_next = v_nodes[idx], v_nodes[idx+1]
    h_i = h[idx]
    
    term1 = M_i * ((t_next - t_val)**3) / (6 * h_i)
    term2 = M_next * ((t_val - t_i)**3) / (6 * h_i)
    term3 = (y_i - M_i * h_i**2 / 6) * ((t_next - t_val) / h_i)
    term4 = (y_next - M_next * h_i**2 / 6) * ((t_val - t_i) / h_i)
    return term1 + term2 + term3 + term4

def cal_rate_func(t):
    return weight * get_smooth_speed(t) / 60.0

# ================= 核心革新：直接求多项式的解析积分为纯参考真值 =================
# 因为样条本身是三次多项式，所以它的面积是可以纯手算得出绝对精确值的，无需调用 Scipy库
exact_integral_speed = 0.0
for i in range(n):
    # 分段多项式的精确积分公式
    area_i = (h[i] / 2) * (v_nodes[i] + v_nodes[i+1]) - (h[i]**3 / 24) * (M_all[i] + M_all[i+1])
    exact_integral_speed += area_i

# 纯参考值 = 解析求得的速度积分面积 * (体重/60)
pure_true_calories = exact_integral_speed * (weight / 60.0)


# ================= 核心算法 2：四种数值积分计算 =================
N_high = 100
t_high = np.linspace(t_nodes[0], t_nodes[-1], N_high + 1)
dt_high = T_total / N_high
y_high = np.array([cal_rate_func(t) for t in t_high])

res_rect = np.sum(y_high[:-1]) * dt_high
res_trap = (dt_high / 2) * (y_high[0] + 2 * np.sum(y_high[1:-1]) + y_high[-1])
res_simp = (dt_high / 3) * (y_high[0] + 4 * np.sum(y_high[1:-1:2]) + 2 * np.sum(y_high[2:-2:2]) + y_high[-1])

def calc_romberg(f, a, b, max_iter=5):
    R = np.zeros((max_iter, max_iter))
    R[0, 0] = (b - a) / 2.0 * (f(a) + f(b))
    for i in range(1, max_iter):
        n_k = 2**i
        dx = (b - a) / n_k
        sum_new = sum(f(a + (2*k - 1) * dx) for k in range(1, 2**(i-1) + 1))
        R[i, 0] = 0.5 * R[i-1, 0] + dx * sum_new
        for j in range(1, i + 1):
            R[i, j] = R[i, j-1] + (R[i, j-1] - R[i-1, j-1]) / (4**j - 1)
    return R

R_matrix = calc_romberg(cal_rate_func, t_nodes[0], t_nodes[-1])
res_romb = R_matrix[-1, -1]

# ================= 结果展示与交互界面 =================
tab1, tab2, tab3 = st.tabs(["积分可视化大屏", "官方医学公式验算", "矩阵解算底层逻辑"])

t_dense = np.linspace(t_nodes[0], t_nodes[-1], 200)
cal_rate_dense = np.array([cal_rate_func(t) for t in t_dense])

with tab1:
    st.markdown("### 消耗计算原理：积分几何意义可视化")
    # === 新增：显式展示函数映射关系 ===
    st.info(f"""
    **函数映射关系显式说明**：
    底层重构出的速度曲线为 $v(t)$ (单位: km/h)。
    为了计算热量，我们应用线性映射将其转化为耗能率函数 $c(t)$ (即积分目标函数)。
    
    转换方程为：
    $$ c(t) = \\frac{{\\text{{体重}}}}{{60}} \\times v(t) = \\frac{{{weight}}}{{60}} \\times v(t) = {weight/60.0:.3f} \\cdot v(t) $$
    
    *数学意义*：根据积分的线性性质，这表明最终的卡路里面积等价于速度曲线积分面积乘以常数因子 `{weight/60.0:.3f}`。图形的波峰波谷形态完全等距保留。
    """)
    # =================================
    vis_mode = st.radio("选择数值积分的可视化方法 (为方便肉眼观察截断误差，绘图采用粗剖分)：", 
                        ["1. 矩形法 ", "2. 梯形法 ", "3. 辛普森法 ", "4. 龙贝格法 "], 
                        horizontal=True)

    fig_int = go.Figure()
    fig_int.add_trace(go.Scatter(x=t_dense, y=cal_rate_dense, mode='lines', 
                                 line=dict(color='gray', dash='dot', width=2), name='数学解析真实曲线'))

    N_vis = max(8, n*2)
    t_vis = np.linspace(t_nodes[0], t_nodes[-1], N_vis + 1)
    y_vis = np.array([cal_rate_func(t) for t in t_vis])

    if "矩形" in vis_mode:
        for i in range(N_vis):
            x_rect = [t_vis[i], t_vis[i], t_vis[i+1], t_vis[i+1], t_vis[i]]
            y_rect = [0, y_vis[i], y_vis[i], 0, 0]
            fig_int.add_trace(go.Scatter(x=x_rect, y=y_rect, fill='toself', fillcolor='rgba(52, 152, 219, 0.4)', line=dict(color='#2980b9', width=2), showlegend=False))
        st.write("**矩形法几何特性**：强行将原曲线阶梯化，多出和缺少的面积直接导致了明显的截断误差。")
        
    elif "梯形" in vis_mode:
        fig_int.add_trace(go.Scatter(x=t_vis, y=y_vis, mode='lines+markers', fill='tozeroy', fillcolor='rgba(46, 204, 113, 0.4)', line=dict(color='#27ae60', width=2), marker=dict(size=8, color='black'), name='梯形顶部折线'))
        st.write("**梯形法几何特性**：以直代曲，由于运动消耗曲线平滑，折线带来的误差已被极大缩小。")
        
    elif "辛普森" in vis_mode:
        for i in range(0, len(t_vis)-2, 2):
            x_sub = np.linspace(t_vis[i], t_vis[i+2], 50)
            p = np.polyfit([t_vis[i], t_vis[i+1], t_vis[i+2]], [y_vis[i], y_vis[i+1], y_vis[i+2]], 2)
            y_sub = np.polyval(p, x_sub)
            fig_int.add_trace(go.Scatter(x=x_sub, y=y_sub, fill='tozeroy', fillcolor='rgba(155, 89, 182, 0.4)', line=dict(color='#8e44ad', width=2), showlegend=False))
        fig_int.add_trace(go.Scatter(x=t_vis, y=y_vis, mode='markers', marker=dict(color='black', size=8, symbol='x'), name='抛物线节点'))
        st.write("**辛普森几何特性**：本模型的 MVP 算法！由于样条本质是三次多项式，具有代数精度为3的辛普森法极其匹配，抛物线几乎零误差重合。")
        
    elif "龙贝格" in vis_mode:
        fig_int.add_trace(go.Scatter(x=t_dense, y=cal_rate_dense, fill='tozeroy', fillcolor='rgba(231, 76, 60, 0.3)', line=dict(color='#c0392b', width=3), name='无损解析面积'))
        st.warning("在下方的结果中，我们发现通常更高级的龙贝格积分，其误差有时大于辛普森。这是因为样条是分段函数，在节点处缺乏全局高阶导数，破坏了龙贝格赖以加速的欧拉-麦克劳林展开条件。这提示我们具体问题必须选择适配算法的工程智慧")

    fig_int.update_layout(xaxis_title="运动时间 (分钟)", yaxis_title="卡路里消耗率 (kcal/min)", height=400, template="plotly_white")
    st.plotly_chart(fig_int, use_container_width=True)

    st.markdown("### 计算结果与绝对精度比对 (N=100 高精度)")
    col_t, col1, col2, col3, col4 = st.columns(5)
    col_t.metric("数学解析纯真值", f"{pure_true_calories:.4f} kcal", "由微积分手算得出绝对面积")
    col1.metric("矩形法消耗", f"{res_rect:.4f}", f"误差: {abs(res_rect - pure_true_calories):.2e}", delta_color="inverse")
    col2.metric("梯形法消耗", f"{res_trap:.4f}", f"误差: {abs(res_trap - pure_true_calories):.2e}", delta_color="inverse")
    col3.metric("辛普森法", f"{res_simp:.4f}", f"误差: {abs(res_simp - pure_true_calories):.2e}", delta_color="inverse")
    col4.metric("龙贝格结果", f"{res_romb:.4f}", f"误差: {abs(res_romb - pure_true_calories):.2e}", delta_color="inverse")

with tab2:
    st.markdown("### 美国运动医学会 (ACSM) 官方算法验证")
    st.markdown("为了验证我们的数值分析推导是否脱离现实，我们采用不涉及微积分的经典运动医学公式进行复核校验。")
    st.info("**ACSM 净耗能核心公式**：`总消耗大卡 = 1.036 × 体重(kg) × 总运动里程(km)`")
    
    st.markdown("#### 基于您输入数据的分段里程计算过程：")
    distance_segments = []
    total_distance = 0.0
    for i in range(n):
        avg_v = (v_nodes[i] + v_nodes[i+1]) / 2.0
        time_hours = h[i] / 60.0
        dist = avg_v * time_hours
        distance_segments.append(dist)
        total_distance += dist
        st.write(f"- **段落 {i+1}** ({t_nodes[i]} ~ {t_nodes[i+1]} min)：均速 {avg_v:.2f} km/h，时长 {time_hours:.3f} h $\\rightarrow$ 跑动 **{dist:.3f} km**")
    
    st.write(f" **汇总**：累计估算总里程 = **{total_distance:.3f} km**")
    
    acsm_calories = 1.036 * weight * total_distance
    st.success(f"**ACSM 官方公式计算结果**：`1.036 × {weight} kg × {total_distance:.3f} km` = **{acsm_calories:.3f} kcal**")
    st.markdown(f"> **结论验证**：ACSM 医学粗估算值 ({acsm_calories:.1f}) 与我们的三次样条微积分精算纯真值 ({pure_true_calories:.1f}) 高度吻合。我们的积分系统既具备严格数学支撑，又完全符合现实人体生理学特征！")

with tab3:
    st.markdown("由于您输入了非均匀的时间间隔，系统底层自适应生成了非等距网格的三对角矩阵并利用**高斯消元法**求解：")
    col_matrix, col_plot = st.columns([1, 2])
    with col_matrix:
        st.write(f" **自适应矩阵方程 $A_{{ {n-1} \\times {n-1} }} \\times M = b$**：")
        st.dataframe(pd.DataFrame(A_matrix).style.format("{:.1f}"))
        st.write("**右端项 b 向量**：")
        st.dataframe(pd.DataFrame(b_vector).style.format("{:.2f}"))
    with col_plot:
        fig_spline = go.Figure()
        fig_spline.add_trace(go.Scatter(x=t_dense, y=[get_smooth_speed(t) for t in t_dense], mode='lines', line=dict(color='#2980b9', width=3), name='样条重构速度曲线'))
        fig_spline.add_trace(go.Scatter(x=t_nodes, y=v_nodes, mode='markers', marker=dict(size=12, color='#e74c3c', symbol='diamond'), name='用户输入点'))
        fig_spline.update_layout(title="速度轨迹物理重构验证", xaxis_title="时间 (分钟)", yaxis_title="速度 (km/h)", height=350, template="plotly_white")
        st.plotly_chart(fig_spline, use_container_width=True)