import networkx as nx
import matplotlib.pyplot as plt

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False


# 创建画布
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ========== 1. 无向完全图 K4 ==========
G_undirected = nx.complete_graph(4)  # K4完全图

# 设置顶点位置（美观布局）
pos_undirected = nx.spring_layout(G_undirected, seed=42)

# 绘制无向完全图
ax1 = axes[0]
nx.draw(G_undirected, pos_undirected, with_labels=True,
        node_color='lightblue', node_size=800,
        edge_color='gray', width=2, font_size=12, ax=ax1)
ax1.set_title('无向完全图 K4\n(4个顶点，6条边)', fontsize=14, fontweight='bold')
ax1.text(0.5, -0.1, f'边数: {G_undirected.number_of_edges()}',
         transform=ax1.transAxes, ha='center', fontsize=10)

# ========== 2. 有向完全图 ==========
G_directed = nx.complete_graph(4, nx.DiGraph())  # 有向完全图

# 计算有向边的总数（每个顶点到其他3个顶点都有边）
total_edges = 4 * 3  # n*(n-1)
print(f"有向完全图边数: {total_edges}")  # 输出: 12

# 设置顶点位置
pos_directed = nx.circular_layout(G_directed)

# 绘制有向完全图
ax2 = axes[1]
nx.draw(G_directed, pos_directed, with_labels=True,
        node_color='lightgreen', node_size=800,
        edge_color='red', width=1.5, font_size=12,
        arrows=True, arrowsize=20, ax=ax2)
ax2.set_title('有向完全图\n(4个顶点，12条有向边)', fontsize=14, fontweight='bold')
ax2.text(0.5, -0.1, f'边数: {G_directed.number_of_edges()}',
         transform=ax2.transAxes, ha='center', fontsize=10)

plt.tight_layout()
plt.show()