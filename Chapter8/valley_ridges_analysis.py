import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import ndimage
from scipy.signal import find_peaks
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False

"""
这是一个地形分析和可视化工具的Python代码，主要功能包括：
1、地形生成
使用Perlin噪声算法生成模拟地形数据
叠加多层不同频率的噪声创建自然地貌效果
支持高斯平滑处理使地形更加自然
2、地形特征分析
梯度计算: 计算地形坡度和方向
曲率计算: 分析地形表面弯曲程度
山脊检测: 识别地形中的山脊线（凸起部分）
山谷检测: 识别地形中的山谷线（凹陷部分）
3、水文分析
水流方向计算: 基于D8算法计算水流方向
水流累积计算: 模拟水流汇聚过程
4、可视化展示
2D地形图、等高线图
梯度和曲率分布图
山脊和山谷检测结果散点图
3D地形可视化展示

技术特点
使用numpy进行高效的数值计算
利用scipy.ndimage实现图像处理算法
采用matplotlib进行数据可视化
集成了形态学操作优化检测结果
这是一个典型的地理信息系统(GIS)中使用的数字地形分析工具，可用于地貌研究、环境分析等领域。


"""



class TerrainAnalyzer:
    def __init__(self, width=100, height=100, noise_scale=0.1):
        """初始化地形分析器"""
        self.width = width
        self.height = height
        self.noise_scale = noise_scale
        self.terrain = None
        self.ridges = None
        self.valleys = None

    def generate_terrain(self, seed=None):
        """生成模拟地形"""
        if seed is not None:
            np.random.seed(seed)

        # 使用多个频率的Perlin噪声叠加生成更自然的地形
        x = np.linspace(0, 4 * np.pi, self.width)
        y = np.linspace(0, 4 * np.pi, self.height)
        X, Y = np.meshgrid(x, y)

        # 基础地形
        terrain = np.sin(X) * np.cos(Y) * 0.5

        # 添加低频噪声（山脉）
        terrain += 0.3 * np.sin(0.5 * X) * np.cos(0.5 * Y)

        # 添加中频噪声（丘陵）
        terrain += 0.2 * np.sin(2 * X + 0.5) * np.cos(2 * Y - 0.3)

        # 添加高频噪声（细节）
        terrain += 0.1 * np.sin(4 * X + 1.2) * np.cos(4 * Y - 0.8)

        # 添加随机噪声
        terrain += self.noise_scale * np.random.randn(self.height, self.width)

        # 平滑处理
        terrain = ndimage.gaussian_filter(terrain, sigma=1)

        self.terrain = terrain * 1000
        return terrain

    def calculate_gradient(self):
        """计算地形梯度"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        # 使用Sobel算子计算梯度
        gradient_x = ndimage.sobel(self.terrain, axis=1)
        gradient_y = ndimage.sobel(self.terrain, axis=0)
        #计算坡度
        gradient_magnitude = np.sqrt(gradient_x ** 2 + gradient_y ** 2)
        #计算坡向
        gradient_direction = (90 - 180/np.pi * np.atan2(gradient_y, gradient_x)) % 360

        return gradient_x, gradient_y, gradient_magnitude, gradient_direction

    def calculate_curvature(self):
        """计算地形曲率"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        # 计算二阶导数
        dx = ndimage.sobel(self.terrain, axis=1)
        dy = ndimage.sobel(self.terrain, axis=0)
        #  x 和 y 方向的二阶偏导数
        dxx = ndimage.sobel(dx, axis=1)
        dyy = ndimage.sobel(dy, axis=0)
        dxy = ndimage.sobel(dx, axis=0)

        """
        计算平均曲率，归一化因子 (1 + dx ** 2 + dy ** 2) ** 1.5 将曲率归一化到 [-1, 1] 范围内。
        在地形分析中，平均曲率表示：
            正值: 凹形表面（如山谷底部）
            负值: 凸形表面（如山脊顶部）
            零值: 平面或鞍点区域
        这段代码计算整个地形数据的平均曲率场
        """
        curvature = (dxx + dyy) / (1 + dx ** 2 + dy ** 2) ** 1.5

        return curvature

    def detect_ridges(self, threshold=0.1):
        """检测山脊线"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        gradient_x, gradient_y, grad_mag, _ = self.calculate_gradient()
        curvature = self.calculate_curvature()

        # 山脊特征：曲率为负（凸起），且梯度变化明显
        ridges_mask = np.zeros_like(self.terrain, dtype=bool)

        # 方法1：使用曲率检测
        ridges_curvature = curvature < -threshold

        # 方法2：使用局部最大值检测
        local_max = self.find_local_maxima()

        # 方法3：使用水流方向（反向）
        flow_ridges = self.detect_flow_ridges()

        # 综合多种方法
        ridges_mask = ridges_curvature & local_max # & flow_ridges

        # 形态学操作，连接断点
        # 先膨胀: 使用3×3的全1矩阵作为结构元素，将检测到的山脊线断点向外扩展，使相近的断点连接
        # 后腐蚀: 使用2×2的全1矩阵作为结构元素，适度收缩膨胀后的结果，去除多余的连接，保持主要结构
        # 这种组合操作常被称为"闭运算"，专门用于连接断开的区域。
        ridges_mask = ndimage.binary_dilation(ridges_mask, structure=np.ones((3, 3)))
        ridges_mask = ndimage.binary_erosion(ridges_mask, structure=np.ones((2, 2)))

        self.ridges = ridges_mask
        return ridges_mask

    def detect_valleys(self, threshold=0.1):
        """检测山谷线"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        gradient_x, gradient_y, grad_mag, _ = self.calculate_gradient()
        curvature = self.calculate_curvature()

        # 山谷特征：曲率为正（凹陷），且梯度变化明显
        valleys_mask = np.zeros_like(self.terrain, dtype=bool)

        # 方法1：使用曲率检测
        valleys_curvature = curvature > threshold

        # 方法2：使用局部最小值检测
        local_min = self.find_local_minima()

        # 方法3：使用水流积累
        flow_valleys = self.detect_flow_valleys()

        # 综合多种方法
        valleys_mask = valleys_curvature & local_min & flow_valleys

        # 形态学操作，连接断点
        valleys_mask = ndimage.binary_dilation(valleys_mask, structure=np.ones((3, 3)))
        valleys_mask = ndimage.binary_erosion(valleys_mask, structure=np.ones((2, 2)))

        self.valleys = valleys_mask
        return valleys_mask

    def find_local_maxima(self, window_size=3):
        """查找局部最大值
        通过滑动窗口比较每个像素与其邻域内的其他像素值，判断是否为局部最大值。
        """
        # 初始化结果矩阵，创建与地形数据相同尺寸的布尔矩阵，初始值全部为True
        local_max = np.ones_like(self.terrain, dtype=bool)
        offset = window_size // 2
        # 滑动窗口遍历，使用指定大小的窗口（默认3×3）在地形数据上滑动，窗口中心位置表示当前检查的像素点
        # 这两行代码通过将循环范围限制在 [offset, self.height - offset) 和 [offset, self.width - offset) 范围内，避免了访问超出数组边界的像素点，从而实现了边界处理。这样确保了滑动窗口始终完全位于图像内部，防止索引越界错误。
        for i in range(offset, self.height - offset):
            for j in range(offset, self.width - offset):
                # 局部最大值判断，对于每个窗口中心点，将其值与窗口内其他所有像素的最大值进行比较
                # 如果中心点值小于窗口最大值的98 %，则判定为非局部最大值，将对应位置的结果设为False
                window = self.terrain[i - offset:i + offset + 1, j - offset:j + offset + 1]
                if self.terrain[i, j] < np.max(window) * 0.98:  # 允许微小误差
                    local_max[i, j] = False

        return local_max

    def find_local_minima(self, window_size=3):
        """查找局部最小值"""
        local_min = np.ones_like(self.terrain, dtype=bool)
        offset = window_size // 2

        for i in range(offset, self.height - offset):
            for j in range(offset, self.width - offset):
                window = self.terrain[i - offset:i + offset + 1, j - offset:j + offset + 1]
                if self.terrain[i, j] > np.min(window) * 1.02:  # 允许微小误差
                    local_min[i, j] = False

        return local_min

    def detect_flow_ridges(self):
        """通过水流方向检测山脊"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        # D8算法计算水流方向
        flow_dir = self.calculate_flow_direction()

        # 山脊是水流分界点
        ridges_mask = np.zeros_like(self.terrain, dtype=bool)

        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                      (0, 1), (1, -1), (1, 0), (1, 1)]

        for i in range(1, self.height - 1):
            for j in range(1, self.width - 1):
                # 检查周围8个方向的水流
                flows_to_center = 0
                for idx, (di, dj) in enumerate(directions):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.height and 0 <= nj < self.width:
                        # 如果邻居节点的流向是指向当前节点
                        if flow_dir[ni, nj] == idx + 1:  # 注意索引偏移
                            flows_to_center += 1

                # 检查当前节点的流出方向数量
                outflows = 0
                for idx, (di, dj) in enumerate(directions):
                    if flow_dir[i, j] == idx + 1:
                        outflows += 1

                # 山脊判断条件：多个方向流出且没有流入
                ridges_mask[i, j] = (outflows >= 2 and flows_to_center == 0)

        return ridges_mask

    def detect_flow_valleys(self):
        """通过水流积累检测山谷"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        flow_acc = self.calculate_flow_accumulation()

        # 山谷通常有较高的水流积累
        valleys_mask = flow_acc > np.percentile(flow_acc, 70)

        return valleys_mask

    def calculate_flow_direction(self):
        """计算水流方向（简化版D8算法）"""
        gradient_x, gradient_y, _, _ = self.calculate_gradient()

        flow_dir = np.zeros((self.height, self.width), dtype=int)  # 改为一维数组

        # 定义8个方向对应的编码
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                      (0, 1), (1, -1), (1, 0), (1, 1)]

        for i in range(self.height):
            for j in range(self.width):
                # 找到最陡下降方向
                min_slope = float('inf')
                best_direction = 0  # 默认无流向

                for idx, (di, dj) in enumerate(directions):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.height and 0 <= nj < self.width:
                        if self.terrain[ni, nj] < self.terrain[i, j]:
                            slope = self.terrain[i, j] - self.terrain[ni, nj]
                            distance = np.sqrt(di ** 2 + dj ** 2)
                            slope /= distance

                            if slope < min_slope:
                                min_slope = slope
                                best_direction = idx + 1  # 用1-8表示8个方向，0表示无流向

                flow_dir[i, j] = best_direction

        return flow_dir

    def calculate_flow_accumulation(self):
        """计算水流积累（简化版）"""
        flow_dir = self.calculate_flow_direction()
        flow_acc = np.ones_like(self.terrain)

        # 定义8个方向对应的编码映射
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                      (0, 1), (1, -1), (1, 0), (1, 1)]

        # 多次迭代计算积累
        for _ in range(10):  # 简化迭代次数
            new_acc = flow_acc.copy()
            for i in range(self.height):
                for j in range(self.width):
                    direction_code = flow_dir[i, j]
                    # 如果有有效流向（非0）
                    if direction_code > 0:
                        # 获取实际的移动方向
                        di, dj = directions[direction_code - 1]  # 注意索引偏移
                        ni, nj = i + di, j + dj
                        if 0 <= ni < self.height and 0 <= nj < self.width:
                            new_acc[ni, nj] += flow_acc[i, j]
            flow_acc = new_acc

        return flow_acc

    def visualize(self, save_path=None):
        """可视化结果"""
        if self.terrain is None:
            raise ValueError("请先生成地形数据")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 原始地形
        ax = axes[0, 0]
        im1 = ax.imshow(self.terrain, cmap='terrain', aspect='auto')
        ax.set_title('原始地形')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(im1, ax=ax, shrink=0.8)

        # 地形等高线
        ax = axes[0, 1]
        contour = ax.contour(self.terrain, levels=15, colors='black', linewidths=0.5)
        ax.clabel(contour, inline=True, fontsize=8)
        ax.imshow(self.terrain, cmap='terrain', alpha=0.7)
        ax.set_title('地形等高线')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        # 梯度大小
        ax = axes[0, 2]
        _, _, grad_mag, _ = self.calculate_gradient()
        im2 = ax.imshow(grad_mag, cmap='hot', aspect='auto')
        ax.set_title('梯度大小')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(im2, ax=ax, shrink=0.8)

        # 曲率
        ax = axes[1, 0]
        curvature = self.calculate_curvature()
        im3 = ax.imshow(curvature, cmap='coolwarm', aspect='auto')
        ax.set_title('地形曲率')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(im3, ax=ax, shrink=0.8)

        # 山脊检测结果
        ax = axes[1, 1]
        if self.ridges is None:
            self.detect_ridges()
        ax.imshow(self.terrain, cmap='terrain', alpha=0.7)
        ridges_y, ridges_x = np.where(self.ridges)
        ax.scatter(ridges_x, ridges_y, color='red', s=1, alpha=0.5, label='山脊')
        ax.set_title('山脊检测')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()

        # 山谷检测结果
        ax = axes[1, 2]
        if self.valleys is None:
            self.detect_valleys()
        ax.imshow(self.terrain, cmap='terrain', alpha=0.7)
        valleys_y, valleys_x = np.where(self.valleys)
        ax.scatter(valleys_x, valleys_y, color='blue', s=1, alpha=0.5, label='山谷')
        ax.set_title('山谷检测')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")

        plt.show()

        return fig


def create_3d_visualization(terrain_analyzer, save_path=None):
    """创建3D可视化"""
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(12, 10))

    # 3D地形
    ax1 = fig.add_subplot(221, projection='3d')
    X, Y = np.meshgrid(np.arange(terrain_analyzer.width),
                       np.arange(terrain_analyzer.height))

    surf = ax1.plot_surface(X, Y, terrain_analyzer.terrain,
                            cmap='terrain', alpha=0.8,
                            linewidth=0, antialiased=True)
    ax1.set_title('3D地形图')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('高度')

    # 3D山脊
    ax2 = fig.add_subplot(222, projection='3d')
    ax2.plot_surface(X, Y, terrain_analyzer.terrain,
                     cmap='terrain', alpha=0.3,
                     linewidth=0, antialiased=True)

    if terrain_analyzer.ridges is None:
        terrain_analyzer.detect_ridges()
    ridges_y, ridges_x = np.where(terrain_analyzer.ridges)
    ridges_z = terrain_analyzer.terrain[ridges_y, ridges_x]
    ax2.scatter(ridges_x, ridges_y, ridges_z,
                color='red', s=10, alpha=0.6, label='山脊')
    ax2.set_title('3D山脊检测')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('高度')
    ax2.legend()

    # 3D山谷
    ax3 = fig.add_subplot(223, projection='3d')
    ax3.plot_surface(X, Y, terrain_analyzer.terrain,
                     cmap='terrain', alpha=0.3,
                     linewidth=0, antialiased=True)

    if terrain_analyzer.valleys is None:
        terrain_analyzer.detect_valleys()
    valleys_y, valleys_x = np.where(terrain_analyzer.valleys)
    valleys_z = terrain_analyzer.terrain[valleys_y, valleys_x]
    ax3.scatter(valleys_x, valleys_y, valleys_z,
                color='blue', s=10, alpha=0.6, label='山谷')
    ax3.set_title('3D山谷检测')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('高度')
    ax3.legend()

    # 综合视图
    ax4 = fig.add_subplot(224, projection='3d')
    ax4.plot_surface(X, Y, terrain_analyzer.terrain,
                     cmap='terrain', alpha=0.5,
                     linewidth=0, antialiased=True)

    # 绘制山脊和山谷
    ax4.scatter(ridges_x, ridges_y, ridges_z,
                color='red', s=5, alpha=0.4, label='山脊')
    ax4.scatter(valleys_x, valleys_y, valleys_z,
                color='blue', s=5, alpha=0.4, label='山谷')
    ax4.set_title('山脊和山谷综合视图')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('高度')
    ax4.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"3D可视化已保存到: {save_path}")

    plt.show()


# 使用示例
if __name__ == "__main__":
    # 创建地形分析器
    print("生成地形数据...")
    analyzer = TerrainAnalyzer(width=150, height=150, noise_scale=0.08)
    terrain = analyzer.generate_terrain(seed=42)

    # 检测山脊和山谷
    print("检测山脊...")
    ridges = analyzer.detect_ridges(threshold=0.001)

    print("检测山谷...")
    valleys = analyzer.detect_valleys(threshold=0.001)

    # 计算统计信息
    print("\n=== 统计信息 ===")
    print(f"地形大小: {analyzer.width} x {analyzer.height}")
    print(f"地形高度范围: [{terrain.min():.3f}, {terrain.max():.3f}]")
    print(f"山脊点数: {np.sum(ridges)}")
    print(f"山谷点数: {np.sum(valleys)}")
    print(f"山脊比例: {np.sum(ridges) / (analyzer.width * analyzer.height):.2%}")
    print(f"山谷比例: {np.sum(valleys) / (analyzer.width * analyzer.height):.2%}")

    # 可视化结果
    print("\n生成可视化图表...")
    analyzer.visualize(save_path="terrain_analysis.png")

    # 创建3D可视化
    print("生成3D可视化...")
    create_3d_visualization(analyzer, save_path="terrain_3d.png")

    print("\n分析完成！")