import numpy as np


def loess_interpolation(points, grid_x, grid_y, bandwidth=0.1, degree=1):
    """
    局部加权回归散点平滑

    步骤：
    1. 对每个预测点，找到邻域内的数据点
    2. 用加权最小二乘法拟合局部多项式
    3. 使用三权重函数（tricube）计算权重
    """
    Z_grid = np.zeros_like(grid_x)

    for i in range(grid_x.shape[0]):
        for j in range(grid_y.shape[1]):
            x0, y0 = grid_x[i, j], grid_y[i, j]

            # 1. 计算距离
            distances = np.sqrt((points[:, 0] - x0) ** 2 + (points[:, 1] - y0) ** 2)

            # 2. 确定邻域（带宽内的点）
            max_distance = np.percentile(distances[distances > 0], bandwidth * 100)
            mask = distances <= max_distance

            if np.sum(mask) < (degree + 1) * (degree + 2) // 2:  # 最少需要点数
                # 使用最近邻
                nearest_idx = np.argmin(distances)
                Z_grid[i, j] = points[nearest_idx, 2]
                continue

            local_points = points[mask]
            local_dists = distances[mask]

            # 3. 计算权重（三权重函数）
            weights = (1 - (local_dists / max_distance) ** 3) ** 3
            weights[local_dists == 0] = 1  # 避免除零

            # 4. 加权最小二乘拟合
            # 构建加权设计矩阵
            if degree == 1:
                A = np.column_stack([
                    np.ones(len(local_points)),
                    local_points[:, 0] - x0,
                    local_points[:, 1] - y0
                ])
            elif degree == 2:
                A = np.column_stack([
                    np.ones(len(local_points)),
                    local_points[:, 0] - x0,
                    local_points[:, 1] - y0,
                    (local_points[:, 0] - x0) ** 2,
                    (local_points[:, 0] - x0) * (local_points[:, 1] - y0),
                    (local_points[:, 1] - y0) ** 2
                ])

            # 加权最小二乘
            W = np.diag(weights)
            coeffs = np.linalg.inv(A.T @ W @ A) @ A.T @ W @ local_points[:, 2]

            # 预测（在x0,y0处，局部坐标为0,0）
            Z_grid[i, j] = coeffs[0]

    return Z_grid