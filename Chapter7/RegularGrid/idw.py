import numpy as np


def idw_interpolation(points, grid_x, grid_y, power=2, radius=None):
    """
    反距离权重插值

    原理：距离越近权重越大
    Z_grid = Σ(w_i * Z_i) / Σ(w_i)
    w_i = 1 / d_i^p
    """
    Z_grid = np.zeros_like(grid_x)

    for i in range(grid_x.shape[0]):
        for j in range(grid_y.shape[1]):
            x, y = grid_x[i, j], grid_y[i, j]

            # 计算到所有点的距离
            distances = np.sqrt((points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2)

            # 限制搜索半径（可选）
            if radius:
                mask = distances <= radius
                if not np.any(mask):
                    Z_grid[i, j] = np.nan
                    continue
                distances = distances[mask]
                values = points[mask, 2]
            else:
                values = points[:, 2]

            # 避免除零
            distances = np.maximum(distances, 1e-10)

            # 计算权重
            weights = 1 / (distances ** power)

            # 加权平均
            Z_grid[i, j] = np.sum(weights * values) / np.sum(weights)

    return Z_grid