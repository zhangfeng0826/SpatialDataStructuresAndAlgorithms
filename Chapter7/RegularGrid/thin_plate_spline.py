import numpy as np


def thin_plate_spline(points, grid_x, grid_y, smoothing=0):
    """
    薄板样条插值

    原理：最小化曲率能量泛函
    min ∫∫(f_xx² + 2f_xy² + f_yy²)dxdy + λΣ(z_i - f(x_i,y_i))²
    """
    n = len(points)

    # 构建方程组
    K = np.zeros((n + 3, n + 3))

    # 填充RBF核矩阵
    for i in range(n):
        for j in range(n):
            r = np.linalg.norm(points[i, :2] - points[j, :2])
            if r == 0:
                K[i, j] = 0
            else:
                K[i, j] = r ** 2 * np.log(r)  # TPS核函数

    # 添加多项式项（确保仿射不变性）
    K[:n, n] = 1
    K[:n, n + 1] = points[:, 0]
    K[:n, n + 2] = points[:, 1]

    K[n, :n] = 1
    K[n + 1, :n] = points[:, 0]
    K[n + 2, :n] = points[:, 1]

    # 平滑项
    K[:n, :n] += smoothing * np.eye(n)

    # 右侧向量
    rhs = np.zeros(n + 3)
    rhs[:n] = points[:, 2]

    # 求解
    coeffs = np.linalg.solve(K, rhs)

    # 预测
    Z_grid = np.zeros_like(grid_x)
    for i in range(grid_x.shape[0]):
        for j in range(grid_y.shape[1]):
            x, y = grid_x[i, j], grid_y[i, j]

            # RBF部分
            rbf_sum = 0
            for k in range(n):
                r = np.sqrt((x - points[k, 0]) ** 2 + (y - points[k, 1]) ** 2)
                if r > 0:
                    rbf_sum += coeffs[k] * (r ** 2 * np.log(r))

            # 多项式部分
            poly = coeffs[n] + coeffs[n + 1] * x + coeffs[n + 2] * y

            Z_grid[i, j] = rbf_sum + poly

    return Z_grid