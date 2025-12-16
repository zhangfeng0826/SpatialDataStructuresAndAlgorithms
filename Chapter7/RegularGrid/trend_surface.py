import numpy as np


def trend_surface(points, grid_x, grid_y, degree=2):
    """
    多项式趋势面拟合

    二维多项式模型：
    1次：z = a + bx + cy
    2次：z = a + bx + cy + dx² + exy + fy²
    3次：z = a + bx + cy + dx² + exy + fy² + gx³ + hx²y + ixy² + jy³
    """
    # 构建设计矩阵
    n = len(points)

    if degree == 1:
        # 一次多项式
        A = np.column_stack([
            np.ones(n),
            points[:, 0],
            points[:, 1]
        ])
    elif degree == 2:
        # 二次多项式
        A = np.column_stack([
            np.ones(n),
            points[:, 0], points[:, 1],
            points[:, 0] ** 2,
            points[:, 0] * points[:, 1],
            points[:, 1] ** 2
        ])
    elif degree == 3:
        # 三次多项式
        A = np.column_stack([
            np.ones(n),
            points[:, 0], points[:, 1],
            points[:, 0] ** 2, points[:, 0] * points[:, 1], points[:, 1] ** 2,
            points[:, 0] ** 3, points[:, 0] ** 2 * points[:, 1],
            points[:, 0] * points[:, 1] ** 2, points[:, 1] ** 3
        ])

    # 最小二乘拟合
    coeffs = np.linalg.lstsq(A, points[:, 2], rcond=None)[0]

    # 预测
    Z_grid = np.zeros_like(grid_x)
    for i in range(grid_x.shape[0]):
        for j in range(grid_y.shape[1]):
            x, y = grid_x[i, j], grid_y[i, j]

            if degree == 1:
                z = coeffs[0] + coeffs[1] * x + coeffs[2] * y
            elif degree == 2:
                z = (coeffs[0] + coeffs[1] * x + coeffs[2] * y +
                     coeffs[3] * x ** 2 + coeffs[4] * x * y + coeffs[5] * y ** 2)
            elif degree == 3:
                z = (coeffs[0] + coeffs[1] * x + coeffs[2] * y +
                     coeffs[3] * x ** 2 + coeffs[4] * x * y + coeffs[5] * y ** 2 +
                     coeffs[6] * x ** 3 + coeffs[7] * x ** 2 * y +
                     coeffs[8] * x * y ** 2 + coeffs[9] * y ** 3)

            Z_grid[i, j] = z

    return Z_grid