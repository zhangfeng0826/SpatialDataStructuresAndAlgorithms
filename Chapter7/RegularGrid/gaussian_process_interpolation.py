import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic


def gaussian_process_interpolation(points, grid_x, grid_y):
    """
    高斯过程回归

    原理：假设函数值服从多元高斯分布
    优点：提供预测不确定性
    """
    # 选择核函数
    # RBF（径向基函数核）：无限可微，生成平滑表面
    # Matern核：可调节平滑度
    # RationalQuadratic：多个RBF的尺度混合

    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) \
             + Matern(length_scale=1.0, nu=1.5)

    # 创建GPR模型
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        alpha=1e-2  # 噪声方差
    )

    # 训练
    X_train = points[:, :2]
    y_train = points[:, 2]
    gpr.fit(X_train, y_train)

    # 预测
    X_pred = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    y_pred, y_std = gpr.predict(X_pred, return_std=True)

    # 重塑为网格
    Z_grid = y_pred.reshape(grid_x.shape)
    Std_grid = y_std.reshape(grid_x.shape)  # 预测标准差

    return Z_grid, Std_grid