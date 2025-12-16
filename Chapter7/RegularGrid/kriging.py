class OrdinaryKriging:
    """普通克里金法"""

    def __init__(self, variogram_model='spherical'):
        """
        变差函数模型：
        - spherical（球状模型）
        - exponential（指数模型）
        - gaussian（高斯模型）
        - linear（线性模型）
        """
        self.variogram_model = variogram_model

    def fit(self, points):
        """计算经验变差函数并拟合理论模型"""
        # 1. 计算半方差
        n = len(points)
        distances = []
        variances = []

        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(points[i, :2] - points[j, :2])
                v = 0.5 * (points[i, 2] - points[j, 2]) ** 2
                distances.append(d)
                variances.append(v)

        # 2. 拟合理论变差函数
        self.params = self._fit_variogram(distances, variances)

        # 3. 构建克里金方程组
        self.A, self.b = self._build_kriging_system(points)

    def predict(self, grid_x, grid_y):
        """克里金插值预测"""
        Z_grid = np.zeros_like(grid_x)

        for i in range(grid_x.shape[0]):
            for j in range(grid_y.shape[1]):
                # 计算权重
                weights = self._calculate_weights(grid_x[i, j], grid_y[i, j])

                # 预测值
                Z_grid[i, j] = np.sum(weights * self.points[:, 2])

        return Z_grid

    def _variogram(self, h):
        """变差函数"""
        # 球状模型
        if self.variogram_model == 'spherical':
            a = self.params['range']  # 变程
            c = self.params['sill']  # 基台值
            c0 = self.params['nugget']  # 块金值

            if h == 0:
                return 0
            elif h <= a:
                return c0 + c * (1.5 * h / a - 0.5 * (h / a) ** 3)
            else:
                return c0 + c