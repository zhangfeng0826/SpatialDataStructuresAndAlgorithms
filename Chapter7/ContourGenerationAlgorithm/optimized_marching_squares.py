class OptimizedMarchingSquares:
    """向量化优化的Marching Squares"""

    def __init__(self, data):
        self.data = data
        self.height, self.width = data.shape

        # 预计算梯度用于歧义处理
        self.grad_x, self.grad_y = np.gradient(data)

    def vectorized_find_contours(self, threshold):
        """向量化实现"""
        # 计算每个顶点的状态
        above = self.data >= threshold

        # 获取所有单元的四个顶点状态
        v00 = above[:-1, :-1]  # 左下
        v10 = above[:-1, 1:]  # 右下
        v11 = above[1:, 1:]  # 右上
        v01 = above[1:, :-1]  # 左上

        # 计算状态码
        states = (v00.astype(int) +
                  (v10.astype(int) << 1) +
                  (v11.astype(int) << 2) +
                  (v01.astype(int) << 3))

        # 收集所有需要处理的单元
        cells_to_process = np.where(states != 0 and states != 15)

        contours = []

        for i, j in zip(*cells_to_process):
            state = states[i, j]

            # 获取顶点值
            values = [
                self.data[i, j],
                self.data[i, j + 1],
                self.data[i + 1, j + 1],
                self.data[i + 1, j]
            ]

            # 处理歧义
            if state == 5 or state == 10:
                # 使用梯度信息处理歧义
                grad_mag = np.sqrt(self.grad_x[i, j] ** 2 + self.grad_y[i, j] ** 2)
                center_val = np.mean(values)

                # 根据梯度方向调整
                if state == 5:
                    if center_val >= threshold:
                        edges = [(0, 3), (1, 2)]
                    else:
                        edges = [(0, 1), (2, 3)]
                else:  # state == 10
                    if center_val >= threshold:
                        edges = [(0, 1), (2, 3)]
                    else:
                        edges = [(0, 3), (1, 2)]
            else:
                edges = LOOKUP_TABLE[state]

            # 计算交点
            for edge1, edge2 in edges:
                p1 = self._get_edge_point(i, j, edge1, values, threshold)
                p2 = self._get_edge_point(i, j, edge2, values, threshold)

                if p1 and p2:
                    contours.append((p1, p2))

        return self._connect_all_segments(contours)

    def _get_edge_point(self, i, j, edge_index, values, threshold):
        """获取边上的交点"""
        # 边索引到顶点索引的映射
        edge_to_vertices = {
            0: (0, 1),  # 底边
            1: (1, 2),  # 右边
            2: (2, 3),  # 顶边
            3: (3, 0)  # 左边
        }

        v1_idx, v2_idx = edge_to_vertices[edge_index]
        v1 = values[v1_idx]
        v2 = values[v2_idx]

        # 顶点坐标
        vertices_coords = [
            (j, i),  # v00
            (j + 1, i),  # v10
            (j + 1, i + 1),  # v11
            (j, i + 1)  # v01
        ]

        p1 = vertices_coords[v1_idx]
        p2 = vertices_coords[v2_idx]

        return interpolate_point(v1, v2, p1, p2, threshold)