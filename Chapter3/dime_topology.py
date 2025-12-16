from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import math


class Direction(Enum):
    """边的方向枚举"""
    FORWARD = 1
    BACKWARD = -1


@dataclass
class Point:
    """点对象"""
    x: float
    y: float
    point_id: int

    def __eq__(self, other):
        return (abs(self.x - other.x) < 1e-10 and
                abs(self.y - other.y) < 1e-10)

    def distance_to(self, other) -> float:
        """计算到另一个点的距离"""
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)


@dataclass
class Edge:
    """边对象（有向边）"""
    edge_id: int
    start_point_id: int  # 起点ID
    end_point_id: int  # 终点ID
    left_polygon_id: int  # 左边多边形ID（面域）
    right_polygon_id: int  # 右边多边形ID（面域）
    next_edge_id: int  # 下一条边ID（环状结构）

    def reverse(self):
        """返回反向边"""
        return Edge(
            edge_id=-self.edge_id,  # 反向边ID取负
            start_point_id=self.end_point_id,
            end_point_id=self.start_point_id,
            left_polygon_id=self.right_polygon_id,
            right_polygon_id=self.left_polygon_id,
            next_edge_id=-self.next_edge_id
        )


@dataclass
class Polygon:
    """多边形对象"""
    polygon_id: int
    boundary_edges: List[int]  # 边界边ID列表
    area: float = 0.0
    centroid: Optional[Point] = None


class DIMETopology:
    """DIME拓扑数据结构"""

    def __init__(self):
        self.points: Dict[int, Point] = {}  # 点字典 {point_id: Point}
        self.edges: Dict[int, Edge] = {}  # 边字典 {edge_id: Edge}
        self.polygons: Dict[int, Polygon] = {}  # 多边形字典
        self.next_point_id = 1
        self.next_edge_id = 1
        self.next_polygon_id = 1

    def add_point(self, x: float, y: float) -> int:
        """添加点"""
        point_id = self.next_point_id
        self.points[point_id] = Point(x, y, point_id)
        self.next_point_id += 1
        return point_id

    def add_edge(self, start_point_id: int, end_point_id: int,
                 left_polygon_id: int = 0, right_polygon_id: int = 0) -> int:
        """添加边（自动创建反向边）"""
        # 检查是否已存在相同的边
        for edge_id, edge in self.edges.items():
            if (edge.start_point_id == start_point_id and
                    edge.end_point_id == end_point_id):
                return edge_id

        # 创建正向边
        edge_id = self.next_edge_id
        edge = Edge(edge_id, start_point_id, end_point_id,
                    left_polygon_id, right_polygon_id, next_edge_id=0)

        # 创建反向边
        reverse_edge_id = -edge_id
        reverse_edge = edge.reverse()

        self.edges[edge_id] = edge
        self.edges[reverse_edge_id] = reverse_edge
        self.next_edge_id += 1

        return edge_id

    def add_polygon(self, point_ids: List[int]) -> int:
        """添加多边形"""
        if len(point_ids) < 3:
            raise ValueError("多边形至少需要3个点")

        polygon_id = self.next_polygon_id
        edge_ids = []

        # 创建多边形的边
        n = len(point_ids)
        for i in range(n):
            start_id = point_ids[i]
            end_id = point_ids[(i + 1) % n]

            edge_id = self.add_edge(start_id, end_id,
                                    left_polygon_id=polygon_id,
                                    right_polygon_id=0)
            edge_ids.append(edge_id)

        # 设置边的next关系（环状结构）
        for i in range(len(edge_ids)):
            current_edge_id = edge_ids[i]
            next_edge_id = edge_ids[(i + 1) % len(edge_ids)]
            self.edges[current_edge_id].next_edge_id = next_edge_id

            # 同时更新反向边的next关系
            reverse_next_edge_id = -edge_ids[(i - 1) % len(edge_ids)]
            self.edges[-current_edge_id].next_edge_id = reverse_next_edge_id

        polygon = Polygon(polygon_id, edge_ids)
        polygon.area = self.calculate_polygon_area(point_ids)
        polygon.centroid = self.calculate_polygon_centroid(point_ids)

        self.polygons[polygon_id] = polygon
        self.next_polygon_id += 1

        return polygon_id

    def calculate_polygon_area(self, point_ids: List[int]) -> float:
        """计算多边形面积（鞋带公式）"""
        area = 0.0
        n = len(point_ids)

        for i in range(n):
            j = (i + 1) % n
            point_i = self.points[point_ids[i]]
            point_j = self.points[point_ids[j]]
            area += point_i.x * point_j.y - point_j.x * point_i.y

        return abs(area) / 2.0

    def calculate_polygon_centroid(self, point_ids: List[int]) -> Point:
        """计算多边形质心"""
        area = self.calculate_polygon_area(point_ids)
        if area == 0:
            return Point(0, 0, 0)

        cx, cy = 0.0, 0.0
        n = len(point_ids)

        for i in range(n):
            j = (i + 1) % n
            point_i = self.points[point_ids[i]]
            point_j = self.points[point_ids[j]]

            factor = point_i.x * point_j.y - point_j.x * point_i.y
            cx += (point_i.x + point_j.x) * factor
            cy += (point_i.y + point_j.y) * factor

        cx /= (6 * area)
        cy /= (6 * area)

        return Point(cx, cy, 0)

    def get_adjacent_polygons(self, polygon_id: int) -> List[int]:
        """获取相邻的多边形"""
        adjacent_polygons = set()
        polygon = self.polygons[polygon_id]

        for edge_id in polygon.boundary_edges:
            edge = self.edges[edge_id]
            if edge.right_polygon_id != 0 and edge.right_polygon_id != polygon_id:
                adjacent_polygons.add(edge.right_polygon_id)

            # 检查反向边
            reverse_edge = self.edges[-edge_id]
            if reverse_edge.right_polygon_id != 0 and reverse_edge.right_polygon_id != polygon_id:
                adjacent_polygons.add(reverse_edge.right_polygon_id)

        return list(adjacent_polygons)

    def get_edges_around_point(self, point_id: int) -> List[int]:
        """获取围绕某个点的所有边"""
        edges_around = []

        for edge_id, edge in self.edges.items():
            if edge.start_point_id == point_id:
                edges_around.append(edge_id)

        return edges_around

    def validate_topology(self) -> bool:
        """验证拓扑关系的一致性"""
        # 检查边的连通性
        for edge_id, edge in self.edges.items():
            if edge.start_point_id not in self.points:
                return False
            if edge.end_point_id not in self.points:
                return False

        # 检查多边形的闭合性
        for polygon_id, polygon in self.polygons.items():
            if len(polygon.boundary_edges) < 3:
                return False

        return True

    def print_topology_info(self):
        """打印拓扑信息"""
        print("=== DIME拓扑数据结构信息 ===")
        print(f"点数: {len(self.points)}")
        print(f"边数: {len(self.edges) // 2}")  # 每对正反向边算一条
        print(f"多边形数: {len(self.polygons)}")

        print("\n点信息:")
        for point_id, point in self.points.items():
            print(f"  点{point_id}: ({point.x}, {point.y})")

        print("\n边信息:")
        for edge_id, edge in self.edges.items():
            if edge_id > 0:  # 只显示正向边
                print(f"  边{edge_id}: {edge.start_point_id}->{edge.end_point_id}, "
                      f"左多边形: {edge.left_polygon_id}, 右多边形: {edge.right_polygon_id}")

        print("\n多边形信息:")
        for polygon_id, polygon in self.polygons.items():
            adjacent = self.get_adjacent_polygons(polygon_id)
            print(f"  多边形{polygon_id}: 面积={polygon.area:.2f}, "
                  f"边数={len(polygon.boundary_edges)}, 相邻多边形={adjacent}")


# 示例使用
def main():
    # 创建DIME拓扑结构
    dime = DIMETopology()

    # 添加点（创建一个矩形和一个三角形）
    p1 = dime.add_point(0, 0)
    p2 = dime.add_point(4, 0)
    p3 = dime.add_point(4, 3)
    p4 = dime.add_point(0, 3)
    p5 = dime.add_point(2, 4)  # 三角形的顶点

    # 添加多边形（矩形）
    rect_polygon = dime.add_polygon([p1, p2, p3, p4])

    # 添加多边形（三角形）
    triangle_polygon = dime.add_polygon([p2, p3, p5])

    # 更新相邻关系（手动设置共享边的多边形关系）
    # 找到矩形和三角形共享的边
    shared_edge_id = None
    for edge_id, edge in dime.edges.items():
        if (edge.start_point_id == p2 and edge.end_point_id == p3 and
                edge.left_polygon_id == rect_polygon):
            shared_edge_id = edge_id
            break

    if shared_edge_id:
        # 更新共享边的右多边形为三角形
        dime.edges[shared_edge_id].right_polygon_id = triangle_polygon
        # 更新反向边的左多边形为三角形
        dime.edges[-shared_edge_id].left_polygon_id = triangle_polygon

    # 验证拓扑
    if dime.validate_topology():
        print("拓扑关系验证通过！")
    else:
        print("拓扑关系验证失败！")

    # 打印拓扑信息
    dime.print_topology_info()

    # 测试相邻多边形查询
    print(f"\n多边形{rect_polygon}的相邻多边形: {dime.get_adjacent_polygons(rect_polygon)}")
    print(f"多边形{triangle_polygon}的相邻多边形: {dime.get_adjacent_polygons(triangle_polygon)}")


if __name__ == "__main__":
    main()