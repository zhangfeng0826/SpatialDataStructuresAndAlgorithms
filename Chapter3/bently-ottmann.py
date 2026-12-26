import heapq
from enum import Enum


class EventType(Enum):
    LEFT_ENDPOINT = 1
    RIGHT_ENDPOINT = 2
    INTERSECTION = 3


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __lt__(self, other):
        if self.x != other.x:
            return self.x < other.x
        return self.y < other.y

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    def __repr__(self):
        return f"Point({self.x}, {self.y})"


class Segment:
    def __init__(self, p1, p2):
        # 确保起点在左侧（x较小），若x相同则在下方（y较小）
        if p1.x > p2.x or (p1.x == p2.x and p1.y > p2.y):
            p1, p2 = p2, p1
        self.start = p1
        self.end = p2
        self.id = id(self)  # 用于区分不同线段

    def get_y_at_x(self, x):
        """计算线段在给定x坐标处的y值"""
        if self.start.x == self.end.x:  # 垂直线段
            return self.start.y
        # 线性插值
        ratio = (x - self.start.x) / (self.end.x - self.start.x)
        return self.start.y + ratio * (self.end.y - self.start.y)

    def __repr__(self):
        return f"Segment({self.start}, {self.end})"


class Event:
    def __init__(self, point, event_type, segment1, segment2=None):
        self.point = point
        self.type = event_type
        self.segment1 = segment1
        self.segment2 = segment2  # 仅在交点事件时使用

    def __lt__(self, other):
        # 优先比较点的x坐标，然后是y坐标，最后是事件类型
        if self.point != other.point:
            return self.point < other.point
        return self.type.value < other.type.value


def get_intersection(s1, s2):
    """计算两条线段的交点，如果没有交点返回None"""
    x1, y1 = s1.start.x, s1.start.y
    x2, y2 = s1.end.x, s1.end.y
    x3, y3 = s2.start.x, s2.start.y
    x4, y4 = s2.end.x, s2.end.y

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-10:  # 平行或重合
        return None

    t_num = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
    u_num = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3))

    t = t_num / denom
    u = u_num / denom

    # 检查交点是否在线段上
    if 0 <= t <= 1 and 0 <= u <= 1:
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        return Point(x, y)

    return None


def bentley_ottmann(segments):
    """
    使用Bentley-Ottmann算法找到所有线段的交点

    Args:
        segments: 线段列表

    Returns:
        交点列表
    """
    event_queue = []  # 事件优先队列
    intersections = set()  # 存储找到的交点
    handled = set()  # 已处理过的交点事件，防止同一交点被反复检出
    status = []  # 当前与扫描线相交的线段（按y坐标排序）

    # 添加线段端点事件
    for segment in segments:
        heapq.heappush(event_queue, Event(segment.start, EventType.LEFT_ENDPOINT, segment))
        heapq.heappush(event_queue, Event(segment.end, EventType.RIGHT_ENDPOINT, segment))

    # 处理事件
    while event_queue:
        event = heapq.heappop(event_queue)
        point = event.point

        if event.type == EventType.LEFT_ENDPOINT:
            segment = event.segment1
            # 将线段添加到状态结构中
            status.append(segment)
            # 按照在当前扫描线位置的y坐标排序
            status.sort(key=lambda s: s.get_y_at_x(point.x))

            # 检查与相邻线段的交点
            idx = status.index(segment)
            # 检查与上方线段的交点
            if idx > 0:
                above = status[idx - 1]
                intersection = get_intersection(segment, above)
                if intersection and intersection.x >= point.x:
                    heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, segment, above))

            # 检查与下方线段的交点
            if idx < len(status) - 1:
                below = status[idx + 1]
                intersection = get_intersection(segment, below)
                if intersection and intersection.x >= point.x:
                    heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, segment, below))

        elif event.type == EventType.RIGHT_ENDPOINT:
            segment = event.segment1
            # 从状态结构中移除线段
            if segment in status:
                idx = status.index(segment)
                status.remove(segment)

                # 检查原先相邻的线段之间是否有交点
                if 0 < idx < len(status) + 1:
                    above = status[idx - 1]
                    below = status[idx] if idx < len(status) else None
                    if below:
                        intersection = get_intersection(above, below)
                        if intersection and intersection.x >= point.x:
                            heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, above, below))

        elif event.type == EventType.INTERSECTION:
            s1, s2 = event.segment1, event.segment2
            # 同一对线段的同一交点只处理一次：交换位置后相邻关系会被重新检出，
            # 若不加判断就会在同一交点上来回交换，事件队列永不为空（死循环）
            key = (min(id(s1), id(s2)), max(id(s1), id(s2)),
                   round(point.x, 9), round(point.y, 9))
            if key in handled:
                continue
            handled.add(key)

            # 记录交点
            intersections.add((point.x, point.y))

            # 交换两条线段在状态结构中的位置；只有二者确实相邻时才交换（算法不变量）
            if s1 in status and s2 in status:
                idx1 = status.index(s1)
                idx2 = status.index(s2)
                if abs(idx1 - idx2) != 1:
                    continue
                status[idx1], status[idx2] = status[idx2], status[idx1]

                # 检查新的相邻关系
                # 对于s1（现在在idx2位置）
                if idx2 > 0:
                    above = status[idx2 - 1]
                    if above != s2:  # 避免重复检查
                        intersection = get_intersection(s1, above)
                        if intersection and intersection.x >= point.x:
                            heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, s1, above))

                if idx2 < len(status) - 1:
                    below = status[idx2 + 1]
                    if below != s2:  # 避免重复检查
                        intersection = get_intersection(s1, below)
                        if intersection and intersection.x >= point.x:
                            heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, s1, below))

                # 对于s2（现在在idx1位置）
                if idx1 > 0:
                    above = status[idx1 - 1]
                    if above != s1:  # 避免重复检查
                        intersection = get_intersection(s2, above)
                        if intersection and intersection.x >= point.x:
                            heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, s2, above))

                if idx1 < len(status) - 1:
                    below = status[idx1 + 1]
                    if below != s1:  # 避免重复检查
                        intersection = get_intersection(s2, below)
                        if intersection and intersection.x >= point.x:
                            heapq.heappush(event_queue, Event(intersection, EventType.INTERSECTION, s2, below))

    return list(intersections)


# 示例使用
if __name__ == "__main__":
    # 创建测试线段
    segments = [
        Segment(Point(0, 0), Point(4, 4)),
        Segment(Point(0, 4), Point(4, 0)),
        Segment(Point(1, 0), Point(1, 5)),
        Segment(Point(0, 2), Point(5, 2))
    ]

    intersections = bentley_ottmann(segments)
    print("找到的交点:")
    for x, y in intersections:
        print(f"({x}, {y})")
