"""
等值线数据结构
"""
class CPoint:
    def __init__(self, id, x, y, z):
        self.id = id
        self.x = x
        self.y = y
        self.z = z

class ContourLine:
    def __init__(self, points:list, value):
        self.points = points
        self.value = value

class Triangle:
    def __init__(self, id, p_ids:list, neighbor_tri:list):
        self.id = id
        self.p_ids = p_ids
        self.neighbor_tri = neighbor_tri
