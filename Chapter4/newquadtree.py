import numpy as np
"""
四叉树生成算法
"""
class Quad():
    def __init__(self, value, dim, nw, ne, se, sw):
        self.value = value
        self.dim = dim
        self.nw = nw
        self.ne = ne
        self.se = se
        self.sw = sw
    def __repr__(self):
        return str(self.value)


def quadtree(data):
    dim = data.shape[0]
    dim2 = int(dim/2)
    unique_values = np.unique(data) #判断是否具有唯一值，如果一个区间只有一个值，那么该区间是一个叶子节点，否则继续划分
    if len(unique_values) == 1:
        return Quad(value=data[0,0], dim=dim, nw=None, ne=None, se=None, sw=None)
    return Quad(value=None, dim = dim, nw = quadtree(data[0:dim2, 0:dim2]), ne = quadtree(data[0:dim2, dim2:,]),se = quadtree(data[dim2:,dim2:,]), sw = quadtree(data[dim2:,0:dim2]))

#############################################################
# 注意: 下面的方法功能是：根据行列号查询该处像元的值
# x, y是区域的左上角的行列号
# 子节点的四个象限排序为 [q.nw, q.ne, q.sw, q.se].
# 每个区域的像元 (x, y) 所属的象限由 quadrant_x（x确定的象限）和 quadrant_y（y确定的象限） 确定。
# quadrant_x和quadrant_y的取值都是 0，1
# nw的时候，两者的值是 0,0（象限索引为0），ne的时候，两者的值是1,0（象限索引为1），
# sw的时候，两者的值是 0,1（象限索引为2），se的时候，两者的值是1,1（象限索引为3）.
# 所以，(x, y) 的象限由 quadrant_x+quadrant_y*2 计算可得。
#############################################################
def query_quadtree(q, x, y):
    if q.value is not None: # 如果是叶子节点
        return q.value      # 直接返回值
    dim = q.dim
    dim2 = int(dim/2)
    quadrant_x, quadrant_y = 0, 0
    if x>=dim2:
        quadrant_x = 1
        x = x-dim2
    if y>=dim2:
        quadrant_y = 1
        y = y-dim2
    qnum = quadrant_x+quadrant_y*2
    return query_quadtree([q.nw,q.ne,q.sw,q.se][qnum], x, y)


if __name__ == '__main__':
    data0 = np.array(
        [[0, 1, 2, 2],
         [2, 2, 2, 2],
         [0, 0, 2, 0],
         [0, 0, 1, 0]])
    data1 = np.array(
        [[0,0,0,0,0,0,1,0,1,1,1,1,0,0,0,0],
         [0,0,0,0,0,0,1,0,1,1,1,1,0,0,0,0],
         [0,0,0,0,0,0,1,1,1,1,1,1,0,0,0,0],
         [0,0,0,0,0,0,1,1,1,1,1,1,0,0,0,0],
         [1,1,1,1,0,0,0,0,0,0,1,1,1,0,0,0],
         [1,1,1,1,0,0,0,0,0,0,0,0,1,0,0,0],
         [1,1,1,1,0,0,0,0,0,0,0,0,0,0,1,1],
         [1,1,1,1,0,0,0,0,0,0,0,0,0,0,1,1],
         [0,0,1,1,0,0,0,0,1,1,1,1,1,1,1,1],
         [0,0,1,1,0,0,0,0,1,1,1,1,1,1,1,1],
         [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],
         [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],
         [1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],
         [1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],
         [0,0,1,1,0,0,1,1,0,0,0,0,0,0,1,1],
         [0,0,1,1,0,0,1,1,0,0,0,0,0,0,1,1]])
    q = quadtree(data0)

    for y in range(q.dim):
        for x in range(q.dim):
            print(query_quadtree(q, x, y))