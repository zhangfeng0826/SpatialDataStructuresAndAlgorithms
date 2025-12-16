from point import Point

def getIntersection(start_point1,end_point1, start_point2, end_point2):
    #假定传入的参数都是正确的，即：点都是符合要求的。
    if start_point1 is None or end_point1 is None or start_point2 is None or end_point2 is None:
        return False
    if not isinstance(start_point1 ,Point) or not isinstance(end_point1 ,Point) or not isinstance(start_point2 ,Point) or not isinstance(end_point2 ,Point):
        return False
    if start_point1 == end_point1 or start_point2 == end_point2:
        return False
    if start_point1 == start_point2 and end_point1 == end_point2:
        return False

    #if start_point1 == end_point1 and start_point2 == end_point2:
    start_flag1 = start_point1.sideplr(start_point2, end_point2)
    end_flag1 = end_point1.sideplr( start_point2, end_point2)
    if start_flag1 == 0:
        return [start_point1.x, start_point1.y]
    elif end_flag1 == 0:
        return [end_point1.x, end_point1.y]
    if start_flag1 * end_flag1>0:
        return False
    start_flag2 = start_point2.sideplr(start_point1, end_point1)
    end_flag2 = end_point2.sideplr(start_point1, end_point1)
    if start_flag2 == 0:
        return [start_point2.x, start_point2.y]
    elif end_flag2 == 0:
        return [end_point2.x, end_point2.y]
    if start_flag2 * end_flag2>0:
        return False
    if start_point1.x == end_point1.x:
        if start_point2.x == end_point2.x:
            return False
        else:
            slope2 = (end_point2.y - start_point2.y)/(end_point2.x - start_point2.x)
            y = slope2*(start_point1.x - start_point2.x)+start_point2.y
            return [start_point1.x, y]
    else:
        if start_point2.x == end_point2.x:
            slope1 = (end_point1.y - start_point1.y)/(end_point1.x - start_point1.x)
            y = slope1*(start_point2.x - start_point1.x)+start_point1.y
            return  [start_point2.x, y]
        else:
            slope1 = (end_point1.y - start_point1.y) / (end_point1.x - start_point1.x)
            slope2 = (end_point2.y - start_point2.y) / (end_point2.x - start_point2.x)
            x = (slope1*start_point1.x - slope2 *start_point2.x + start_point2.y - start_point1.y)/(slope1-slope2)
            y = slope1 * (x - start_point1.x) + start_point1.y
            return [x, y]


