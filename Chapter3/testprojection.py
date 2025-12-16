from projection import ProjectionTransformer

transformer = ProjectionTransformer()

points_3d = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
points_lonlat = [(0, 0), (45, 45), (90, 0)]

print("正交投影:", transformer.orthographic_projection(points_3d))
print("透视投影:", transformer.perspective_projection(points_3d, d=1))
print("墨卡托投影:", transformer.mercator_projection(points_lonlat))
print("兰伯特投影:", transformer.lambert_projection(points_lonlat, lat0=30, lon0=0, lat1=33, lat2=45))