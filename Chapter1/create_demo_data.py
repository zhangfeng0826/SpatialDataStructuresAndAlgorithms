# ====================================================
# 实验一：空间数据自动生成脚本
# 运行本脚本将在当前目录下创建 data 文件夹并生成所有实验数据
# ====================================================

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point, LineString, Polygon
import rasterio
from rasterio.transform import from_origin
import os

# 创建数据目录
data_dir = './data'
if not os.path.exists(data_dir):
    os.makedirs(data_dir)
    print(f"创建目录: {data_dir}")
else:
    print(f"目录已存在: {data_dir}")

print("="*50)
print("开始生成实验数据...")
print("="*50)

# ====================================================
# 1. 生成矢量数据 - 点（北京高校）
# ====================================================
print("\n1. 生成点数据：北京高校...")

# 北大、清华、人大等高校的坐标（近似）
universities_data = {
    'name': ['北京大学', '清华大学', '中国人民大学', '北京师范大学', '北京理工大学',
             '中国农业大学', '北京航空航天大学', '北京交通大学', '北京科技大学', '中国地质大学',
             '北京林业大学', '中国矿业大学', '中国石油大学', '北京化工大学', '北京工业大学',
             '首都师范大学', '首都医科大学', '中央民族大学', '华北电力大学', '北京邮电大学'],
    'type': ['综合', '理工', '综合', '师范', '理工',
             '农业', '理工', '理工', '理工', '理工',
             '林业', '理工', '石油', '理工', '理工',
             '师范', '医药', '民族', '理工', '理工'],
    'student_count': [30000, 40000, 25000, 20000, 28000,
                      20000, 30000, 15000, 18000, 15000,
                      15000, 12000, 10000, 12000, 25000,
                      15000, 12000, 10000, 20000, 15000]
}

# 生成围绕北大附近的随机坐标
np.random.seed(42)  # 固定随机种子，使结果可重复
base_lon, base_lat = 116.3, 39.99  # 北大附近中心点
lons = base_lon + np.random.randn(len(universities_data['name'])) * 0.05
lats = base_lat + np.random.randn(len(universities_data['name'])) * 0.03

# 创建GeoDataFrame
geometry = [Point(xy) for xy in zip(lons, lats)]
universities_gdf = gpd.GeoDataFrame(
    universities_data,
    geometry=geometry,
    crs="EPSG:4326"  # WGS84坐标系
)

# 保存为GeoJSON
universities_path = os.path.join(data_dir, 'beijing_universities.geojson')
universities_gdf.to_file(universities_path, driver='GeoJSON')
print(f"  已生成 {len(universities_gdf)} 个大学点")
print(f"  保存至: {universities_path}")

# ====================================================
# 2. 生成矢量数据 - 线（北京道路）
# ====================================================
print("\n2. 生成线数据：北京道路...")

# 生成几条不同弯曲程度的道路
roads_data = []

# 道路1：比较直的道路（长安街的一段）
lon1 = np.linspace(116.3, 116.5, 20)
lat1 = np.linspace(39.91, 39.91, 20) + np.random.randn(20) * 0.002
roads_data.append(LineString([(lon1[i], lat1[i]) for i in range(len(lon1))]))

# 道路2：中等弯曲（二环的一段）
t = np.linspace(0, 2*np.pi, 50)
lon2 = 116.35 + 0.1 * np.cos(t)
lat2 = 39.93 + 0.08 * np.sin(t)
# 只取四分之一圆
idx = t <= np.pi/2
roads_data.append(LineString([(lon2[i], lat2[i]) for i in range(len(lon2)) if idx[i]]))

# 道路3：很弯曲（山区道路模拟）
lon3 = np.linspace(116.1, 116.3, 100)
lat3 = 40.0 + 0.05 * np.sin(np.linspace(0, 4*np.pi, 100))
roads_data.append(LineString([(lon3[i], lat3[i]) for i in range(len(lon3))]))

# 道路4-6：更多样化的道路
lon4 = np.linspace(116.2, 116.4, 30)
lat4 = 39.95 + np.cumsum(np.random.randn(30)) * 0.01
roads_data.append(LineString([(lon4[i], lat4[i]) for i in range(len(lon4))]))

lon5 = np.linspace(116.25, 116.45, 40)
lat5 = 39.88 + 0.02 * np.sin(np.linspace(0, 3*np.pi, 40))
roads_data.append(LineString([(lon5[i], lat5[i]) for i in range(len(lon5))]))

lon6 = np.linspace(116.15, 116.35, 25)
lat6 = 39.97 + np.zeros(25)
roads_data.append(LineString([(lon6[i], lat6[i]) for i in range(len(lon6))]))

# 创建道路属性
roads_names = ['长安街', '二环东路', '山区公路', '学院路', '京藏高速', '平安大街']
roads_types = ['主干道', '环路', '山区道路', '次干道', '高速', '主干道']
roads_length = [len(LineString([(lon1[i], lat1[i]) for i in range(len(lon1))]).coords),
                len(LineString([(lon2[i], lat2[i]) for i in range(len(lon2)) if idx[i]]).coords),
                100, 30, 40, 25]

# 创建GeoDataFrame
roads_gdf = gpd.GeoDataFrame({
    'name': roads_names[:len(roads_data)],
    'type': roads_types[:len(roads_data)],
    'point_count': [len(road.coords) for road in roads_data]
}, geometry=roads_data, crs="EPSG:4326")

# 保存为GeoJSON
roads_path = os.path.join(data_dir, 'beijing_roads.geojson')
roads_gdf.to_file(roads_path, driver='GeoJSON')
print(f"  已生成 {len(roads_gdf)} 条道路")
print(f"  保存至: {roads_path}")

# ====================================================
# 3. 生成矢量数据 - 面（北京行政区）
# ====================================================
print("\n3. 生成面数据：北京行政区...")

# 生成几个区的多边形（简化的轮廓）
districts_data = []

# 海淀区（复杂形状，带“突出”）
haidian_x = [116.25, 116.35, 116.38, 116.40, 116.38, 116.35, 116.30, 116.25, 116.22, 116.20, 116.25]
haidian_y = [39.95, 39.95, 39.98, 40.00, 40.02, 40.05, 40.04, 40.02, 40.00, 39.97, 39.95]
haidian_poly = Polygon([(haidian_x[i], haidian_y[i]) for i in range(len(haidian_x))])
districts_data.append(haidian_poly)

# 朝阳区（相对规则）
chaoyang_x = [116.40, 116.55, 116.55, 116.45, 116.40]
chaoyang_y = [39.90, 39.90, 39.96, 39.96, 39.90]
chaoyang_poly = Polygon([(chaoyang_x[i], chaoyang_y[i]) for i in range(len(chaoyang_x))])
districts_data.append(chaoyang_poly)

# 西城区（小且规则）
xicheng_x = [116.35, 116.38, 116.38, 116.35, 116.35]
xicheng_y = [39.91, 39.91, 39.93, 39.93, 39.91]
xicheng_poly = Polygon([(xicheng_x[i], xicheng_y[i]) for i in range(len(xicheng_x))])
districts_data.append(xicheng_poly)

# 东城区
dongcheng_x = [116.38, 116.42, 116.42, 116.38, 116.38]
dongcheng_y = [39.91, 39.91, 39.94, 39.94, 39.91]
dongcheng_poly = Polygon([(dongcheng_x[i], dongcheng_y[i]) for i in range(len(dongcheng_x))])
districts_data.append(dongcheng_poly)

# 丰台区
fengtai_x = [116.25, 116.35, 116.35, 116.25, 116.22, 116.25]
fengtai_y = [39.85, 39.85, 39.88, 39.88, 39.86, 39.85]
fengtai_poly = Polygon([(fengtai_x[i], fengtai_y[i]) for i in range(len(fengtai_x))])
districts_data.append(fengtai_poly)

# 创建GeoDataFrame
districts_gdf = gpd.GeoDataFrame({
    'name': ['海淀区', '朝阳区', '西城区', '东城区', '丰台区'],
    'area_km2': [430, 470, 50, 40, 300],
    'population': [300, 350, 110, 90, 220]
}, geometry=districts_data, crs="EPSG:4326")

# 保存为GeoJSON
districts_path = os.path.join(data_dir, 'beijing_districts.geojson')
districts_gdf.to_file(districts_path, driver='GeoJSON')
print(f"  已生成 {len(districts_gdf)} 个行政区")
print(f"  保存至: {districts_path}")

# ====================================================
# 4. 生成栅格数据 - 数字高程模型（DEM）
# ====================================================
print("\n4. 生成栅格数据：数字高程模型（DEM）...")

# 创建一个100x100的DEM
width, height = 100, 100
x_min, y_max = 116.0, 40.2  # 左上角坐标
resolution = 0.01  # 约1km分辨率

# 生成地形数据（使用正弦波叠加模拟山脉）
x = np.linspace(0, 2*np.pi, width)
y = np.linspace(0, 2*np.pi, height)
X, Y = np.meshgrid(x, y)

# 模拟地形：山脉 + 山谷
dem_data = (500 * np.sin(X) * np.cos(Y) +  # 主地形起伏
            200 * np.sin(3*X) * np.cos(2*Y) +  # 次级起伏
            100 * np.random.randn(height, width) +  # 随机噪声
            500)  # 基准高程

dem_data = np.maximum(dem_data, 0).astype(np.float32)  # 确保非负

# 定义地理变换信息
transform = from_origin(x_min, y_max, resolution, resolution)

# 写入TIFF文件
dem_path = os.path.join(data_dir, 'small_dem.tif')
with rasterio.open(
    dem_path,
    'w',
    driver='GTiff',
    height=height,
    width=width,
    count=1,
    dtype=dem_data.dtype,
    crs='EPSG:4326',
    transform=transform
) as dst:
    dst.write(dem_data, 1)

print(f"  生成DEM大小: {height}行 × {width}列 = {height*width} 个格子")
print(f"  高程范围: {dem_data.min():.1f} ~ {dem_data.max():.1f}")
print(f"  保存至: {dem_path}")

# ====================================================
# 5. 生成栅格数据 - 遥感影像（多波段）
# ====================================================
print("\n5. 生成栅格数据：遥感影像（多波段）...")

# 创建一个100x100的遥感影像（3个波段）
width_img, height_img = 100, 100

# 生成不同波段的模拟数据
np.random.seed(43)  # 不同的随机种子
# 红色波段（对植被敏感）
red = (0.3 * np.random.randn(height_img, width_img) + 0.4 +
       0.2 * np.sin(np.linspace(0, 4*np.pi, height_img))[:, np.newaxis])
# 绿色波段
green = (0.3 * np.random.randn(height_img, width_img) + 0.5 +
         0.2 * np.cos(np.linspace(0, 4*np.pi, height_img))[:, np.newaxis])
# 蓝色波段
blue = (0.3 * np.random.randn(height_img, width_img) + 0.3 +
        0.1 * np.sin(np.linspace(0, 4*np.pi, width_img))[np.newaxis, :])
# 近红外波段（第4波段）
nir = (0.4 * np.random.randn(height_img, width_img) + 0.7 +
       0.3 * np.sin(np.linspace(0, 6*np.pi, height_img))[:, np.newaxis])

# 堆叠为多波段数据
image_data = np.stack([red, green, blue, nir], axis=0).astype(np.float32)
# 裁剪到0-1范围
image_data = np.clip(image_data, 0, 1)

# 写入TIFF文件（多波段）
image_path = os.path.join(data_dir, 'satellite_small.tif')
with rasterio.open(
    image_path,
    'w',
    driver='GTiff',
    height=height_img,
    width=width_img,
    count=4,  # 4个波段
    dtype=image_data.dtype,
    crs='EPSG:4326',
    transform=transform
) as dst:
    for i in range(4):
        dst.write(image_data[i], i+1)

print(f"  生成影像大小: {height_img}行 × {width_img}列")
print(f"  波段数: 4 (RGB + 近红外)")
print(f"  保存至: {image_path}")

# ====================================================
# 6. 生成数据概览可视化
# ====================================================
print("\n6. 生成数据概览图...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 左上：点数据
universities_gdf.plot(ax=axes[0, 0], markersize=20, color='red', marker='^')
axes[0, 0].set_title(f'点数据：{len(universities_gdf)}所高校')

# 右上：线数据
roads_gdf.plot(ax=axes[0, 1], linewidth=2, column='type', legend=True)
axes[0, 1].set_title(f'线数据：{len(roads_gdf)}条道路')

# 左下：面数据
districts_gdf.plot(ax=axes[1, 0], column='name', legend=True, edgecolor='black', alpha=0.7)
axes[1, 0].set_title(f'面数据：{len(districts_gdf)}个行政区')

# 右下：栅格数据（DEM）
im = axes[1, 1].imshow(dem_data, cmap='terrain', extent=[x_min, x_min+width*resolution,
                                                          y_max-height*resolution, y_max])
axes[1, 1].set_title('栅格数据：数字高程模型')
plt.colorbar(im, ax=axes[1, 1], label='高程（米）')

plt.tight_layout()
preview_path = os.path.join(data_dir, 'data_preview.png')
plt.savefig(preview_path, dpi=150)
plt.show()

print(f"\n数据概览图已保存至: {preview_path}")

# ====================================================
# 7. 生成数据清单文件
# ====================================================
print("\n" + "="*50)
print("数据生成完成！")
print("="*50)

# 列出所有生成的文件
print("\n生成的文件清单：")
files = os.listdir(data_dir)
for file in sorted(files):
    file_path = os.path.join(data_dir, file)
    size_kb = os.path.getsize(file_path) / 1024
    print(f"  - {file} ({size_kb:.1f} KB)")

print(f"\n所有数据已保存至: {os.path.abspath(data_dir)}")
print("\n实验数据准备就绪，可以开始实验了！")