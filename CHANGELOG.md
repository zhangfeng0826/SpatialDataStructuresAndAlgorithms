# 更新日志（CHANGELOG）

本文件记录《空间数据结构与算法》配套代码库的整理过程。2026-12 的四个批次，目标是让代码与教材 V4 的程序清单逐条对应、并且"克隆即可运行"。

版本号沿用 `0.x`：`0.1` 为教材初版配套代码，`0.2`（2026-12-25）为本次整理。

## [0.2.1] - 2026-12-26

### 修复：5 个脚本的运行缺陷（外加 3 处同类问题）

| 文件 | 症状 | 修法 |
| :--- | :--- | :--- |
| `Chapter4/convolution/visualizeconvolution.py` | 画布 2×3 只有 3 列，却有 4 个卷积核，`axes[1, 3]` 索引越界 | 6 个面板改用 `axes.ravel()` 依次填充 |
| `Chapter7/RegularGrid/natural_neighbor_interpolation.py` | scipy 的 `find_simplex([x, y])` 返回 0 维数组，`simplex[0]` 报 too many indices（共 3 处）；`voronoi_plot_2d` 不接受 `show_points`/`line_colors`，关键字被透传给 `Line2D` | 三处统一 `np.atleast_1d(...)`；Voronoi 只传 `ax` |
| `Chapter7/TIN/constrained_delaunay_triangulation.py` | 三角形存为 tuple，`t.copy()` 抛 `AttributeError` | 改为 `[tuple(t) for t in self.triangles]` |
| `Chapter8/basic_topographic_features.py` | ① matplotlib ≥3.9 把 `boxplot(labels=)` 改名 `tick_labels`；② `NamedTemporaryFile` 句柄未关闭即 `os.unlink`，Windows 报 `WinError 32` | ① `try` 新版 / `except TypeError` 旧版；② 先 `tmp.close()` 再写、出块后删除 |
| `Chapter3/bently-ottmann.py` | 处理交点事件时交换两线段位置后，同一交点被重新检出并入队，事件队列永不空转（180 s 超时） | 加 `handled` 集合按「线段对 + 交点」去重，并补"仅相邻才交换"的不变量检查；修复后 0.1 s 完成 |

### 文档

- `README.md`、`CHANGELOG.md` 中的"附录 E"改为"附录 D"：讲义已删除原附录 C（Markdown 转 Word），原附录 D、E 顺次前移为 C、D。
- `labs/README.txt`（讲义仓库）的运行环境说明去本地化：删除 QGIS 解释器与 `PYTHONHOME` 硬编码，改为 `venv` + `pip install numpy scipy shapely matplotlib`。

以下为 2026-12-25 的整理记录。

## [0.2] - 2026-12-25

### 新增：13 个脚本（补齐教材有、代码缺的算法）

每个脚本都可独立运行，输出控制台摘要 + 同目录同名 png，并自带对拍或自检。

| 文件 | 对应教材 | 自检要点 |
| :--- | :--- | :--- |
| `Chapter4/connected_components_distance_transform.py` | 程序 4-10、4-11 | 4/8 邻域两遍扫描与 BFS、`scipy.ndimage.label` 划分完全一致；`(1,2)` 与精确 L1 逐像元一致；两遍扫描与多源 Dijkstra 偏差为 0 |
| `Chapter4/cog_read.py` | 4.11 云原生栅格 | 同一幅 4096² 栅格写成条带/瓦片/COG 三种布局，实测目录前置的 IFD 偏移、概览层与窗口读取耗时 |
| `Chapter6/rtree.py` | 程序 6-9、6.6 选型 | 结构不变量（父项 MBR 一致、叶等深、项数在 [m,M]）全部通过；200 次随机查询候选集与暴力解一致 |
| `Chapter6/mvt_tile.py` | 6.7 矢量瓦片 | 手写 protobuf 编码 + 自写解码器回读，几何与属性完全一致；反量化偏差 < 1 个量化单位 |
| `Chapter7/pointcloud_lidar.py` | 7.5 点云与 LiDAR | 开运算窗口 9/15/31/45 的误分-漏分取舍；三路径 RMSE 对比；单点 10 cm ≠ DEM 误差 |
| `Chapter2/coverage_topology.py` | 程序 2-3 | PAL 中每条弧段被引用两次且符号相反；欧拉 V−E+F=2；邻接查询与独立拆边求交一致 |
| `Chapter2/topology_rules.py` | 程序 2-4 | 缝隙/重叠/组合三类脏区面积与解析值一致，80 万点蒙特卡洛独立验证 |
| `Chapter3/polygon_overlay_general.py` | 程序 3-10、3-11 | 凹多边形求交得到 2 个分离环（旧凸裁剪只返回退化单环）；格网采样面积偏差 ≤0.15% |
| `Chapter5/thinning_zhang_suen.py` | 程序 5-7 | 细化后线宽 1 像元、无 2×2 全前景块、8 连通域数不变；跟踪结果首尾相接 |
| `Chapter8/dem/hydrology_fill_accumulation.py` | 程序 8-11 | 填洼后内部洼地 40→0；出口累积量之和 = 像元数；流域互不相交且无遗漏 |
| `Chapter9/csr_graph.py` | 程序 9-4、9-7 | CSR 查询与邻接表逐点一致；CSC 反向最短路偏差 0；封路/禁转生效（说明状态须含入弧） |
| `Chapter10/astar_search.py` | 程序 10-7 | 三算例与 Dijkstra 代价逐位一致，扩展数省 74.9%；h 不可采纳时给出次优反例 |
| `Chapter10/max_flow_min_cut.py` | 程序 10-14 | 最大流 = 最小割；30 个随机小图与暴力枚举割集 30/30 一致 |

以上 13 个文件均**不占用新的程序编号**：教材 4.10、4.11、6.5、6.6、6.7、7.5、2.3、2.4、3.10、3.11、5.7、8.11、9.4、9.7、10.7、10.14 各节原有的程序号不变，无需改书。

### 修复：5 个代码缺陷

1. `Chapter6/polygon.py`：`contains_point` 中 `self.points[i+1]` 越界（末顶点的闭合边未回绕），且射线判据误写为 `intersect_x >= 0`（应比较待判点 `point.x`）；一并删除末尾重复推进 `p1/p2` 的死代码。示例输出由崩溃变为 `(True, 1)`。
2. `Chapter6/linesegment.py`：`Segment.__init__(self, id, left_point, right_point)` 需要 3 个参数，演示只传 2 个导致 `TypeError`，已补 `id`。
3. `Chapter3/Bentley-Ottmann/line_seg_intersection.py`：依赖已停止维护的 `bintrees`（Python 3.12 无法安装），程序 3-6 因此完全无法运行。改为"有 bintrees 用官方实现，否则回退到本目录自带的 `avl_tree.py`"，接口兼容，扫描线算法一字未改。测试输出 7 个交点，与暴力两两求交一致。
4. `Chapter8/dem/visibility_analysis.py`：`import rasterio` 后直接调用 `rasterio.plot.plotting_extent`，子模块未导入导致 `AttributeError`；补 `import rasterio.plot` 并注明原因。
5. 同上文件：`plotting_extent({...dict...})` 用法错误（`ValueError: transform is required if source is an array`），改为 `plotting_extent(result['viewshed'], result['transform'])`。

### 变更：工程与一致性

- `Chapter1/bigoh.py`：原为 `input()` 读 10 个整数，在 IDE/批量运行下会永久阻塞或抛 `EOFError`。改为"优先读标准输入，不可用时回退内置样本并提示"，补模块 docstring 与 `__main__`，排序逻辑未动。文件名保留，因为教材第 01 章程序 1-3 的标题引用了它。
- `Chapter8` 下 6 个脚本（`dem/flow_analysis.py`、`dem/inundate_analysis.py`、`dem/ridges_valley.py`、`dem/terrain_profile_line.py`、`dem/visibility_analysis.py`、`real_dem_valley_ridges_analysis.py`）：原先硬编码 `dem.tif`、`input_dem.tif`、`data/dem.asc` 等仓库里不存在的外部数据，克隆后必然 `FileNotFoundError`。现统一改为基于 `__file__` 的路径，缺数据时用 `ensure_demo_dem()` 自动合成演示 DEM（GTiff/float32/EPSG:32650/30 m），已有则复用；`ridges_valley.py` 缺 whitebox 时打印中文提示并正常退出。
- `Chapter7` 下 7 个等值线相关文件与 `Chapter3/test.py`：只在文件头 docstring 增加"与哪个文件重复、差异、该用哪个"的说明，逻辑未动。核对时确认仓库中并不存在 `contour/marching_squares.py`，权威实现是 `ContourGenerationAlgorithm/marching_squares.py`；`using_marching_squares_algorithm.py` 与 `contour/dem2contour.py` 函数集几乎逐行相同，建议只维护后者。
- 重命名：`Chapter8/dem/visibility _analysis.py` → `visibility_analysis.py`（原名含空格）；`Chapter3/Bentley–Ottmann/` → `Chapter3/Bentley-Ottmann/`（原名用了 EN DASH，不是合法标识符字符）。

### 新增：工程化四件套

- `run_all.py`：遍历全部脚本（105 个），以脚本所在目录为 cwd、强制 `MPLBACKEND=Agg`、stdin 接空、单脚本超时，结果分 PASS/FAIL/SKIP/TIMEOUT 并汇总；支持 `--list`、`--chapter`、`--only`、`--timeout`。
- `requirements.txt`：必需（numpy/scipy/matplotlib）与按章可选（rasterio/shapely/networkx/geopandas/pandas/scikit-image）分组；GDAL、whitebox 只作注释不硬装。
- `.gitignore`：Python 常规项、编辑器目录、虚拟环境、日志与中间栅格产物；**不忽略 `*.png`**。
- `README.md`：重写为安装、十章结构、运行方式、教材与附录 D 对应关系、已知约束五部分。

### 同步：教材 V4 的五处修正

1. 第 04 章表 4-3：`(1,√2)` 原标"精确 L2、误差 0"，实际只在轴向与纯对角方向精确，`(2,1)` 方向高估 7.96%（1+√2 = 2.414 > √5 = 2.236）。表改为"对角方向误差 / 最大误差"两列。
2. 第 04 章 4.10.3 精度分析：区分"对角误差"（3-4 为 −5.72%、5-7 为 −1.01%）与"最坏方向误差"（5-7 在斜率为 1/2 的方向高估约 7.7%）；写明程序 4-11 只实现 8 邻域的两权重，完整的 5-7-11 需再加 `c=11` 的骑士步（16 邻域，最大误差降到约 2%）。
3. 第 04 章图 4-13 与生成脚本 `image_scripts/draw_ch04_cc_dt.py`：图中"5-7-11 倒角取 (a,b)=(5,7)"改为"5-7 倒角"，误差小表补上最坏方向数值。
4. 第 06 章 6.7.3：量化精度的"再放大也不会变细"补限定为"同一块瓦片内"，并说明换到 z=15 步长约 0.30 m。
5. 第 02 章 2.4.3 讲解第 4 条：原文"A 与 C 仅在结点 n₈ 点接触、不共享边"与表 2-4 矛盾（`a₈` 左 A 右 C，二者共享该边）。改为"A 经 a₉ 与 B 相邻、经 a₈ 与 C 相邻，B 与 C 经 a₁₀ 相邻；n₈ 为三弧交汇、三面共点，点接触须由结点—面表表达"。

### 已知限制（待作者裁决）

- `Chapter3/Bentley-Ottmann` 的演示脚本运行约 173 s（自带 AVL 比 bintrees 慢），接近 `run_all.py` 默认 180 s 上限。
- 教材教学版 Bentley–Ottmann 相对暴力两两求交有约 2.7% 漏报（随机 300 条线段：8947 vs 9194，无假点）。这是"只在事件点检查相邻对 + 就地改写端点"的简化所致，属算法取舍而非代码缺陷。
- 命名与重复尚未处理：`Chapter3/bently-ottmann.py`（拼写）与 `Bentley-Ottmann/` 目录并存；`Chapter3/test.py`、`testprojection.py` 命名无描述性；`Chapter8/valley_ridges_analysis.py` 与 `real_dem_valley_ridges_analysis.py` 内容高度重叠。

### 验证方式

```bash
python run_all.py --list          # 列出 105 个脚本
python run_all.py --chapter 2     # 分章运行并汇总 PASS/FAIL/SKIP/TIMEOUT
python run_all.py --only rtree --timeout 120
```

无显示环境请设 `MPLBACKEND=Agg`；缺可选依赖的脚本会被标记为 SKIP，不影响其余脚本。
