# 空间数据结构与算法 · 教材配套代码

《空间数据结构与算法》教材配套代码仓库，按章收录理论课用到的程序示例。每个 `.py` 都能独立运行，运行后在脚本同目录打印控制台摘要并保存同名 png。

## 环境与安装

- Python ≥ 3.10（作者验证环境：Python 3.12 + numpy 2.4 + scipy 1.17 + matplotlib 3.10）
- 安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 分两组：`numpy / scipy / matplotlib` 为必需；`rasterio / shapely / networkx / geopandas / pandas / scikit-image` 按章节可选，只跑第 2、3 章与第 9、10 章中不依赖这些库的脚本时可以不装。GDAL 与 whitebox 见文件内注释。

- 无显示环境（服务器、SSH、CI）运行前设置后端，避免 `plt.show()` 卡住：

```bash
$env:MPLBACKEND="Agg"          # Windows PowerShell
export MPLBACKEND="Agg"        # Linux / macOS / Git Bash
```

- 中文显示：脚本已把字体设为 `SimHei / Microsoft YaHei / DejaVu Sans`。Windows 及 QGIS 自带 Python 一般可直接出图；Linux 下若中文变成方框，安装任一中文字体（如 `fonts-wqy-zenhei`）后重建 matplotlib 字体缓存即可。

## 目录结构

```text
Chapter1/   复杂度入门与演示数据生成（冒泡排序、geojson/tif 示例数据）
Chapter2/   实体与拓扑数据结构（点线面、叉积、Coverage、弧段—结点表与拓扑规则）
Chapter3/   矢量算法（距离面积、DE-9IM、投影与坐标变换、多边形叠加、扫描线求交、矢量压缩）
Chapter4/   栅格编码与栅格运算（游程/四叉树/COG、卷积、连通域与距离变换）
Chapter5/   栅格矢量互转（扫描线填充、边界追踪）与 Zhang-Suen 细化
Chapter6/   空间索引（B 树、k-d 树、点四叉树、R 树、MVT 瓦片）
Chapter7/   空间内插与表面建模（IDW/Kriging/TPS 等、TIN 构建、Marching Squares 等值线、点云）
Chapter8/   DEM 分析（坡度坡向、流向与汇流、洼地填充、淹没、可视域、谷脊线、地形剖面）
Chapter9/   图的数据结构（邻接表、邻接矩阵、CSR、完全图与绘图）
Chapter10/  图搜索与网络优化（BFS/DFS、Dijkstra、Floyd、A*、最小生成树、最大流最小割）
run_all.py  批量运行脚本，按章汇总 PASS/FAIL/SKIP/TIMEOUT
```

## 怎么运行

单个脚本（在仓库根目录直接运行即可，脚本内部已处理同目录导入）：

```bash
python Chapter2/coverage_topology.py
```

若使用其它解释器，把 `python` 换成该解释器的可执行文件即可。以 QGIS 自带 Python（自带 GDAL/rasterio 生态）为例，需先把 `PYTHONHOME` 指到其 `apps\PythonXY` 目录：

```powershell
$env:PYTHONHOME="<QGIS 安装目录>\apps\Python312"
& "<QGIS 安装目录>\bin\python.exe" Chapter6/rtree.py
```

批量运行：

```bash
python run_all.py                      # 跑 Chapter1～Chapter10 全部脚本
python run_all.py --list               # 只列出待运行脚本，不实际运行
python run_all.py --chapter 4          # 只跑第 4 章
python run_all.py --only kdtree        # 只跑文件名含 kdtree 的脚本
python run_all.py --timeout 60         # 单脚本超时改为 60 s（默认 180 s）
```

`run_all.py` 只用标准库，逐个脚本在**脚本所在目录**启动子进程，并强制 `MPLBACKEND=Agg`、`PYTHONIOENCODING=utf-8`：

- 每个脚本打印一行 `[PASS] Chapter2/coverage_topology.py (1.6 s)`；
- 完整输出写入系统临时目录的 `sdsa_run_logs/<章节>/<脚本>.log`；
- 结尾打印按章的 PASS/FAIL/SKIP/TIMEOUT 计数与总耗时，并列出失败脚本及其错误摘要；
- 出现 FAIL 或 TIMEOUT 时退出码为 1，可直接用于课前自检与 CI。

输出说明：每个脚本打印中文摘要（算法步骤、关键数值、复杂度对比等），并在同目录生成同名 png（如 `Chapter6/rtree.png`）。这些 png 既是运行结果也是教材插图，随仓库一起保留。

## 与教材对应

各章 `.py` 与教材程序清单（程序 X-Y）一一对应，文件头部 docstring 注明了对应小节与程序号，例如 `Chapter6/rtree.py` 对应 6.5 节程序 6-9、`Chapter10/astar_search.py` 对应 10.3.2 节程序 10-7。

附录 E 的 16 组上机实验与本仓库目录的对应关系：

| 实验 | 主题 | 目录 |
| :-: | :--- | :--- |
| 1 | 数据与环境：量内存与量时间 | `Chapter1/` |
| 2 | 弧段—结点表与欧拉校验 | `Chapter2/` |
| 3～5 | 距离与面积、DE-9IM、缓冲区与 D-P 简化 | `Chapter3/` |
| 6～7 | 游程/四叉树/块式编码、卷积与连通域 | `Chapter4/` |
| 8 | 栅格化与矢量化闭环 | `Chapter5/` |
| 9 | k-d 树与 R 树 | `Chapter6/` |
| 10～11 | 空间内插与 TIN、等值线与点云 | `Chapter7/` |
| 12 | 坡度、流向与汇流 | `Chapter8/` |
| 13 | 建图与 CSR | `Chapter9/` |
| 14 | 最短路与服务区 | `Chapter10/` |
| 15 | 综合一：数据质检与建图 | `Chapter2/` `Chapter3/` `Chapter9/` |
| 16 | 综合二：服务区、精度与答辩 | `Chapter10/` |

## 已知约束

- **可选依赖**：`rasterio`（10 个脚本）、`shapely`（6 个）、`networkx`（3 个）、`geopandas`（3 个）、`pandas`（1 个）、`scikit-image`（3 个）、`GDAL`（1 个）、`whitebox`（2 个可选分支）。缺依赖时脚本会报 `ModuleNotFoundError` 或自行提示后退出，`run_all.py` 统一记为 SKIP，不影响其余脚本。
- **DEM 演示数据**：仓库不含真实 DEM。第 8 章脚本在找不到外部 DEM 时会自动合成 `demo_dem.tif`（中间产物，已被 `.gitignore` 忽略），因此首次运行该章会慢一些。
- **示例数据**：`Chapter1/data/` 下有少量演示数据（geojson、tif），可由 `Chapter1/create_demo_data.py` 重新生成。
- **运行产物**：脚本会把 png 写在自身所在目录，把水文中间 tif（`flow_direction_*.tif`、`accumulation_*.tif` 等）留在章节目录；这些都是可再生的运行产物，清理后重跑即可。

## 许可与引用

- 代码采用 **MIT** 许可，可自由用于教学、科研与商业项目，保留版权声明即可，条款见 [LICENSE](LICENSE)。
- 配套教材《空间数据结构与算法》（V4 修订版）的文字、插图与实验文本采用 **CC BY-NC-SA 4.0**，商业出版与付费课程须另行取得作者授权。
- 建议引用格式：张峰.《空间数据结构与算法》配套代码. 山东农业大学, 2026.
- 变更记录见 [CHANGELOG.md](CHANGELOG.md)。
