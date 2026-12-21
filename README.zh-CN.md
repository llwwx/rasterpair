# rasterpair

**遥感影像与标签训练前配对与亚像元对齐体检工具。**
运行时零第三方依赖（只用 Python 标准库），不依赖 GDAL，不做任何重采样。

[English](README.md) · [消融实验报告](docs/ablation.md) · [技术报告](docs/technical_report.md) · [形式化不变量](docs/formal_invariants.md) · [静态演示页](space/)

遥感分割、变化检测和定量反演训练里最容易静默翻车的两件事，`rasterpair` 在第一个 epoch 之前给出答案：

1. **整批目录配对对不对？** 孤儿影像、孤儿标签、多对一词干碰撞（两个产品映射到同一个标签名），以及同一切片同时出现在 `train` 和 `val`——按文件名查，也按完全相同的地理足迹查。
2. **两个都是 `512 × 512` 的数组，是否逐像元覆盖同一块地面？** 原点偏移多少像元；`PixelIsArea` 与 `PixelIsPoint` 混用造成的半像元错位；0.4 % 分辨率差在图幅远角累积成的数像元漂移；旋转与南北翻转；数值相同而投影带不同的 CRS 错配；标签有多少落在影像的 NoData 黑边上。

形状检查看不见的 0.5 像元平移，在 512² 场景上让评估上限掉 **约 4.9 个 mIoU 点**，用错位标签训练后平均掉 **约 4.0 点**（四类场景 2.9–4.6 点）；1 像元容差的边界 F1 对它完全无反应（见[技术报告第 2 节](docs/technical_report.md#2-静默错位的代价)）。

## 安装

```bash
pip install rasterpair          # 或在仓库内 pip install -e .
```

需要 Python ≥ 3.9。核心包只导入标准库，由 `tests/test_contracts.py` 的 AST 扫描强制保证。

## 快速上手

```bash
rasterpair check image.tif label.tif                 # 单对体检，终端表格
rasterpair check image.tif label.tif --svg pair.svg  # 同时导出物理坐标叠加图
rasterpair batch --images data/images --labels data/labels --json > audit.json
rasterpair info label.tif                            # 查看解析出的地理参考
```

退出码：`0` 无 FAIL，`1` 至少一个 FAIL（加 `--strict` 时 WARN 也算），`2` 参数错误或文件不可读。训练脚本可以直接用它拦截：

若两个文件匹配规则均未找到栅格，返回用法错误，不把空审计视为成功。漂移阈值要求有限且满足 `0 <= drift-warn <= drift-fail`，有效区阈值满足 `0 <= valid-fail <= valid-warn <= 1`。SVG 导出拒绝覆盖任何已有文件；批量 `--svg-dir` 保留影像相对目录与扩展名（如 `train/tile.tif.svg`），避免不同划分的同名影像相互覆盖报告。

```bash
rasterpair batch --images data/images --labels data/labels || exit 1
```

```text
$ rasterpair check examples/broken/half_pixel_area_point/building_img.tif examples/broken/half_pixel_area_point/building_label.tif
verdict  image             label               offset(px)     drift  validIoU  codes
-------  ----------------  ------------------  -------------  -----  --------  -----
FAIL     building_img.tif  building_label.tif  -0.500,-0.500  0.500  0.996     DRIFT
  [FAIL] DRIFT: max corner drift 0.500 px (origin offset (-0.500, -0.500) px, anchor area/point)
```

两个文件的 tiepoint 与像元尺寸数值完全一样，只有 `GTRasterTypeGeoKey` 不同。

## 检查项

| 代码 | 级别 | 含义 |
|---|---|---|
| `DRIFT` | ≥ 0.05 px 为 WARN，≥ 0.25 px 为 FAIL | 锚点归一化后两套网格四角的最大切比雪夫漂移；信息里写明成因（锚点混用、原点偏移、尺度、旋转、轴翻转） |
| `CRS` | FAIL | 两侧 EPSG 都已知且不同（一侧没有 CRS 时记 `INFO`，例如 World File） |
| `VALID` | < 0.90 为 WARN，< 0.50 为 FAIL | 去掉 NoData 后两侧有效区在地图坐标下精确求交的 IoU |
| `SHAPE` | FAIL | 数组尺寸不同 |
| `SRC` | WARN | GeoTIFF 旁的 World File 与内部标签不一致 |
| `NOGEO` | WARN | 某一侧没有地理参考 |
| 批量 | FAIL / WARN | 碰撞与跨划分重复为 FAIL，孤儿为 WARN |

阈值可用 `--drift-warn`、`--drift-fail`、`--valid-warn`、`--valid-fail` 调整；默认值取在实测 mIoU 损失约 0.6 点和约 2.5 点处。

支持格式：Classic TIFF 与 BigTIFF（`II`/`MM` 两种字节序）、条带或瓦片、无压缩或 Deflate、水平差分预测；GeoTIFF 的 `ModelPixelScale` + `ModelTiepoint` 或 `ModelTransformation`、`GeoKeyDirectory`（EPSG、`GTRasterTypeGeoKey`）、`GDAL_NODATA`；TIFF/PNG/JPEG 的伴生 World File（`.tfw`/`.jgw`/`.pgw`/`.wld`）；ENVI `.hdr` 的 `map info` 与 BSQ/BIL/BIP 数据。

## 原理

三个核心机制，每一个都在消融里被证明是某类缺陷唯一的拦截者：

- **M1 · 像元锚点语义归一化。** 所有地理参考统一映射成以像元左上角为锚的规范仿射：`PixelIsPoint` 与 World File 复合一个 `(−½, −½)` 像元平移。只比原始数值会漏掉全部 Area/Point 混用，并把正确补偿过的配对全部误报。
- **M2 · 全域四角漂移与有效区审计。** 标签像元到影像像元的映射 `M = A⁻¹·B` 是仿射的，漂移场 `M(p) − p` 也是仿射的，最大值必在网格角点（证明见[形式化不变量](docs/formal_invariants.md)）；同时取两套网格的角点，使指标在影像/标签互换下对称。NoData 黑边归约成逐行有效区间，在地图坐标下作为精确多边形求交。
- **M3 · 确定性二分配对。** 路径按 `(划分, 归一化词干)` 分组；任何一侧多于一个文件即判为碰撞，而不是静默“后写覆盖”；同一词干或同一足迹出现在多个划分即报告泄漏。

全程不重采样。SVG 叠加图的每个顶点都是本栅格整数格点 `affine(i, j)` 的像；测试会把每个顶点反算回像元坐标并检查其为整数。

0.2.1 版先在地图坐标中计算原点差再施加逆线性变换，以减小大投影坐标的数值抵消。判定规则与阈值不变，极小的几何量与冻结 v1 可能有浮点差异；Python 与浏览器内核同步。

## 实证

<!-- table:headline -->
| measure | value |
|---|---:|
| defect recall / false-positive rate (236 pairs) | 0.993 / 0.000 |
| false-positive rate before ablation-driven pruning | 0.426 |
| recall of array-shape check alone | 0.059 |
| batch pairing: pairs / collisions / cross-split recall | 1.00 / 1.00 / 1.00 |
| open a 201 MB TIFF: bytes read, speed-up | 294 B, 230× |
<!-- /table:headline -->

![对齐](figures/fig1_alignment.png)
*图 1 —（a）tiepoint 数值完全相同的 512 × 512 影像–标签对；（b）左上角两套像元格网相差半个像元；（c）0.4 % 分辨率差的漂移场，原点为 0，远角 2.05 px；（d）只查原点的检查漏掉该情形；（e）24 个场景上 mIoU 损失随漂移的变化；（f）1 px 容差边界 F1 在 1.5 px 以下完全失明。*

![数据集](figures/fig2_dataset.png)
![消融](figures/fig3_ablation.png)

所有插图都可用 `python benchmarks/run_all.py` 复现（`figures/` 下 800 dpi PNG + EPS）。

## 静态演示页

`space/` 是 Hugging Face Static Space：原生 HTML/CSS/JS，无构建、无后端。拖入 GeoTIFF / World File / ENVI 文件或文件夹，或一键加载自带故障样例；页面在本地完成配对、体检，并在地图坐标下叠加两套网格（边缘、棋盘格、混合三种视图与 ×40 放大镜），每个像元按自身足迹绘制。`space/rasterpair-core.js` 在样例与 Hypothesis 随机栅格上与 Python 引擎逐字段比对（`tests/test_space_js.py`，需 Node）。

## Python API

```python
import rasterpair as rp

img, lbl = rp.open_raster("img.tif"), rp.open_raster("label.tif")
report = rp.audit_pair(img, lbl)          # .verdict, .findings, .metrics
pairing = rp.pair_files(rp.scan("images"), rp.scan("labels"), "images", "labels")
```

## 开发

```bash
pip install -e ".[dev]"
pytest
ruff check .
python benchmarks/run_all.py --skip-damage
```

## 许可

MIT
