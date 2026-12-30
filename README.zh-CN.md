<div align="center">

<img src="assets/banner.zh-CN.svg" width="100%" alt="rasterpair · 半个像素，也会错过边界。">

[English](README.md) · **简体中文** · [CI](https://github.com/llwwx/rasterpair/actions/workflows/ci.yml) · [许可](LICENSE)

**训练前核对影像与标签 GeoTIFF，排查半像素错位、有效区域重叠异常和跨数据集划分泄漏。**

</div>

**1 分钟上手 · 训练前批量检查影像与标签。** 在项目根目录使用 Python 3.9+ 运行[内置批次](examples/broken/batch/)。其中既有同名冲突，也有跨数据划分的重复瓦片。

```bash
python -m pip install .
rasterpair batch --images examples/broken/batch/images --labels examples/broken/batch/labels --keep-going
```

```text
7 pairs  {'FAIL': 1, 'PASS': 6}  orphans 1/1  collisions 1  cross-split 2
```

此例存在已确认的缺陷，退出码为 `1`。指定 `--keep-going` 后，遇到无法读取的配对会继续检查其余文件。`--json` 在 `errors` 中逐对列出异常，审计不完整时退出码为 `2`。判定只统计成功审计的配对，偏移统计只采用实测值。ENVI 尺寸缺失或无效、TIFF 元数据字段为空、PNG 头被截断时，配对会列为无法读取。TIFF 的 NoData 支持数值或文本。写出失败仍会立即停止，不改写栅格。要查看[交互叠加图](space/index.html)，运行 `python -m http.server 8000 --bind 127.0.0.1 --directory space` 并访问 `http://127.0.0.1:8000/`。

[下载演示视频 · 40.2 秒 · 1080p · 5.2 MB](https://github.com/llwwx/rasterpair/releases/download/showcase-20261230/rasterpair-demo.mp4) · [双语字幕](https://github.com/llwwx/rasterpair/releases/download/showcase-20261230/rasterpair-demo.vtt) · [实测导出 `rasterpair.json`](https://github.com/llwwx/rasterpair/releases/download/showcase-20261230/rasterpair.json) · [发布页](https://github.com/llwwx/rasterpair/releases/tag/showcase-20261230)

<a href="https://github.com/llwwx/rasterpair/releases/tag/showcase-20261230"><img src="assets/preview.webp" alt="尺寸相同的两幅栅格，能否错开半个像元？" width="100%"></a>

解压仓库后，双击 [assets/watch.html](assets/watch.html) 可按章节播放，也可选取已下载的 MP4 离线观看。

<div align="center">

[为什么需要 rasterpair？](#为什么需要-rasterpair) · [快速上手](#快速上手) · [解读结果](#解读结果) · [输入、输出与退出码](#输入输出与退出码) · [发布前验证](#发布前验证)

</div>

## 为什么需要 rasterpair？

建筑物样例的两个数组都是 `512 × 512`。一份文件用像元角点定位，另一份用像元中心定位。[技术报告](docs/technical_report.md) · [离线演示](space/index.html)

- **网格一致性**：半像元偏移、分辨率漂移、旋转、翻转、CRS 不一致与 NoData 区域。
- **配对完整性**：影像或标签缺失、多对一名称碰撞。
- **划分完整性**：同一归一化名称或相同地理足迹跨越 train / val / test。
- **适合自动化**：离线运行、确定性判定、JSON 报告和训练脚本退出码。

在项目的 512² 合成场景损失研究中，0.5 像元偏移对应约 4.9 个 mIoU 点的评估上限损失、约 4.0 点的训练后损失（不同场景 2.9–4.6 点）；1 像元容差的边界 F1 未识别该偏移。详见[技术报告中的损失研究](docs/technical_report.md#2-静默错位的代价)。

<p align="center">
  <img src="assets/concept.zh-CN.svg" width="960" alt="核对像元在地面上的实际位置">
</p>

## 快速上手

Python 3.9 及以上，直接从本仓库安装：

```bash
git clone https://github.com/llwwx/rasterpair.git
cd rasterpair
python -m pip install .
rasterpair check examples/broken/half_pixel_area_point/building_img.tif examples/broken/half_pixel_area_point/building_label.tif
```

这是一个有意设置的故障样例。两份栅格的原始 tiepoint 相同，仅像元锚点语义不同。实际输出：

```text
FAIL     building_img.tif  building_label.tif  -0.500,-0.500  0.500  0.996     DRIFT
  [FAIL] DRIFT: max corner drift 0.500 px (origin offset (-0.500, -0.500) px, anchor area/point)
```

退出码为 `1`（检出故障），不是安装失败。想验证正常样例：

```bash
rasterpair check examples/healthy/building_area/building_img.tif examples/healthy/building_area/building_label.tif
```

<p align="center">
  <img src="assets/demo.zh-CN.svg" width="960" alt="examples/broken/half_pixel_area_point">
</p>

图中短命令在 `examples/broken/half_pixel_area_point/` 目录运行。

## 解读结果

有效区域 IoU 接近 1，仍可能存在系统性的边界错位。带符号的偏移量指示方向，最大角点偏移决定是否触发检查。

```python
from pathlib import Path
from rasterpair import audit_pair, open_raster

case = Path("examples/broken/half_pixel_area_point")
img, lbl = [open_raster(str(case / f"building_{role}.tif")) for role in ("img", "label")]
report = audit_pair(img, lbl).to_dict()
assert report["verdict"] == "FAIL"
assert report["metrics"]["drift_max_px"] == 0.5
```

安装后可将这条命令加入 CI，检查示例是否通过。

```bash
rasterpair check examples/healthy/building_area/building_img.tif examples/healthy/building_area/building_label.tif --strict
```

## 输入、输出与退出码

| 项目 | 约束 |
| --- | --- |
| `check IMAGE LABEL` | 先传影像，再传标签。缺少坐标参考系时单独提示。 |
| `batch` | 分别提供 `--images` 与 `--labels` 根目录，检查孤立文件和跨划分匹配。 |
| `--json` / `--svg` | JSON 含角点偏移。叠加图须写入新路径。 |

`0` 通过 · `1` 审计失败，或严格模式下出现警告 · `2` 参数或读写错误。

`metrics` 中的部分字段

```json
{"drift_max_px":0.5,"offset_px":[-0.5,-0.5],"raster_type":["area","point"]}
```

## 用于自己的数据

```bash
# 单对体检与可编辑 SVG 网格叠加图
rasterpair check image.tif label.tif --svg pair.svg

# 递归扫描、配对、检查并输出 JSON
rasterpair batch --images data/images --labels data/labels --strict --json > audit.json

# 读取单个栅格的地理参考
rasterpair info label.tif
```

| 退出码 | 含义 |
|---|---|
| `0` | 无 FAIL；未启用严格模式时允许 WARN |
| `1` | 存在 FAIL（启用 `--strict` 后 WARN 同样触发） |
| `2` | 参数错误、无匹配栅格、输入不可读或导出失败 |

CLI 阈值须满足有限的 `0 <= drift-warn <= drift-fail` 与 `0 <= valid-fail <= valid-warn <= 1`。SVG 导出拒绝覆盖已有文件；批量 `--svg-dir` 保留相对路径及扩展名，例如 `train/tile.tif.svg`，避免不同划分的同名报告相互覆盖。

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

`space/` 使用静态 HTML、CSS 和 JavaScript。在仓库根目录运行 `python -m http.server 8000 --bind 127.0.0.1 --directory space`，访问 `http://127.0.0.1:8000/` 以加载内置样例。文件处理全在本地浏览器完成。拖入 GeoTIFF / World File / ENVI 文件或文件夹，或一键加载自带故障样例；页面在本地完成配对、体检，并在地图坐标下叠加两套网格（边缘、棋盘格、混合三种视图与 ×40 放大镜），每个像元按自身足迹绘制。`space/rasterpair-core.js` 在样例与 Hypothesis 随机栅格上与 Python 引擎逐字段比对（`tests/test_space_js.py`，需 Node）。

## Python API

```python
import rasterpair as rp

img, lbl = rp.open_raster("img.tif"), rp.open_raster("label.tif")
report = rp.audit_pair(img, lbl)  # .verdict, .findings, .metrics
pairing = rp.pair_files(rp.scan("images"), rp.scan("labels"), "images", "labels")
```

## 开发

```bash
pip install -e ".[dev]"
pytest
ruff check .
python benchmarks/run_all.py --skip-damage
```

```
src/rasterpair/   raster.py（格式、仿射变换、流式读取）· audit.py（单对与批量检查）· svg.py · cli.py
examples/         有问题和健康的 GeoTIFF 对照组，演示页也使用这些数据
benchmarks/       损坏样例、语料、消融和性能测试，legacy_v1/ 保留重构前的参考实现
space/            静态交互演示
scripts/          生成样例、图件和文档表格
tests/            Hypothesis 不变量、v1 与 v2 对照、Python 与 JS 对照、命令行与仓库规范
```

## 适用边界

工具只检查已提供的空间元数据、同一网格和可读取的 NoData 信息，不估计图像内容配准，也不执行重投影、重采样或自动修正。CRS 缺失只能报告未验证；它不能替代独立的地理空间数据质量评估。脚印检测针对相同 CRS、尺寸与仿射参数的重复切片，不保证检出所有部分重叠或近似重复。

遇到问题，请在 [GitHub Issues](https://github.com/llwwx/rasterpair/issues) 提供最小复现（文件格式、栅格元数据、命令、退出码；不要公开私密数据）。新增检查项应满足 [AGENTS.md](AGENTS.md) 中的消融和不变量要求。

## 发布前验证

<img src="assets/badges.zh-CN.svg" alt="rasterpair 0.2.1 · Python · 标准库 · Ruff">

在独立环境中，从干净的仓库根目录运行。完整平台组合见 [CI 配置](.github/workflows/ci.yml)。

浏览器逻辑一致性测试还需要 Node.js。

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## 许可

[MIT License](LICENSE)。
