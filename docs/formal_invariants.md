# 隐式不变量：形式化证明、反例与属性测试

记号：栅格像元坐标 `p = (i, j)`（列、行），以像元左上角为整数格点。地理参考是仿射 `G(p) = L p + t`，`L ∈ ℝ²ˣ²` 可逆。`H = T(−½, −½)` 表示像元空间平移。影像 `A`、标签 `B`，标签像元→影像像元映射 `M = A⁻¹ ∘ B = (L_M, t_M)`。漂移场 `d(p) = M(p) − p`，最大漂移

`Δmax = max( max_{c ∈ C(B)} ‖M(c) − c‖∞ , max_{c ∈ C(A)} ‖M⁻¹(c) − c‖∞ )`，其中 `C(·)` 为网格四角。

每条不变量后注明强制它的测试。

## I1 编码不变性：规范仿射与有效掩膜不随序列化方式改变

**命题。** 同一网格无论写成 Classic TIFF 或 BigTIFF、`II` 或 `MM`、条带或瓦片、无压缩或 Deflate（含水平预测），以及 `ModelPixelScale+Tiepoint`（Area）、中心 tiepoint（Point）、`ModelTransformation`、缺省 RasterType、World File、ENVI `map info` 中任意一种地理编码，`open_raster` 得到的规范仿射相同（相对误差 ≤ 1e-12），`valid_spans` 完全相同。

**证明。** 字节序与 Classic/BigTIFF 只改变 IEEE-754 双精度与整数的封装方式，`struct` 解包是逐位精确的逆运算，因此标签值逐位相同。地理编码的语义映射为：Area tiepoint 与 ENVI（文件坐标 (1,1) 为首像元左上角）直接给出角点锚定仿射 `G`；Point tiepoint、`ModelTransformation`+Point 与 World File 给出中心锚定 `R`，满足 `R = G ∘ T(½, ½)`，归一化 `N = R ∘ H = G ∘ T(½,½) ∘ T(−½,−½) = G`。浮点上 `R` 的平移分量由写入方计算 `c + ½a + ½b` 再由读取方减回，误差至多为坐标量级的 1 ulp，故相对误差 ≤ 1e-12。压缩与预测是无损变换，解码逐样本还原原值；NoData 判定只依赖样本数值（见 I7），因此 `valid_spans` 逐行相同。∎

**测试：** `tests/test_invariants.py::test_i1_encoding_invariance`（7 种地理编码 × 随机字节序/BigTIFF/瓦片/压缩/IFD 位置 × 随机 u8/u16/i16/f32 数据与 NoData 黑边）。

## I2 PixelIsPoint 与 PixelIsArea 的精确半像元等价

**命题。** 若两个文件的 tiepoint 与像元尺寸数值完全相同，仅 `GTRasterTypeGeoKey` 一为 Area、一为 Point，则 `M = H`，原点偏移恰为 `(−½, −½)`，且对任意网格尺寸 `Δmax = ½`。

**证明。** 两者原始仿射同为 `G`，规范仿射分别为 `G` 与 `G ∘ H`。`M = G⁻¹ ∘ G ∘ H = H`。`H` 是纯平移，漂移场为常向量 `(−½, −½)`，`‖·‖∞ = ½`，与网格尺寸无关；`M⁻¹ = T(½, ½)` 同理。∎

**数值备注（属性测试给出的反例）。** 命题在实数上精确成立；浮点实现经地图坐标复合 `A⁻¹∘B`，平移分量存在抵消误差，上界约为 `ε·|t|/像元尺寸`。最小反例：网格 `(0.3, 0, 100000, 0, −0.3, 4800763)`、`W = H = 1`，算得偏移 −0.5000000019 px。误差 4×10⁻⁹ px 比 WARN 阈值小七个数量级，不影响任何判定；测试按该上界设定容差。

**测试：** `test_i2_half_pixel_equivalence`（随机网格、宽高 1–4000）；`test_equivalence.py::test_reg_half_pixel_bug_detected`。

## I3 角色互换对称性

**命题。** 交换影像与标签：(a) `Δmax` 不变；(b) 新原点偏移 `t' = −L_M⁻¹ t_M`；(c) 共同有效区面积不变。

**证明。** 交换后映射为 `M' = B⁻¹ ∘ A = M⁻¹`。(a) `Δmax` 的定义同时取 `M` 在 `C(B)` 上与 `M⁻¹` 在 `C(A)` 上的最大值，交换后两项互换，最大值不变。(b) `M⁻¹(p) = L_M⁻¹ p − L_M⁻¹ t_M`，平移分量即 `t'`。(c) 有效区 `V_A`、`V_B` 是地图平面上的点集，`|V_A ∩ V_B|` 关于交换对称；实现把 `V_A` 的行块映入 `B` 的像元空间、与轴对齐的行块逐一裁剪并乘 `|det L_B|`，交换后在 `A` 的像元空间做同样运算——两者都是同一多边形族面积的精确计算，只差浮点舍入。∎

**反例（定义层面）。** 只取标签网格角点的单侧漂移不具备 (a)：`A` 为 100 × 100、`B` 为 300 × 300、分辨率比 1.01 时，单侧漂移在交换前后相差 2 px 以上。这就是 `Δmax` 取两套网格角点的原因。测试 `test_counterexample_single_sided_drift_is_not_swap_symmetric`。

**测试：** `test_i3_role_swap_symmetry`（随机旋转/切变/翻转/尺度/平移、随机行区间有效区）。

## I4 全域最大漂移必在网格角点

**命题。** 对网格 `[0, W] × [0, H]` 内任意点 `p`，`‖d(p)‖∞ ≤ max_{c ∈ C} ‖d(c)‖∞`。

**证明。** `d(p) = (L_M − I) p + t_M` 是仿射映射，范数是凸函数，凸函数与仿射映射的复合是凸函数；凸函数在凸多面体上的最大值在顶点处取得，矩形的顶点就是四个角。∎

这条命题让“四角检查”对平移、尺度、旋转、切变、翻转同时完备，也解释了消融中“中心点漂移”（旋转与翻转的不动点）和“原点+分辨率+翻转分解”（绕原点旋转时三项都不变）为什么会漏检。

**测试：** `test_i4_corner_maximum`（随机一般仿射对、随机内点）。

## I5 遍历顺序无关的确定性配对

**命题。** `pair_files(images, labels)` 只依赖两个文件路径**集合**，与列表顺序、文件系统遍历顺序无关。

**证明。** 分组键 `(split_of(path), normalize_stem(name))` 是单个路径的函数；每组成员在输出前排序；组按键排序遍历；碰撞判定只看组内计数；跨划分判定只看键集合。全部输出都是集合的函数。∎

**测试：** `test_i5_order_invariant_pairing`（随机名称、角色词变体、划分目录与打乱顺序）。

## I6 仿射代数

`(G⁻¹ ∘ G)(p) = p`（相对误差 ≤ 1e-7，覆盖 ±30° 旋转、切变与翻转）。**测试：** `test_i6_inverse_round_trip`。

## I7 NoData 按数值相等判定

**命题。** 样本 `v` 为 NoData 当且仅当 `v == nodata`（`nodata` 为 NaN 时当且仅当 `v` 为 NaN）；`nodata` 不能被该数据类型精确表示时没有任何样本是 NoData。

**反例（实现层面）。** 流式实现用正则在原始字节上剥离行首尾 NoData，若只用 `nodata` 的单一字节编码，会把 `−0.0` 判为有效（`−0.0 == 0.0` 而字节不同），NaN 也有大量不同位模式。实现因此为 0 生成 `+0.0` 与 `−0.0` 两种编码，NaN 走数值扫描，不可表示值（如 u8 上的 −1、3.5，f32 上的 1e39）返回空模式。

**测试：** `test_i7_negative_zero_is_nodata`（两种字节序）、`test_i7_nan_nodata`、`test_i7_unrepresentable_nodata_marks_nothing`。

## I8 多波段有效性取“任一波段有效”

**命题。** 像元无效当且仅当所有波段都等于 NoData；每行首个有效列等于各波段首个有效列的最小值，末个有效列等于各波段末个有效列的最大值；像元交错与平面存储结果一致。

**证明。** 行内有效集合是各波段有效集合的并；并集的最小元与最大元分别是各集合最小元的最小值与最大元的最大值。∎

**测试：** `test_i8_all_band_semantics`（与 numpy 逐像元真值比对）。

## I9 元数据读取量与像元数据量无关

**命题。** `open_raster` 读取的字节数只取决于头部、IFD 条目数与元数据标签数组长度，与像元数据大小无关。

**证明。** 读取序列为：8 或 16 字节文件头、IFD 条目块、`META_TAGS` 中出现的标签值；条带/瓦片偏移数组延迟到解码像元时才读。这些量都不含像元载荷。∎

**测试：** `test_contracts.py::test_header_reads_are_bounded`（3.6 GB Classic TIFF 与 10 GB BigTIFF 稀疏文件，读取量 ≤ 64 KiB）。实测 201 MB 文件只读 294–428 字节。

## I10 叠加图不重采样契约

**命题。** SVG 中每个 `data-grid` 元素的每个顶点，经所在组 `data-view` 的逆显示变换与所属栅格的逆仿射映射后，落在整数格点上（容差 0.02 px，而任何重采样或半像元误差至少为 0.5 px）；文档中不出现 `<image>`、滤镜或图案填充。

**证明。** 渲染器只输出三类顶点：网格足迹角点 `G(0,0)…G(W,H)`、行有效区间端点 `G(first, r)`、`G(last+1, r)`，以及像元边界上的边缘线段端点 `G(i, j)`，全部是整数格点的像；显示变换是均匀缩放加平移，逆变换精确；SVG 数值保留三位小数，引入误差 ≤ 5e-4 显示单位。∎

**测试：** `test_svg_overlay_contract_on_examples`、`test_svg_contract_rotated_grid`。

## 等价验证

- **重构前后：** `tests/test_equivalence.py` 用 Hypothesis 随机生成栅格与配对（7 种编码、随机布局、随机一般仿射、随机投影带），逐字段比对冻结的 v1（`benchmarks/legacy_v1`）与流式 v2 的解析结果、有效区间与完整体检报告；`benchmarks/run_all.py` 在 236 对语料的全部消融变体上断言两引擎结果逐项相同。
- **Python 与浏览器：** `tests/test_space_js.py` 在 Node 中运行 `space/rasterpair-core.js`，对全部样例文件、样例配对、批量配对以及 Hypothesis 随机栅格与随机配对逐字段比对。

## 构建过程中被属性测试击穿的实现

| 发现方式 | 缺陷 | 处理 |
|---|---|---|
| I1 属性测试 | 开发侧写入器把整数类型的非整数 NoData（3.5）截断成 "3"，与 ENVI 的 3.5 不一致 | 写入器保留原值；回归测试 `test_reg_nodata_writer_keeps_fraction` |
| I2 属性测试 | 经地图坐标复合仿射时的浮点抵消，UTM 北向 4.8×10⁶ m、0.3 m 像元下偏移误差 1.9×10⁻⁹ px | 推导误差上界并据此设容差；量级远低于阈值，实现不变 |
| I3 定义检验 | 单侧角点漂移在角色互换下不对称 | `Δmax` 取两套网格角点；反例测试固定 |
| I7 推导 | 字节级 NoData 剥离对 `−0.0` 与 NaN 失效 | 多编码模式 + NaN 数值扫描 |
| 消融 | `RTYPE` 规则误报全部补偿过的 Point 标签 | 删除规则，由 M1 归一化取代；`test_reg_rtype_false_positive_removed` |
| 语料自检 | 生成器把“半像元缺陷”的 tiepoint 写成了中心坐标，缺陷被意外补偿 | 修正生成器；`test_reg_half_pixel_bug_detected` |

另有两条回归测试固定了流式实现最容易出错的边界：有符号样本的差分预测回绕（`test_reg_signed_predictor_wrap`）与非整块瓦片的行裁剪（`test_reg_tile_edge_padding`）。
