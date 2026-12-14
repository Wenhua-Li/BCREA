# 绘图规范

适用于 `figures/` 中的正文和补充材料数据图。公共实现为 `style.py` 与 `io.py`。

## 内容与布局

- 一图一脚本，每张图回答一个明确问题；面板之间不重复证据。
- 表承载准确数字，图承载结构和趋势。
- IEEE 双栏：单栏图宽 88.9 mm，跨栏图宽 182 mm。设计尺寸应接近最终落版尺寸。
- 正文文字推荐 9–10 pt，最小 8 pt；面板标签 10 pt 加粗。
- 示意图按最终落版尺寸设计：PPT 页面尺寸等于排版尺寸，使 PPT 字号即印刷字号；正文文字 ≥ 8 pt，上下标 ≥ 6 pt。
- 画布导出宽度不得超过最终排版宽度（跨栏 182 mm、单栏 88.9 mm），否则缩放后字号低于下限。
- 能力分量在图件中统一标注 R1–R6（雷达探测范围）与 E1–E6（发射单元交战边界），不用 L1–L6 或 K1–K6；$\Gamma{=}C$ 统一写作 C，不写 12。
- 使用 Times New Roman，缺失时回退 STIXGeneral / DejaVu Serif；数学字体用 STIX。PDF 嵌入 Type 42 字体。
- 示意图同样使用统一色板和字号，箭头线宽 1.0 pt。

## 方法样式

| config `method` | 显示名 | 颜色 | 线型 / 标记 |
|---|---|---|---|
| `nominal_kcea` | Nominal pool | 灰 `#999999` | 实线 / o |
| `pessimistic_resolve` | Pessimistic re-solve | 朱红 `#D55E00` | 实线 / ^ |
| `nsga2` | NSGA-II | 绿 `#009E73` | 实线 / v |
| `sampled_worst_case` | Sampled worst-case | 紫 `#CC79A7` | 实线 / P |
| `bcrea_band` | BCREA (band) | 蓝 `#0072B2` | 实线 / s |
| `bcrea_strict` | BCREA (strict) | 蓝 `#0072B2` | 虚线 / D |

- band 与 strict 用同色系、不同线型；关键区分同时使用颜色和线型/标记。
- 规模色与方法色分开：24/48/100 目标依次用浅蓝、蓝、黑。
- 数据线宽 1.2 pt，强调线 1.8 pt，参考线 0.8 pt；标记 3.5 pt，坐标轴 0.6 pt。
- 去上、右边框，只保留 y 向细网格；图例无框，能直接标注时优先直接标注。
- 可比较面板的绘图区对齐，容差 1.5 pt；面板标签用 `style.panel_tag()`。

## 术语与可见文字

- 名义目标 $f_0$ 为最大化；最坏退化 $\Delta$ 为名义目标损失，越小越好；RC 表示观测实现并切换到集合中最佳方案后的最坏目标值。
- 搜索中写 population，最终保存并扫描的集合写 candidate pool；greedy subset selection 与独立 exact MILP computation 不得合并成同一步。
- NSGA-II 输出写 approximation front 或第一非支配层，不写 true Pareto front。
- 图轴和图注使用 expected destroyed targets、engagement boundary、selected plan、uncertainty realization 和 re-optimization under an observed realization；兼容字段名保持原样。
- scoring set 仅用于搜索评分，公共评估网格用于跨方法比较；full-pool RC、$\mathrm{RC}_5$、$m^*$ 不得混用，$m^*$ 写作 minimum subset size。
- decode budget、nominal FE 与 wall-clock time 分开标注；best-known 不得写成已证 optimal。

## 统计呈现

- 区间定义全篇一致并写进图注，不把 min–max 当作置信区间。
- 样本量及其单位在图注或轴旁写清。
- 配对比较优先展示配对差。
- 对数轴上的零值不得静默改成正数。

## 数据与复现

- 性能图只读 `data/results/20261013_v3*`；Fig.1 和 Fig.3 的 PPT 示意图除外。
- 读原始记录的图脚本调用 `style.require_batch()`，只读处理结果的脚本调用 `style.require_analysis()`；缺失数据时明确报错，不画替代数据。
- 逐 run 元数据以 NPZ 的 `config` 为准，加载时核对方法、目标数和预算。
- 图与表使用同一数据源；表格由 `analysis/make_tables_v3.py` 生成，不手抄数字。
- 抖动或抽样展示使用固定随机种子。
- 从项目根运行：`py -3.11 figures/figX_name.py`，路径一律由 `style.ROOT` 推导。
- `io.py` 与标准库同名，必须通过 `io = style.load_io()` 加载。
- 最终 PDF 写入 `paper/figures/`；PNG 预览和 QA 产物写入 `figures/build/`。后者是缓存，交付前清除。

## 导出与 QA

- 正式图使用矢量 PDF；确需光栅图时，彩色/灰度不低于 300 dpi，黑白线图不低于 600 dpi。
- 改图后运行 `validate_figure.py`、`audit_panel_alignment.py`、`audit_figure_collisions.py` 和 `audit_pdf_text.py`，检查数据、尺寸、字号、对齐和碰撞。
- 多面板图必须检查对齐；全部图检查灰度可辨识性和最终落版效果。
- 图形 QA 脚本只生成缓存，不手工修改正式 PDF。

参考：

- [IEEE 图形尺寸与分辨率](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/)
- [Proceedings of the IEEE 字体建议](https://proceedingsoftheieee.ieee.org/resources/guidelines-for-figures-and-tables/)
