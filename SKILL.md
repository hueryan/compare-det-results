---
name: compare-det-results
description: 对比任意 2~N 个 2D 目标检测模型（不限于 YOLO，支持 RT-DETR、D-FINE、DEIM、DINO、MMDetection、Detectron2 等），自动按漏检修复/误检消除/错检纠正/小目标分类挑图，用“正常检测框 + 差异红框/编号高亮”双层论文画法直接导出 SCI 期刊投稿级定性对比大图（矢量 PDF、500 DPI PNG/TIFF、LaTeX 图注与多模型指标表）。Use when comparing multiple 2D object detectors and generating publication-ready qualitative comparison figures for papers or ablation studies.
---

# 检测模型论文级定性对比出图（compare-det-results）

面向消融实验与多模型对比实验：一次输入 `Ours` 与任意多个基线/SOTA 模型，自动输出全模型统计表，按**漏检修复 / 误检消除 / 错检纠正 / 密集小目标 / 综合全胜**自动挑出代表场景，并用 **SCI 期刊级排版**直接拼出可投稿的高清定性对比大图（矢量 PDF + 500 DPI PNG/TIFF + LaTeX 图注）。

## 适用范围与支持框架

**不限于 YOLO**，适用于所有 **2D 水平边界框（HBB）** 目标检测模型，且支持**同一条命令里混用权重与 txt 文件夹**：

- **Ultralytics 权重（`.pt`）**：YOLO 系列、YOLO-Master、Ultralytics 版 RT-DETR（可附加 `@yolo` / `@rtdetr` 指定加载器）。
- **预测 `.txt` 文件夹（框架无关）**：官方 RT-DETR、D-FINE、DEIM、DINO、RF-DETR、MMDetection、Detectron2 或自研模型，**无需安装 `ultralytics`**。每张图同名 `.txt`，每行 `cls cx cy w h conf`（归一化坐标）。若为 COCO JSON / VOC XML，先轻量转换为 `.txt` 再运行。

> 当前限制：仅支持标准 2D 水平框（HBB），暂不直接支持旋转框（OBB）与实例分割（Mask）。

## 三套内置 SCI 论文排版模版（`--template`）

- **`model-rows`（默认，对标 AIIA / COMPAG 多模型网格）**：行 = 模型（左侧加粗 Times New Roman 模型名），列 = 差异场景（底部居中 `(a) Missed detection`、`(b) False positive`...），适合 3~8 个模型 × 3~4 个场景；可配 `--zoom-inset` 加角落虚线局部放大。
- **`ablation-strip`（对标 COMPAG Fig. 10 消融放大条）**：上排并列各模型原图（带虚线 ROI 与差异红框），下排紧贴**全宽高清局部放大条**并用两条虚线斜连，底部 `(a) Baseline`、`(b) ...`、`(c) Ours`，零遮挡原图（即使主模版选其他，工具也会顺带为 Top-1 场景自动生成 `ablation_zoom_strip.pdf`）。
- **`scene-rows`（经典 CVPR / IEEE 横排网格）**：列 = 模型，行 = 场景，横向对比。

## 双层论文画法（告别工程 Debug 红绿蓝全涂色）

- **底层（真实检测结果）**：每个模型如实画自己的预测框（默认清爽蓝色 `--det-color blue`，也支持 `green` / `teal` / 避开红色的多类学术配色 `by-class`），文字采用**无底色描边浮字**（`--label-style outline`），不遮挡密集目标。
- **顶层（差异高亮标注层）**：自动找出 `Ours` 胜过基线的漏检（FN）、误检（FP）、错检（Misclassification）区域，在各模型子图的**同一位置**同步用醒目高亮标出：
  - `--callout-style red`（默认）：统一用带白边描边的**醒目红框**标出所有差异；
  - `--callout-style typed`：按错因分色（红虚线=漏检、橙虚线=误检、紫虚线=错检）；
  - `--callout-style circle`：红色椭圆圈注；
  - `--callout-tag number | arrow | none`：支持在差异框角加编号 `1, 2, 3...`（方便正文引用）或 `Missed`/`FP` 箭标。

## 脚本结构

代码位于同目录 `scripts/` 下（不内嵌于本文档）：

- `scripts/compare_det.py`：CLI 主入口
- `scripts/det_compare/io_utils.py`：多模型解析（`--ours` / `--baselines` 及旧版两模型兼容）、数据集与预测加载
- `scripts/det_compare/matching.py`：IoU、贪心匹配、错检（Misclassification）检测、跨模型同步差异框聚类（`CalloutBox`）
- `scripts/det_compare/picker.py`：按漏检/误检/错检/小目标/综合/退化自动分类排序与多样性场景挑选
- `scripts/det_compare/viz.py`：双层论文渲染器、无底色描边浮字、角落画中画与下方零遮挡放大条
- `scripts/det_compare/paper_figure.py`：三套 SCI 论文拼图模版、真矢量 PDF + 500 DPI PNG/TIFF + LaTeX 图注生成器
- `scripts/det_compare/report.py`：多模型 `SUMMARY.md`、`metrics.csv` 与 `metrics_all_models.csv`

依赖：`numpy`、`Pillow`；推荐安装 `matplotlib` 以输出真矢量 PDF（缺失时自动回退 Pillow 高清输出）；直接传 `.pt` 时需要 `ultralytics`。

## 常用参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--ours` | 必填（或用 `--weights-better`） | 你的改进模型，格式 `Name=path`（`.pt` 或 txt 文件夹） |
| `--baselines` | 必填（或用 `--weights-worse`） | 一个或多个对比模型：`Name1=path1 Name2=path2 ...` |
| `--template` | `model-rows` | 论文大图模版：`model-rows` / `scene-rows` / `ablation-strip` |
| `--det-color` | `blue` | 真实检测框颜色：`blue` / `green` / `teal` / `by-class` |
| `--callout-style` | `red` | 差异高亮样式：`red`（统一红框）/ `typed`（按错因分色）/ `circle`（红椭圆） |
| `--callout-tag` | `number` | 差异角标：`number`（圆圈编号 1,2,3）/ `arrow`（Missed/FP 箭头）/ `none` |
| `--ours-callout-color` | `red` | Ours 列同步框颜色：`red`（同色对照）或 `green`（突出改进成功） |
| `--label-style` | `outline` | 检测框文字风格：`outline`（描边浮字）/ `pill`（底色块）/ `none` |
| `--conf-only` / `--no-conf` / `--no-label` | 关 | 只显示置信度（如 `0.85`）/ 隐藏置信度 / 隐藏全部文字 |
| `--zoom-inset` / `--zoom-strip` | 关 | 角落画中画局部放大 / 子图下方零遮挡放大条 |
| `--paper-scenes-count` | `3` | 自动挑选拼进论文大图的代表场景数（设为 `0` 关闭拼图） |
| `--paper-scenes` | 自动挑选 | 手动指定论文大图场景，如 `Missed=img1.jpg,FP=img2.jpg` |
| `--export-formats` / `--dpi` | `png,pdf,tif` / `500` | 论文大图导出格式与分辨率（500 DPI 满足 Elsevier 图文混合标准） |
| `--rank` | `overall,missed,fp,miscls,small` | 按差异类别归档的样例目录 |
| `--include-worse` | 关 | 额外输出退化样例到 `by_regression/` |
| `--style` / `--keep-debug` | `paper` / 关 | 切回 `debug` 调试配色或同时保留调试图 |

## 工作流程

1. **确认输入与先小规模试跑**：用 `uv run` 加 `--limit 20 --topk 5` 试跑确认路径与类别无误。
2. **全量运行并生成论文大图**（PowerShell 反引号 `` ` `` 换行；Linux/macOS 换为 `\`）：

   ```powershell
   # 示例 1：多模型 SOTA/消融对比（权重 + txt 可混用），直接出矢量 PDF + 500 DPI TIFF + LaTeX
   uv run <skill_dir>/scripts/compare_det.py --data data/dataset.yaml --split test `
       --ours Ours=runs/ours/best.pt `
       --baselines YOLOv8=runs/yolov8/best.pt RT-DETR=runs/rtdetr/best.pt D-FINE=preds/dfine `
       --template model-rows --det-color blue --callout-style red --callout-tag number `
       --zoom-inset --include-worse

   # 示例 2：消融实验单图下方零遮挡放大条（COMPAG Fig.10 风格），纯 txt 免装 ultralytics
   uv run --with numpy --with pillow --with matplotlib <skill_dir>/scripts/compare_det.py `
       --images data/test/images --labels data/test/labels --names strawberry `
       --ours Ours=preds/ours `
       --baselines Baseline=preds/base "+ModuleA=preds/modA" "+ModuleA+B=preds/modAB" `
       --template ablation-strip --det-color blue --callout-style red --conf-only
   ```

3. **看表看图并精调**：
   - 先读 `SUMMARY.md`（核对多模型总表、按尺度/按类别 F1 表、自动入选论文大图的场景列表）；
   - 打开 `paper_figures/qualitative_comparison.png` 和 `paper_figures/ablation_zoom_strip.png` 检查排版与红框高亮；
   - 如需换图，从 `by_missed/`、`by_fp/`、`by_miscls/`、`by_small/` 里挑中心仪文件名，传入 `--paper-scenes "Missed=a.jpg,FP=b.jpg,Small=c.jpg"` 几秒重新出最终稿！

## 汇报规则

1. **结论先行**：第一句给出 `Ours` 相比各基线的整体 F1/Precision/Recall 优势及最突出改进类型（漏检/误检/错检/小目标）。
2. **数字严谨溯源**：所有指标来自 `SUMMARY.md` / `metrics_all_models.csv` / `stats.txt`，不编造不估算，同时如实说明退化样例比例。
3. **看图再评价**：打开生成的 `paper_figures/qualitative_comparison.png`（及代表样例）确认视觉清晰、无严重遮挡后再向用户推荐，并给出 `paper_figures/figure_latex.tex` 中的图注参考。
