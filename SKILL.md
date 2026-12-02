---
name: compare-det-results
description: 对比任意两个 2D 目标检测模型（不限于 YOLO，支持 RT-DETR、D-FINE、DEIM、DINO、MMDetection、Detectron2 等），逐图计算 TP/FP/FN 与 F1，支持按类别/尺度统计、退化样本分析与小目标自动局部放大，生成 GT｜改进｜基线 三联对比图，用于论文可视化。Use when comparing any two 2D object detectors (YOLO, RT-DETR, D-FINE, DEIM, MMDet, etc.) and picking visual examples where the improved model wins (or analyzing regressions).
---

# 检测结果对比可视化（compare-det-results）

让"改进模型比基线好"一眼可见：在同一个验证/测试集上逐图对比**任意两个 2D 目标检测模型**，自动找出改进最明显（或退化最严重）的图片，输出按类别/尺度的统计表，并画出论文可直接使用的三联对比图与局部放大图。

## 适用范围与支持框架

**不限于 YOLO**，适用于所有 **2D 水平边界框（HBB）** 目标检测模型，提供两种接入方式：

- **方式一：直接加载权重推理（`--weights-better` / `--weights-worse`）**
  - 适用于 Ultralytics 体系模型（YOLO 系列、YOLO-Master、Ultralytics 版 RT-DETR 等）。
- **方式二：读取预测 txt 文件夹（`--pred-better` / `--pred-worse`，框架无关）**
  - 适用于**任意检测框架**：官方 RT-DETR、D-FINE、DEIM、DINO、RF-DETR、MMDetection（Faster R-CNN / Cascade R-CNN / RTMDet 等）、Detectron2 或自研框架，**无需安装 `ultralytics`**。
  - 只要将 GT 与预测导出为每张图同名的 YOLO 格式 `.txt`（GT：`cls cx cy w h`；预测：`cls cx cy w h conf`，归一化坐标）即可直接对比。若用户当前是 COCO JSON 或 VOC XML 格式，先写一个轻量转换脚本转成上述 `.txt` 再运行。

> 当前限制：仅支持标准 2D 水平框（HBB），暂不直接支持旋转框（OBB）与实例分割（Mask）。

## 什么时候用

- 用户有一个改进模型和一个基线模型（任意 2D 检测框架均可），想挑出"改进后明显更好"的样例图放进论文、组会 PPT 或回复审稿人。
- 用户想做消融/误差分析：看改进模型在哪些图、哪些类别、哪个目标尺度（小/中/大目标）上变好或变差（漏检减少、误检减少或退化案例）。

## 脚本结构

本 skill 的执行代码位于同目录的 `scripts/` 下：

- `scripts/compare_det.py`：CLI 主入口与流程编排
- `scripts/det_compare/io_utils.py`：数据集解析、YOLO txt 读写、Ultralytics（YOLO/RT-DETR）或 txt 预测加载
- `scripts/det_compare/matching.py`：IoU 计算、贪心一对一匹配、COCO 尺度/类别过滤、差异掩码与分组统计
- `scripts/det_compare/viz.py`：画框、差异图模式（`keep-tp` / `only-diff`）、自动局部放大插图（`--zoom-inset`）与纯净排版输出
- `scripts/det_compare/report.py`：`metrics.csv` 与 `SUMMARY.md`（含总体、按尺度、按类别对比表）生成

依赖：`numpy`、`Pillow`；直接用 `.pt` 权重推理时还需要 `ultralytics`（用 `--data` 时需要 `pyyaml`）。

## 需要向用户确认的输入

缺什么就问什么，能从项目里推断出来的就不要问：

1. **改进模型**和**基线模型**：Ultralytics 权重（`best.pt`），或者其他框架导出的预测 txt 文件夹。
2. **数据集**：Ultralytics 的 `data.yaml`（加 `--split val/test`），或图片文件夹 + YOLO 格式标签文件夹。
3. 可选参数（不确定就用默认值，不要追问）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--conf` | `0.25` | 置信度阈值，低于它的预测不参与对比 |
| `--iou` | `0.5` | 判定 TP 的 IoU 阈值；小目标数据集可试 `0.3` |
| `--model-better-type` / `--model-worse-type` | `auto` | Ultralytics 模型加载类型：`auto` / `yolo` / `rtdetr` |
| `--topk` | `50` | 每种排序输出多少张图 |
| `--rank` | `f1,recall,precision` | 生成哪几种排序（支持 `f1`、`recall`、`precision`、`regression`） |
| `--include-worse` | 关 | 额外输出改进模型退化最严重的图到 `by_regression/` |
| `--diff-mode` | `keep-tp` | 差异图画法：`keep-tp`（保留共同 TP 作参考，推荐放论文）或 `only-diff`（仅画差异框） |
| `--zoom-inset` | 关 | 在差异图上自动框选改进最密集区域并贴角放大 2~3× |
| `--scale` | `all` | 按 COCO 像素面积筛选排序：`all` / `small`（<32²）/ `medium`（32²–96²）/ `large`（≥96²） |
| `--classes` | 全部 | 只对比指定类别（逗号分隔的类别 ID 或类别名，如 `car,van` 或 `0,1`） |
| `--no-label` / `--no-conf` / `--no-bars` | 关 | 密集小目标防遮挡或论文排版开关：隐藏标签 / 隐藏置信度 / 隐藏标题和图例白边 |
| `--class-agnostic` | 关 | 匹配时忽略类别，只看定位 |
| `--max-side` | `1280` | 输出单图长边上限（设为 `0` 保留原图分辨率） |
| `--limit` | `0`（全部） | 只用前 N 张图，试跑用 |

## 工作流程

1. **确认脚本路径与依赖**：通过 `uv run` 调用本 skill 目录下的 `scripts/compare_det.py`（无需复制到目标项目）。运行前确认环境已安装 `numpy`、`Pillow`（以及需要的 `ultralytics`/`pyyaml`）；若仅读取预测 txt，可直接加 `--with numpy --with pillow` 免安装运行。
2. **先小规模试跑**：加 `--limit 20 --topk 5` 跑一遍，确认标签路径、类别名、模型加载都正常，再跑全量。
3. **全量运行**（以下为 PowerShell 反引号 `` ` `` 换行写法；Linux/macOS 请换为 `\`），例如：

   ```powershell
   # 方式一：直接用 Ultralytics 权重推理（推荐加 --include-worse 顺带看退化案例）
   uv run <skill_dir>/scripts/compare_det.py --data data/visdrone.yaml --split test `
       --weights-better runs/train/ours/weights/best.pt `
       --weights-worse  runs/train/baseline/weights/best.pt `
       --name-better Ours --name-worse Baseline --imgsz 640 --device 0 `
       --include-worse

   # 方式二：其他框架（DETR、D-FINE、DEIM、mmdet 等）导出的 YOLO 格式预测 txt
   # 每张图一个 txt，每行 "cls cx cy w h conf"（归一化坐标），文件名与图片同名
   uv run --with numpy --with pillow <skill_dir>/scripts/compare_det.py `
       --images data/test/images --labels data/test/labels `
       --pred-better preds/ours --pred-worse preds/baseline --names car,van,truck

   # 方式三：小目标密集场景（如 VisDrone）论文高清出图：自动局部放大 + 去置信度防遮挡
   uv run <skill_dir>/scripts/compare_det.py --data data/visdrone.yaml --split test `
       --weights-better runs/train/ours/weights/best.pt `
       --weights-worse  runs/train/baseline/weights/best.pt `
       --scale small --iou 0.3 --diff-mode keep-tp --zoom-inset --no-conf
   ```

4. **读结果并汇报**：先读 `SUMMARY.md`（关注总体指标、按尺度表、按类别表），再打开 `by_f1/0001 ~ 0005` 的 `side_by_side.jpg` 和 `side_by_side_improvements.jpg` 看图（如有 `by_regression/` 也看前 1~2 张），向用户说明：
   - 整体 P/R/F1 对比、赢/输/平的图片数，以及在哪个尺度/哪几个类别上提升最明显；
   - 最有代表性的几张图，改进主要来自"漏检找回"（`recovered_gt` 多）还是"误检减少"（`fp_reduction` 多）；
   - 推荐哪几张放进论文（目标清晰、差异明显、不拥挤的优先）。
5. **按需精调重跑**：
   - 想只看纯差异框：加 `--diff-mode only-diff`；
   - 小目标看不清：加 `--zoom-inset` 和 `--no-conf`（或 `--no-label`）；
   - 需要在 LaTeX/Visio 里自己排版标题和图例：加 `--no-bars`；
   - 想分析特定类别或退化原因：加 `--classes` / `--scale` / `--include-worse`。

## 汇报规则

1. **结论先行**：第一句话就说改进模型整体是否更好、好在哪（漏检少还是误检少、小目标/特定类别如何），再展开细节。
2. **每个数字都有出处**：总体、按尺度、按类别的数字来自 `SUMMARY.md`，单张图的数字来自对应文件夹的 `stats.txt`、`source.txt` 或 `metrics.csv`。不要估算或编造数字。
3. **看过图再描述图**：描述某张图的改进之前，先打开它的 `side_by_side_improvements.jpg` 看一眼，只描述图里确实能看到的东西。
4. **信息不足就直说**：比如改进模型赢的图很少，或输的图比赢的多，要明确告诉用户，并结合 `by_regression/` 或 `metrics.csv` 中 `d_f1 < 0` 的图分析原因。
5. **给出可直接用的建议**：推荐 3～5 张适合放进论文的图（写出完整路径），并附一句可用作图注的英文说明。

汇报模板：

```markdown
**结论**：<模型A> 相比 <模型B>，F1 从 x 提升到 y，主要来自 <漏检减少 / 误检减少>（其中 Small 目标 F1 提升 z）。
在 N 张测试图中，改进模型赢 a 张、输 b 张、持平 c 张。

| 模型 | Precision | Recall | F1 |
|------|-----------|--------|----|
| ...  | ...       | ...    | ...|

**关键细分亮点**（摘自 SUMMARY.md 按尺度/按类别表）：
- ...

**推荐放进论文的图**
1. `by_f1/0001/side_by_side_improvements.jpg`：找回 k 个漏检的小目标（如远处车辆）
2. ...

**图注参考**：Qualitative comparison on <dataset>. From left to right: ground truth, ours, baseline. Green: true positives; red dashed: missed objects; blue: false positives.

**需要注意**：<退化样例情况、阈值与 diff-mode 设置等>
```

## 输出结构

```
runs/compare_det_results/<better>-vs-<worse>-<时间戳>/
├── SUMMARY.md        总体 + 按目标尺度 + 按类别的 TP/FP/FN/P/R/F1 对比，以及每种排序的前 10 张
├── metrics.csv       每张图两个模型的指标和差值（d_f1、d_recall、d_precision、fixed_fn、new_fn、d_fp）
├── run.log           完整命令与参数，方便复现
├── by_f1/  by_recall/  by_precision/  [by_regression/]
│   └── 0001/ 0002/ …              按提升幅度（或退化幅度）排序
│       ├── ground_truth.jpg
│       ├── model_better.jpg / model_worse.jpg
│       ├── model_better.txt / model_worse.txt     该图的 YOLO 格式预测框（cls cx cy w h conf）
│       ├── side_by_side.jpg                       GT ｜ 改进模型 ｜ 基线模型（全部框）
│       ├── side_by_side_improvements.jpg          差异聚焦三联图（by_regression 下为 side_by_side_regressions.jpg）
│       ├── stats.txt                              该图两个模型的详细 TP/FP/FN/P/R/F1 与差值
│       └── source.txt                             原图文件名、路径、尺寸和关键差值
```

配色：GT 黄色；TP 绿色；漏检的 GT（FN）红色虚线；误检（FP）蓝色；局部放大框青色。

## 匹配规则与注意事项

- 每张图内按置信度从高到低贪心一对一匹配，IoU ≥ 阈值且类别相同算 TP（`--class-agnostic` 则忽略类别）。
- 启用 `--scale` 时遵循 COCO 尺度归属规则：匹配成功的 TP 归属对应 GT 的尺度，未匹配的 FP 归属预测框自身面积的尺度。
- 只统计置信度 ≥ `--conf` 的预测，这是固定阈值下的计数，**不是 mAP**。论文里的 mAP 仍以正常 val 脚本为准。
- 两个模型必须用同样的 `--imgsz`、`--conf` 和数据划分，否则对比不公平。
- 汇报时同时给出 `SUMMARY.md` 里输/平的图片数量；建议开启 `--include-worse` 一起检查退化样例，保证论文定性分析客观严谨。
