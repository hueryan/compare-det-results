# compare-det-results：检测模型改进效果可视化

把"改进模型比基线好"变成一眼能看懂的对比图。这个工具在同一个测试集上逐张图对比**任意两个 2D 目标检测模型**，按提升幅度（或退化幅度）排序，输出按类别与按目标尺度的定量对比表，并生成「GT｜改进模型｜基线」三联图及小目标局部放大图。

可以作为 AI Agent skill 使用，也可以直接作为命令行工具运行。

## 支持的模型与框架（不限于 YOLO）

| 接入方式 | 适用框架 | 说明 |
|----------|----------|------|
| `--weights-better` / `--weights-worse` | Ultralytics 体系（YOLO 系列、YOLO-Master、Ultralytics 版 RT-DETR） | 脚本直接调用 `ultralytics` 完成推理和对比 |
| `--pred-better` / `--pred-worse` | **任意 2D 目标检测框架**（D-FINE、DEIM、官方 RT-DETR、DINO、RF-DETR、MMDetection、Detectron2、自研模型等） | 框架无关、**无需安装 `ultralytics`**；只需提供每张图同名的归一化 `.txt`（GT：`cls cx cy w h`，预测：`cls cx cy w h conf`） |

> 注：若原框架使用 COCO JSON / VOC XML，先导出或转换为上述 `.txt` 格式即可使用。当前仅支持 2D 水平边界框（HBB），暂不支持旋转框（OBB）或实例分割（Mask）。

## 依赖

| 组件 | 用途 | 是否必须 |
|------|------|----------|
| numpy、Pillow | 匹配计算、画图、局部放大 | 必须 |
| ultralytics | 直接用 `.pt` 权重推理（YOLO / RT-DETR） | 用权重时需要 |
| pyyaml | 读取 `data.yaml` | 用 `--data` 时需要（装了 ultralytics 就有） |

```powershell
uv pip install numpy pillow          # 最小依赖（安装到当前环境）
uv pip install ultralytics           # 用权重直接推理时再装
```

> 若只对比已导出的预测 txt，也可以免安装直接用 `uv run --with numpy --with pillow scripts/compare_det.py ...` 运行。

## 快速开始

```powershell
# 1. 试跑：只用 20 张图，每种排序输出 5 张
uv run scripts/compare_det.py --data data/visdrone.yaml --split test `
    --weights-better runs/train/ours/weights/best.pt `
    --weights-worse  runs/train/baseline/weights/best.pt `
    --name-better Ours --name-worse Baseline --limit 20 --topk 5

# 2. 全量运行（加上局部放大 + 退化样例 + 隐藏置信度防遮挡）
uv run scripts/compare_det.py --data data/visdrone.yaml --split test `
    --weights-better runs/train/ours/weights/best.pt `
    --weights-worse  runs/train/baseline/weights/best.pt `
    --name-better Ours --name-worse Baseline `
    --diff-mode keep-tp --zoom-inset --no-conf --include-worse
```

> 上面是 PowerShell（`pwsh`）的换行写法（反引号 `` ` ``）。在 Linux / macOS（`bash` / `zsh`）中请换成 `\`，在 Windows CMD 中请换成 `^`。

其他框架（DETR、D-FINE、DEIM、mmdet 等）：先把预测导出成每张图一个 txt，每行写 `cls cx cy w h conf`（归一化坐标），文件名与图片同名，然后运行：

```powershell
uv run --with numpy --with pillow scripts/compare_det.py `
    --images data/test/images --labels data/test/labels `
    --pred-better preds/ours --pred-worse preds/baseline --names car,van,truck
```

## 常用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--conf` | `0.25` | 置信度阈值 |
| `--iou` | `0.5` | 判定 TP 的 IoU 阈值；小目标可试 `0.3` |
| `--model-better-type` / `--model-worse-type` | `auto` | Ultralytics 模型类型：`auto` / `yolo` / `rtdetr` |
| `--topk` | `50` | 每种排序输出多少张 |
| `--rank` | `f1,recall,precision` | 生成哪几种排序（支持 `regression`） |
| `--include-worse` | 关 | 额外输出退化最严重的图到 `by_regression/` |
| `--diff-mode` | `keep-tp` | 差异图模式：`keep-tp`（保留共同 TP 作视觉参考）或 `only-diff`（仅画差异框） |
| `--zoom-inset` | 关 | 自动框选改进/退化最密集区域，生成高清局部放大插图 |
| `--scale` | `all` | 按 COCO 面积尺度筛选：`all` / `small` / `medium` / `large` |
| `--classes` | 全部 | 只对比指定类别（支持类别 ID 或类别名，逗号分隔） |
| `--no-label` / `--no-conf` / `--no-bars` | 关 | 隐藏框文字标签 / 隐藏置信度 / 隐藏标题栏与图例白边 |
| `--class-agnostic` | 关 | 匹配时忽略类别 |
| `--max-side` | `1280` | 输出单图长边上限（`0` 表示保持原图尺寸） |
| `--limit` | `0`（全部） | 只用前 N 张，试跑用 |
| `--device` | 自动 | 例如 `0` 或 `cpu` |

完整参数用 `uv run scripts/compare_det.py -h` 查看。

## 输出

```
runs/compare_det_results/<better>-vs-<worse>-<时间戳>/
├── SUMMARY.md       总体 + 按尺度（Small/Medium/Large）+ 按类别的 P/R/F1 对比，以及每种排序的前 10 张
├── metrics.csv      每张图的详细指标和差值
├── run.log          运行命令和参数
└── by_f1/ by_recall/ by_precision/ [by_regression/]/0001/ …
    ├── side_by_side.jpg               GT ｜ 改进 ｜ 基线（全部框）
    ├── side_by_side_improvements.jpg  差异聚焦三联图（by_regression 下为 side_by_side_regressions.jpg）
    ├── ground_truth.jpg、model_better.jpg、model_worse.jpg
    ├── model_better.txt、model_worse.txt  该图的 YOLO 格式预测框（便于二次画图复用）
    ├── stats.txt                      单图详细 TP/FP/FN/P/R/F1 与差值
    └── source.txt                     原图路径、尺寸与核心差值
```

配色：GT 黄色；TP 绿色；漏检（FN）红色虚线；误检（FP）蓝色；局部放大框青色。

## 注意

- 统计的是固定阈值下的 TP/FP/FN，**不是 mAP**。论文里的 mAP 请以正常 val 结果为准，这个工具只用来挑样例图和分析差异。
- 两个模型要用相同的 `--imgsz`、`--conf` 和数据划分。
- 写论文时建议开启 `--include-worse` 同时查看退化样例，客观呈现改进效果与局限。

## 文件结构

```
compare-det-results/
├── SKILL.md                              # Agent skill 说明（直接调用 scripts/compare_det.py）
├── README.md                             
└── scripts/
    ├── compare_det.py                    # CLI 入口与主流程
    └── det_compare/
        ├── __init__.py
        ├── io_utils.py                   # 数据集解析、YOLO txt 读写与模型推理加载
        ├── matching.py                   # IoU、贪心匹配、尺度/类别过滤与差异掩码
        ├── viz.py                        # 绘图、keep-tp/only-diff 差异图与自动局部放大
        └── report.py                     # metrics.csv 与 SUMMARY.md 报告生成
```
