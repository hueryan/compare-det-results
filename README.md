# compare-det-results：多模型目标检测对比与论文级出图工具

把多模型消融/对比实验的定性结果，直接变成 **可放进 SCI / 毕设论文的高清定性对比大图**。

一次输入你的改进模型（`Ours`）和任意多个基线/SOTA 模型，工具会自动完成：
1. **全模型定量汇总**：输出多模型总表、按 COCO 尺度（Small / Medium / Large）和按类别的对比表（`SUMMARY.md`、`metrics_all_models.csv`）；
2. **按差异类型自动挑图**：免人工翻图，自动按**漏检修复（`by_missed`）、误检消除（`by_fp`）、错检纠正（`by_miscls`）、小目标（`by_small`）、综合全胜（`by_overall`）及退化样例（`by_regression`）**分类排序；
3. **论文双层画法（正常检测框 + 差异红框高亮）**：每个模型如实画自己的清爽检测框（如蓝框 + 无遮挡描边浮字），再用醒目**红框/红圈 + 序号或箭标**在各模型同一位置同步标出差异区域；
4. **一键拼成投稿级论文大图**：内置 3 套 SCI 常用版式（`model-rows` / `ablation-strip` / `scene-rows`），直接导出 **真矢量 PDF + 500 DPI PNG / LZW TIFF + 独立美化子图 + LaTeX `figure*` 代码与中英文图注**。

## 支持的模型与框架（不限于 YOLO）

| 接入方式 | 适用框架 | 说明 |
|----------|----------|------|
| `--ours Name=best.pt` / `--baselines Name=best.pt` | Ultralytics 体系（YOLO 系列、YOLO-Master、Ultralytics 版 RT-DETR） | 直接推理对比；可附加 `@yolo` / `@rtdetr` 指定加载器 |
| `--ours Name=pred_dir` / `--baselines Name=pred_dir` | **任意 2D 目标检测框架**（D-FINE、DEIM、官方 RT-DETR、DINO、RF-DETR、MMDetection、Detectron2 等） | 框架无关、**无需安装 `ultralytics`**；每张图同名 `.txt`（GT：`cls cx cy w h`，预测：`cls cx cy w h conf`），支持与 `.pt` 混用 |

> 注：若原框架使用 COCO JSON / VOC XML，先导出或转换为上述 `.txt` 格式即可。当前支持 2D 水平边界框（HBB），暂不支持旋转框（OBB）与实例分割（Mask）。

## 依赖

| 组件 | 用途 | 是否必须 |
|------|------|----------|
| numpy、Pillow | 匹配计算、差异聚类与单图渲染 | 必须 |
| matplotlib | 生成真矢量 PDF 与 500 DPI 拼版论文大图（缺省自动回退 Pillow） | 强烈推荐 |
| ultralytics | 直接加载 `.pt` 权重推理 | 用权重时需要 |
| pyyaml | 读取 `data.yaml` | 用 `--data` 时需要 |

```powershell
uv pip install numpy pillow matplotlib   # 论文出图推荐依赖
uv pip install ultralytics               # 用权重直接推理时再装
```

> 仅对比已导出 `.txt` 时，可直接免安装运行：`uv run --with numpy --with pillow --with matplotlib scripts/compare_det.py ...`

## 快速开始（PowerShell / `pwsh`）

```powershell
# 1. 多模型对比 + 自动挑 3 个差异场景拼成 SCI 论文大图（行=模型、列=场景 + 蓝框检测 + 红框标差异 + 局部放大）
uv run scripts/compare_det.py --data data/dataset.yaml --split test `
    --ours Ours=runs/ours/best.pt `
    --baselines YOLOv8=runs/yolov8/best.pt RT-DETR=runs/rtdetr/best.pt D-FINE=preds/dfine `
    --template model-rows --det-color blue --callout-style red --callout-tag number `
    --zoom-inset --include-worse

# 2. 消融实验零遮挡下方放大条（COMPAG Fig.10 风格，纯预测 txt 文件夹，无需 ultralytics）
uv run --with numpy --with pillow --with matplotlib scripts/compare_det.py `
    --images data/test/images --labels data/test/labels --names strawberry `
    --ours Ours=preds/ours `
    --baselines Baseline=preds/base "+ModuleA=preds/modA" "+ModuleA+B=preds/modAB" `
    --template ablation-strip --det-color blue --callout-style red --conf-only

# 3. 手动指定挑好的场景图重出最终论文大图（按 500 DPI 导出 PNG + 矢量 PDF + TIFF）
uv run scripts/compare_det.py --images data/test/images --labels data/test/labels --names car,van,pedestrian `
    --ours Ours=preds/ours --baselines Baseline=preds/base YOLOv11=preds/v11 `
    --paper-scenes "Missed=img012.jpg,False Positive=img045.jpg,Small=img088.jpg" `
    --template scene-rows --callout-style typed --export-formats png,pdf,tif --dpi 500
```

> 上面使用 PowerShell（`pwsh`）的反引号 `` ` `` 换行；在 Linux/macOS（`bash`/`zsh`）请换为 `\`，在 Windows CMD 请换为 `^`。
> 原两模型参数（`--weights-better` / `--weights-worse` / `--pred-better` / `--pred-worse`）依然完全兼容。

## 常用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--ours` / `--baselines` | 必填 | `Name=path` 格式指定改进模型与 1~N 个对比模型（权重/txt 可混用） |
| `--template` | `model-rows` | 论文大图版式：`model-rows`（行=模型）/ `scene-rows`（列=模型）/ `ablation-strip`（下方零遮挡放大条） |
| `--det-color` | `blue` | 真实检测框配色：`blue` / `green` / `teal` / `by-class`（多类学术配色，避开红色） |
| `--callout-style` | `red` | 差异标注风格：`red`（统一红框）/ `typed`（FN红、FP橙、错检紫）/ `circle`（红椭圆） |
| `--callout-tag` | `number` | 差异角标：`number`（序号圆标 1,2,3）/ `arrow`（Missed/FP 箭标）/ `none` |
| `--ours-callout-color` | `red` | Ours 面板差异同步框颜色：`red`（同色定位对照）或 `green`（突出改进） |
| `--label-style` | `outline` | 检测框文字风格：`outline`（无底色描边浮字）/ `pill`（底色块）/ `none` |
| `--conf-only` / `--no-conf` / `--no-label` | 关 | 仅显示置信度 / 隐藏置信度 / 隐藏全部文字 |
| `--zoom-inset` / `--zoom-strip` | 关 | 角落虚线画中画局部放大 / 子图下方零遮挡放大条 |
| `--paper-scenes-count` / `--paper-scenes` | `3` / 自动 | 自动挑选拼入大图的场景数，或手动指定 `标签=文件名` |
| `--export-formats` / `--dpi` | `png,pdf,tif` / `500` | 论文大图导出格式与分辨率 |
| `--scale` / `--classes` | `all` / 全部 | 按 COCO 面积尺度或指定类别筛选分析 |
| `--include-worse` | 关 | 额外输出退化样例到 `by_regression/` |
| `--style` / `--keep-debug` | `paper` / 关 | 切回 `debug` 调试配色，或在论文模式下同步保留调试图 |

完整参数用 `uv run scripts/compare_det.py -h` 查看。

## 输出目录

```
runs/compare_det_results/<run-name>/
├── SUMMARY.md                      多模型总表 + 按尺度/按类别 F1 表 + 各类差异 Top-10 + 论文大图索引
├── metrics.csv                     Ours vs 主基线逐图指标与差异得分
├── metrics_all_models.csv          全部模型逐图 TP/FP/FN/Miscls/P/R/F1 明细
├── run.log                         完整运行命令与参数
├── paper_figures/                  ★ 可直接放进论文的投稿级成品
│   ├── qualitative_comparison.pdf  真矢量 PDF 论文对比大图
│   ├── qualitative_comparison.png  500 DPI 高清 PNG
│   ├── qualitative_comparison.tif  500 DPI LZW 压缩 TIFF（Elsevier 投稿标准）
│   ├── ablation_zoom_strip.*       Top-1 场景下方零遮挡放大条（COMPAG Fig.10 风格）
│   ├── figure_latex.tex            可直接复制的 LaTeX figure* 代码与中英文图注
│   └── panels/                     每个场景下各模型独立高清美化子图（便于 PPT/Visio 微调）
└── by_overall/ by_missed/ by_fp/ by_miscls/ by_small/ [by_regression/]/0001/ …
    ├── paper_comparison.png        该场景的论文级多模型横排对比图
    ├── ground_truth.png、model_<name>.png、model_<name>.txt
    ├── stats.txt                   全模型单图统计明细
    └── source.txt                  原图路径、尺寸与核心差值
```

## 文件结构

```
compare-det-results/
├── SKILL.md                              # Agent skill 说明（直接调用 scripts/compare_det.py）
├── README.md
└── scripts/
    ├── compare_det.py                    # CLI 主入口与流程编排
    └── det_compare/
        ├── __init__.py
        ├── io_utils.py                   # 多模型解析、数据集与预测加载
        ├── matching.py                   # IoU、匹配、错检识别与跨模型差异框聚类
        ├── picker.py                     # 分场景自动排序与多样性论文选图
        ├── viz.py                        # 双层论文渲染器、描边浮字与局部放大
        ├── paper_figure.py               # 3 套 SCI 论文拼版模版与矢量 PDF/TIFF/LaTeX 导出
        └── report.py                     # 多模型 CSV 与 SUMMARY.md 报告生成
```
