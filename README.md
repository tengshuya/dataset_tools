# Dataset Tools

用于 LabelMe 和 YOLO 数据集的标注统计、质量检查、格式转换与数据划分。支持目标检测、实例分割，以及 RGB 和 RGBD 数据集。

## 1. 安装

进入工程根目录（Python 3.9 或更新版本）。

```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 数据组织

```text
dataset_tools/
├── src/
│   ├── prepare_dataset.py
│   ├── dataset_stats.py
│   ├── check_dataset.py
│   ├── labelme_to_yolo.py
│   ├── split_dataset.py
│   └── annotations.py
├── configs/
│   ├── classes.yaml
│   └── split_dataset.yaml
└── data/
    └── raw_data/
        ├── images/   # RGB 图和同名 LabelMe JSON
        ├── depth/    # 同名深度 NPY、PNG 或 TIFF（RGB 项目可省略）
        └── labels_seg/  # 转换后生成的 TXT
```

文件通过不带扩展名的相对路径配对，也支持多级子目录。同名 RGB、深度、标注应属于同一帧。RGBD 的图像宽高应一致。

## 3. 使用方法

### 一键处理（推荐）

修改 `configs/classes.yaml` 和对应模态配置。执行：

```zsh
python3 src/prepare_dataset.py --config configs/rgb.yaml
python3 src/prepare_dataset.py --config configs/depth.yaml
python3 src/prepare_dataset.py --config configs/rgbd.yaml
```

自动统计、检查 JSON、转换 TXT、检查 TXT、划分数据集。通过 `mode` 选择 rgb、depth 或 rgbd，`annotations` 指定独立 JSON 目录。深度模式仅输出 depth 和 labels，复用 RGB 标注时需提前完成像素对齐。任务使用 `task: detect` 或 `task: segment`。中间 TXT 临时保存，最终标注随数据集输出。发生错误时停止，可修复后重试。输出目录须尚不存在。独立划分时仍使用配置中的 `labels`。

### 分步处理

在检查发现错误后，修正文件再继续。

```zsh
RAW="$PWD/data/raw_data"
CLS="$PWD/configs/classes.yaml"
TASK=segment     # 实例分割；目标检测设置为 detect

# 1. 统计 LabelMe 标注
python3 src/dataset_stats.py "$RAW/images" --classes "$CLS"

# 2. 检查 LabelMe JSON
python3 src/check_dataset.py --format labelme --task "$TASK" \
  --labels "$RAW/images" --images "$RAW/images" \
  --depth "$RAW/depth" --classes "$CLS"

# 3. 转换成 YOLO TXT
python3 src/labelme_to_yolo.py --task "$TASK" --classes "$CLS" \
  --input "$RAW/images" --output "$RAW/labels_seg"

# 4. 检查 YOLO TXT
python3 src/check_dataset.py --format yolo --task "$TASK" \
  --labels "$RAW/labels_seg" --images "$RAW/images" \
  --depth "$RAW/depth" --classes "$CLS"

# 5. 修改划分配置后执行
python3 src/split_dataset.py --config configs/split_dataset.yaml
```

- 纯 RGB 数据省略第 2、4 步的 `--depth` 参数，在划分配置中设置 `depth: null`。
- `TASK=detect` 时，推荐把第 3、4 步及划分配置中的 `labels_seg` 改为 `labels_det`。
- 使用现有绝对路径时，修改上面的 `RAW` 和划分 YAML 中的 `data_root`。转换和划分要求输出目录尚不存在。

### 其他常用命令

```zsh
# 统计 YOLO 标注并导出 CSV
python3 src/dataset_stats.py "$RAW/labels_seg" --format yolo \
  --task "$TASK" --classes "$CLS" --csv "$RAW/stats.csv"
```

## 4. 文件功能

| 文件 | 功能 |
| --- | --- |
| `dataset_stats.py` | 统计图片记录数、空标注数、各类别标注数、出现图片数与占比，可导出 CSV。LabelMe 按 shape 计数，YOLO 按实例行计数。 |
| `check_dataset.py` | 检查类别、标注类型、坐标、面积、重复标注、图像可读性、配对及尺寸。传入类别配置可核对未知类别。发现错误时退出码为 1。 |
| `labelme_to_yolo.py` | 转换 LabelMe JSON。检测模式接受矩形与多边形，输出归一化外接矩形（类别 ID、中心 x/y、宽高）。实例分割模式接受多边形，输出归一化顶点。 |
| `split_dataset.py` | 按随机种子进行样本级划分，同步复制 RGB、深度及 TXT；支持自定义输出目录和命名。 |
| `annotations.py` | 共用的类别映射、标注解析、几何校验和文件配对逻辑。供上述脚本调用。 |

### 标注处理规则

- 类别 ID 从 0 开始连续编号。通过 `classes.yaml` 设置别名及是否去除实例编号后缀。
- 检测模式把同类别且同一 `group_id` 的标注合并为一个外接检测框。
- 分割模式如果同类别且同一 `group_id` 有多个轮廓则报错，避免错误地生成多个实例。
- 无目标的 LabelMe JSON（`shapes: []`）生成空 TXT，作为背景样本保留。
- 深度图仅用于检查和同步划分，按原文件复制并保留深度单位。
- 检查程序执行格式及基础几何检查。标注与物体轮廓的实际贴合程度需结合原图核对。

## 5. 划分配置

修改 `configs/split_dataset.yaml`。

| 参数 | 作用 |
| --- | --- |
| `data_root` | 原始数据根目录。相对路径以 YAML 所在目录为基准。 |
| `images`、`depth`、`labels` | 输入目录，相对 `data_root` 或使用绝对路径。 |
| `ratio` | 训练集、验证集、测试集的比例，例如 `[8, 1, 1]`。 |
| `seed` | 随机种子，相同样本与配置可复现划分。 |
| `output` | 输出根目录。相对路径以 YAML 所在目录为基准。 |
| `images_dir`、`depth_dir`、`labels_dir` | 输出各模态目录名称。默认 YOLO 标注目录为 `labels`。 |
| `filename_template` | `null` 保留原名；`d405_{stem}` 添加前缀；`d405_{split}_{index:06d}` 按集合和六位序号命名。序号从 1 开始，原相对子目录保留。 |

示例配置的输出目录为 `data/dataset/rgbd_yolo_seg/`。

```text
rgbd_yolo_seg/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── depth/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

此处按单帧样本随机划分。来自同一段连续录制的相邻帧可能分属不同集合。如果需要按录制批次评估泛化能力，应先保证测试批次独立。
