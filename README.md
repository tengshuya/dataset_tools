# Dataset Tools

用于视觉感知数据集的标注统计、质量检查、格式转换和训练/验证/测试集划分。支持 RGB、单深度图（Depth）和 RGBD 数据，适用于目标检测（detect）和实例分割（segment）。

## 1. 安装

在工程根目录执行（Python 3.9+）。

```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 工程结构

```text
dataset_tools/
├── configs/
│   ├── classes.yaml
│   ├── get_rgb_dataset.yaml
│   ├── get_depth_dataset.yaml
│   └── get_rgbd_dataset.yaml
├── src/
│   ├── annotations.py
│   ├── dataset_stats.py
│   ├── check_dataset.py
│   ├── labelme_to_yolo.py
│   ├── split_dataset.py
│   └── prepare_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

| 文件 | 功能 |
| --- | --- |
| prepare_dataset.py | 一键完成统计、检查、转换和划分 |
| dataset_stats.py | 统计标注图片、类别和标签数量，支持 CSV |
| check_dataset.py | 检查 LabelMe/YOLO 格式、几何坐标、重复标注、图像尺寸与配对 |
| labelme_to_yolo.py | 将 LabelMe JSON 转为 YOLO 检测框或分割多边形 TXT |
| split_dataset.py | 按比例同步划分、复制和重命名样本 |
| annotations.py | 共享标注解析、类别映射及数据配对函数，由其他脚本调用 |
| classes.yaml | 类别 ID、名称、别名和实例编号处理 |
| get_rgb_dataset.yaml / get_depth_dataset.yaml / get_rgbd_dataset.yaml | 三种模态独立配置，一键处理及单独划分共用 |

## 3. 数据与配置

例如将数据放在工程的以下目录（也可以配置外部绝对路径）。

```text
data/raw_data/
├── images/
│   ├── frame_001.png
│   └── frame_001.json
└── depth/
    └── frame_001.npy
```

同一帧的图像、深度和标注使用相同的相对文件主名，支持多级子目录。JSON 也可放在独立目录。深度图支持 NPY、PNG、TIFF；复用 RGB 标注时，深度图须提前完成像素对齐。

### 类别配置

修改 `configs/classes.yaml`。

```yaml
names:
  0: rock_bolt
  1: drill_rod
  2: resin_capsule

aliases:
  锚杆: rock_bolt
  钻杆: drill_rod
  锚固剂: resin_capsule

strip_instance_suffix: true  # rock_bolt_01 和 rock_bolt_02 映射为同一类别
```

类别 ID 从 0 连续编号，实例分割中每个实例的多边形单独保存。

### 模态配置

以 `configs/get_rgbd_dataset.yaml` 为例。

```yaml
# 任务设置
mode: rgbd                # rgb / depth / rgbd
task: segment             # detect / segment
classes: classes.yaml

# 输入目录
data_root: ../data/raw_data
images: images            # 单深度模式填 null
depth: depth              # 纯 RGB 模式填 null
annotations: images       # LabelMe JSON 目录
labels: labels_seg        # 已有 TXT 目录，仅单独划分时使用

# 划分
ratio: [8, 1, 1]         # train / val / test
seed: 42

# 输出目录
output: ../data/dataset/rgbd_seg
images_dir: images
depth_dir: depth
labels_dir: labels

# 命名规则
filename_template: null  # 保留原主名
# filename_template: "d405_{stem}"
# filename_template: "d405_{split}_{index:06d}"
```

- `data_root`、`classes`、`output` 的相对路径以 YAML 所在目录为基准。
- `images`、`depth`、`annotations`、`labels` 的相对路径以 `data_root` 为基准。
- 路径均可使用绝对路径。
- `{stem}` 为原主名，`{split}` 为集合名，`{index:06d}` 为从 1 开始的六位序号。配对文件使用相同的新主名。

## 4. 一键使用（推荐）

在工程根目录执行所需模式的命令。省略 --config 时默认使用 configs/get_rgbd_dataset.yaml。

```zsh
# RGB
python3 src/prepare_dataset.py --config configs/get_rgb_dataset.yaml

# 单深度图
python3 src/prepare_dataset.py --config configs/get_depth_dataset.yaml

# RGBD
python3 src/prepare_dataset.py --config configs/get_rgbd_dataset.yaml
```

自动执行：

1. 统计 LabelMe 标注数量。
2. 检查原始 JSON 和对应图像。
3. 将 JSON 转为 YOLO TXT。
4. 检查转换后的 TXT 和图像配对。
5. 划分训练集、验证集和测试集。

一键模式自动使用临时 TXT 目录，最终 TXT 保存至输出数据集，因此原始目录中可以没有 `labels_seg`，配置中的 `labels` 可直接保留。任一步失败即停止，修正错误后可重试。

## 5. 各工具独立使用

以下命令以 RGBD 实例分割为例。先设置路径变量。

```zsh
RAW="$PWD/data/raw_data"
CLS="$PWD/configs/classes.yaml"
TASK=segment
```

目标检测将 `TASK` 改为 `detect`。纯 RGB 检查省略 `--depth`，单深度检查省略 `--images`，标注独立存放时将对应的 JSON 路径改为实际目录。

### 5.1 统计标注

```zsh
# LabelMe
python3 src/dataset_stats.py "$RAW/images" --classes "$CLS"

# YOLO，并导出 CSV
python3 src/dataset_stats.py "$RAW/labels_seg" --format yolo \
  --task "$TASK" --classes "$CLS" --csv "$RAW/stats.csv"
```

LabelMe 按 shape 统计，YOLO 按实例行统计。

### 5.2 检查 LabelMe JSON

```zsh
python3 src/check_dataset.py --format labelme --task "$TASK" \
  --labels "$RAW/images" --images "$RAW/images" \
  --depth "$RAW/depth" --classes "$CLS"
```

### 5.3 转换 YOLO TXT

```zsh
python3 src/labelme_to_yolo.py --task "$TASK" --classes "$CLS" \
  --input "$RAW/images" --output "$RAW/labels_seg"
```

### 5.4 检查 YOLO TXT

```zsh
python3 src/check_dataset.py --format yolo --task "$TASK" \
  --labels "$RAW/labels_seg" --images "$RAW/images" \
  --depth "$RAW/depth" --classes "$CLS"
```

### 5.5 单独划分已有 YOLO 数据集

在相应模态的 YAML 中确认 `labels` 指向已有 TXT 目录，再执行其中一条命令。

```zsh
python3 src/split_dataset.py --config configs/get_rgb_dataset.yaml
python3 src/split_dataset.py --config configs/get_depth_dataset.yaml
python3 src/split_dataset.py --config configs/get_rgbd_dataset.yaml
```

划分脚本直接复制已有标注，格式检查可提前使用第 5.4 步。

## 6. 输出及处理规则

RGBD 输出示例（默认目录名）。

```text
rgbd_seg/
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

| 模态 | 输出 |
| --- | --- |
| RGB | images、labels |
| Depth | depth、labels |
| RGBD | images、depth、labels |

- **以标注文件为基准**。未标注图像自动跳过；已有标注缺少所需图像时报告错误。空 JSON 或空 TXT 作为背景样本保留。
- 检测模式支持矩形和多边形，统一转换为外接检测框。同类别、同 group_id 合并为一个框；分割模式要求独立多边形，同类别同 group_id 的多个轮廓需要人工核对。
- 标注坐标归一化到 [0, 1]，深度图保持原始数据和单位。深度归一化由训练程序处理。
- 转换和划分要求输出目录尚不存在，避免覆盖已有数据。重复执行时可指定新的输出目录。
- 随机划分以单帧为单位。同一录制序列的相邻帧可能进入不同集合，独立泛化测试应按采集批次预先划分。
- 检查程序负责格式及基础几何校验，实际轮廓贴合程度需要人工核对。

## 7. Git 版本管理

代码和 YAML 配置可提交到 GitHub。工程自带 .gitignore，忽略 data/、.venv/、Python 缓存和 CSV 等生成文件。原始数据、模型等大文件应放在仓库外或被忽略的目录中。
