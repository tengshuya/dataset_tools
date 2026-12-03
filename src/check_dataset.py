"""Validate annotation geometry and RGB/depth/label matching."""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from annotations import (
    TASKS, Classes, annotation_index, labelme_rows, paired_indexes,
    pairing_errors, read_yolo,
)


def image_size(path):
    with Image.open(path) as image:
        image.load()
        return image.size


def depth_size(path):
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError("深度文件必须是单个 NPY 数组")
        if array.ndim != 2 or array.size == 0 or array.dtype.kind not in "fui":
            raise ValueError("深度 NPY 必须是非空二维数值数组")
        height, width = array.shape
        return width, height
    with Image.open(path) as image:
        image.load()
        if len(image.getbands()) != 1 or image.mode in ("P", "1"):
            raise ValueError("深度图必须是单通道数值图像")
        return image.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("labelme", "yolo"), default="labelme")
    parser.add_argument("--task", choices=TASKS, default="segment")
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--depth", type=Path, help="RGBD 数据的深度图目录")
    parser.add_argument("--classes", "--config", type=Path, help="可选类别配置")
    args = parser.parse_args()

    classes = Classes.load(args.classes) if args.classes else None
    labels = annotation_index(args.labels, args.format)
    indexes = paired_indexes(args.images, labels, args.depth)
    issues = list(pairing_errors(indexes))
    instances = 0
    valid = 0
    for key, label in labels.items():
        try:
            if args.format == "labelme":
                expected_size, rows = labelme_rows(label, args.task, classes)
            else:
                expected_size = None
                rows = read_yolo(label, args.task, classes)

            rgb = indexes.get("images", {}).get(key)
            if rgb is not None:
                actual_size = image_size(rgb)
                if expected_size is not None and actual_size != expected_size:
                    raise ValueError(f"JSON 图像尺寸 {expected_size} 与 RGB {actual_size} 不一致")
            else:
                actual_size = expected_size

            if args.depth is not None:
                depth = indexes["depth"].get(key)
                if depth is not None:
                    size = depth_size(depth)
                    if actual_size is not None and size != actual_size:
                        raise ValueError(f"深度尺寸 {size} 与 RGB/JSON {actual_size} 不一致")

            if all(key in index for index in indexes.values()):
                valid += 1
                instances += len(rows)
        except (OSError, EOFError, ValueError, TypeError, OverflowError) as error:
            issues.append(f"{label}：{error}")

    for name, index in indexes.items():
        print(f"{name} 文件数：{len(index)}")
    print(f"检查通过样本数：{valid}，通过样本的实例数：{instances}")
    if issues:
        for issue in issues:
            print(f"[错误] {issue}", file=sys.stderr)
        print(f"检查失败，共 {len(issues)} 个问题")
        return 1
    print("检查通过")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(str(error))
