"""Count classes and labelled images in LabelMe or YOLO annotations."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import yaml

from annotations import (
    TASKS, Classes, annotation_index, load_labelme, read_yolo, shape_label,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="标注目录或单个 JSON/TXT")
    parser.add_argument("--format", choices=("labelme", "yolo"), default="labelme")
    parser.add_argument("--task", choices=TASKS, default="segment", help="YOLO TXT 的任务类型")
    parser.add_argument("--classes", "--config", type=Path, help="可选类别配置")
    parser.add_argument("--csv", type=Path, help="可选 CSV 输出")
    args = parser.parse_args()
    classes = Classes.load(args.classes) if args.classes else None

    source = args.input.expanduser()
    if source.is_file():
        suffix = ".json" if args.format == "labelme" else ".txt"
        if source.suffix.lower() != suffix:
            raise ValueError(f"{args.format} 模式需要 {suffix} 文件")
        files = [source]
    else:
        files = list(annotation_index(source, args.format).values())
    if not files:
        raise ValueError("未找到标注文件")

    if args.csv and args.csv.suffix.lower() != ".csv":
        raise ValueError("CSV 输出文件须以 .csv 结尾")

    label_counts, image_counts = Counter(), Counter()
    annotated, empty, failed = 0, 0, 0
    for path in files:
        try:
            if args.format == "labelme":
                labels = [shape_label(shape) for shape in load_labelme(path)["shapes"]]
                if classes:
                    labels = [classes.label(classes.resolve(label)) for label in labels]
            else:
                rows = read_yolo(path, args.task, classes)
                labels = [classes.label(idx) if classes else str(idx) for idx, _ in rows]
        except (OSError, ValueError, TypeError, OverflowError) as error:
            failed += 1
            print(f"跳过 {path}：{error}", file=sys.stderr)
            continue
        if labels:
            annotated += 1
            label_counts.update(labels)
            image_counts.update(set(labels))
        else:
            empty += 1

    total = sum(label_counts.values())
    names = set(label_counts)
    if classes:
        names.update(classes.names.values())
    print(f"扫描文件数：{len(files)}")
    print(f"有效图片记录数：{annotated + empty}")
    print(f"有标注图片数：{annotated}")
    print(f"空标注图片数：{empty}")
    print(f"跳过文件数：{failed}")
    print(f"实际出现类别数：{len(label_counts)}")
    if classes:
        print(f"配置类别数：{len(classes.names)}")
    print(f"标签总数：{total}")

    rows = []
    for label in sorted(names, key=lambda name: (-label_counts[name], name)):
        count = label_counts[label]
        share = f"{count / total:.2%}" if total else "0.00%"
        row = (label, count, image_counts[label], share)
        rows.append(row)
        print(f"  {label} | 标签数 {count} | 出现图片数 {image_counts[label]} | 标签占比 {share}")

    if args.csv:
        destination = args.csv.expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["类别", "标签数量", "出现图片数", "标签占比"])
            writer.writerows(rows)
        print(f"CSV 已保存：{destination}")
    return int(failed > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(str(error))
