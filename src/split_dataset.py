"""Split paired RGB/RGBD datasets into train, val and test."""

import argparse
import math
import random
import shutil
import sys
from pathlib import Path
from string import Formatter
from tempfile import TemporaryDirectory

import yaml

from annotations import annotation_index, load_yaml, paired_indexes, pairing_errors


SPLITS = ("train", "val", "test")


def resolve_path(base, value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须为非空路径")
    return (base / Path(value).expanduser()).resolve()


def split_counts(total, ratios):
    if (
        not isinstance(ratios, list)
        or len(ratios) != 3
        or any(type(r) not in (int, float) or not math.isfinite(r) or r < 0 for r in ratios)
        or not math.isfinite(sum(ratios)) or sum(ratios) <= 0
    ):
        raise ValueError("ratio 必须是三个非负数，且总和大于 0")
    exact = [total * (r / sum(ratios)) for r in ratios]
    counts = [math.floor(n) for n in exact]
    order = sorted(range(len(counts)), key=lambda i: -(exact[i] - counts[i]))
    for index in order[:total - sum(counts)]:
        counts[index] += 1
    return counts


def simple_name(name):
    if (
        not isinstance(name, str) or not name.strip() or name in (".", "..")
        or any(c in name for c in ("/", "\\", "\0"))
    ):
        raise ValueError(f"无效文件或目录名称：{name!r}")
    return name


def naming_template(value):
    if value is None:
        return "{stem}"
    if not isinstance(value, str):
        raise ValueError("filename_template 必须为字符串或 null")
    for _, field, spec, conversion in Formatter().parse(value):
        if field is not None and (
            field not in ("stem", "split", "index") or "{" in spec or conversion
        ):
            raise ValueError("命名模板仅支持 {stem}、{split}、{index} 及普通格式说明符")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    config = load_yaml(config_path)
    base = config_path.parent
    data_root = resolve_path(base, config.get("data_root", "."), "data_root")
    images = config.get("images", "images")
    mode = config.get("mode", "rgbd" if config.get("depth") is not None else "rgb")
    if mode not in ("rgb", "depth", "rgbd"):
        raise ValueError("无效 mode")
    images = resolve_path(data_root, images, "images") if mode != "depth" else None
    labels = resolve_path(data_root, config.get("labels", "labels"), "labels")
    depth = config.get("depth") if mode != "rgb" else None
    if mode != "rgb" and depth is None:
        raise ValueError("缺少 depth 路径")
    if depth is not None:
        depth = resolve_path(data_root, depth, "depth")
    output = resolve_path(base, config.get("output"), "output")

    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    sources = [labels] + ([images] if images is not None else [])
    if depth is not None:
        sources.append(depth)
    if any(root == output or root in output.parents for root in sources):
        raise ValueError("输出目录不能位于输入图像或标注目录内")

    indexes = paired_indexes(images, annotation_index(labels, "yolo"), depth)
    errors = list(pairing_errors(indexes))
    if errors:
        for error in errors:
            print(f"[错误] {error}", file=sys.stderr)
        raise ValueError(f"配对失败，共 {len(errors)} 个问题")

    names = {kind: simple_name(config.get(f"{kind}_dir", kind)) for kind in indexes}
    if len(set(names.values())) != len(names):
        raise ValueError("输出的 images_dir / labels_dir / depth_dir 必须互不相同")

    keys = sorted(indexes["labels"])
    seed = config.get("seed", 42)
    if type(seed) is not int:
        raise ValueError("seed 必须为整数")
    random.Random(seed).shuffle(keys)
    counts = split_counts(len(keys), config.get("ratio", [8, 1, 1]))
    template = naming_template(config.get("filename_template"))

    # Plan paths first so naming conflicts cannot leave a partially copied dataset.
    plans = []
    destinations = set()
    start = 0
    for split, count in zip(SPLITS, counts):
        for index, key in enumerate(keys[start:start + count], 1):
            relative = Path(key)
            stem = simple_name(template.format(stem=relative.name, split=split, index=index))
            for kind, files in indexes.items():
                source = files[key]
                target = Path(names[kind], split) / relative.parent / (stem + source.suffix)
                if target in destinations:
                    raise ValueError(f"输出文件名冲突：{target}")
                destinations.add(target)
                plans.append((source, target))
        start += count

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".split_", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        for name in names.values():
            for split in SPLITS:
                (stage / name / split).mkdir(parents=True)
        for source, target in plans:
            destination = stage / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        stage.rename(output)

    print(f"划分完成，共 {len(keys)} 个样本")
    for split, count in zip(SPLITS, counts):
        print(f"  {split}: {count}")
    print(f"输出目录：{output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as error:
        sys.exit(str(error))
