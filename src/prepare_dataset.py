"""Run the existing dataset tools in sequence with one YAML configuration."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from annotations import TASKS, load_yaml
from split_dataset import resolve_path

SRC = Path(__file__).resolve().parent


def run(title, script, *args):
    print(f"\n{title}", flush=True)
    subprocess.run([sys.executable, str(SRC / script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SRC.parent / "configs/split_dataset.yaml")
    args = parser.parse_args()
    path = args.config.expanduser().resolve()
    config = load_yaml(path)
    base = path.parent
    task = config.get("task", "segment")
    if task not in TASKS:
        raise ValueError("task 必须为 detect 或 segment")
    classes = resolve_path(base, config.get("classes", str(SRC.parent / "configs/classes.yaml")), "classes")
    root = resolve_path(base, config.get("data_root", "."), "data_root")
    mode = config.get("mode", "rgbd" if config.get("depth") is not None else "rgb")
    if mode not in ("rgb", "depth", "rgbd"):
        raise ValueError("无效 mode")
    images = resolve_path(root, config.get("images", "images"), "images") if mode != "depth" else None
    depth = config.get("depth") if mode != "rgb" else None
    if mode != "rgb" and depth is None:
        raise ValueError("缺少 depth 路径")
    annotations = resolve_path(root, config.get("annotations", "images"), "annotations")
    output = resolve_path(base, config.get("output"), "output")
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    options = ["--classes", classes, "--task", task]
    sources = [annotations]
    if images is not None:
        sources.append(images)
        options += ["--images", images]
    if depth is not None:
        depth = resolve_path(root, depth, "depth")
        sources.append(depth)
        options += ["--depth", depth]
    if any(source == output or source in output.parents for source in sources):
        raise ValueError("输出目录不能位于原始图像或深度目录内")

    # Temporary labels allow a failed preparation to be retried safely.
    with TemporaryDirectory(prefix="prepare_dataset_") as temp:
        labels = Path(temp) / "labels"
        run("1/5 统计标注", "dataset_stats.py", annotations, "--classes", classes)
        run("2/5 检查 LabelMe", "check_dataset.py", "--format", "labelme", "--labels", annotations, *options)
        run("3/5 转换 YOLO", "labelme_to_yolo.py", "--input", annotations, "--output", labels,
            "--classes", classes, "--task", task)
        run("4/5 检查 YOLO", "check_dataset.py", "--format", "yolo", "--labels", labels, *options)
        split_config = dict(config, data_root=str(root), images=str(images) if images is not None else None, mode=mode,
                            depth=str(depth) if depth is not None else None,
                            labels=str(labels), output=str(output))
        split_path = Path(temp) / "split.yaml"
        split_path.write_text(yaml.safe_dump(split_config, allow_unicode=True), encoding="utf-8")
        run("5/5 划分数据集", "split_dataset.py", "--config", split_path)
    print(f"\n全部完成：{output}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"处理停止：{Path(error.cmd[1]).name} 执行失败")
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(str(error))
