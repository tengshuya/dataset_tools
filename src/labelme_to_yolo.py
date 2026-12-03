"""Convert LabelMe polygons/rectangles to YOLO Detect or Segment TXT files."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from annotations import TASKS, Classes, annotation_index, labelme_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="LabelMe JSON 目录")
    parser.add_argument("--output", required=True, type=Path, help="新的 TXT 目录")
    parser.add_argument("--task", choices=TASKS, default="segment")
    parser.add_argument(
        "--classes", "--config", type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "classes.yaml",
        help="类别配置文件",
    )
    args = parser.parse_args()

    classes = Classes.load(args.classes)
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    files = annotation_index(source, "labelme")
    if not files:
        raise ValueError(f"未找到 JSON 文件：{source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    instances = 0
    with TemporaryDirectory(prefix=".convert_", dir=output.parent) as temp:
        stage = Path(temp) / "labels"
        stage.mkdir()
        for key, path in files.items():
            try:
                _, rows = labelme_rows(path, args.task, classes)
            except (OSError, ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"{path}：{error}") from error
            dest = stage / (key + ".txt")
            dest.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"{class_id} " + " ".join(f"{value:.12g}" for value in coords) + "\n"
                for class_id, coords in rows
            ]
            dest.write_text("".join(lines), encoding="utf-8")
            instances += len(rows)
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        stage.rename(output)
    print(f"转换完成：{len(files)} 份 TXT，{instances} 个实例 → {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(str(error))
