"""Shared annotation parsing, class mapping and geometry validation."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEPTH_EXTS = {".npy", ".png", ".tif", ".tiff"}
TASKS = ("detect", "segment")


def index_files(root, extensions):
    """Index files by their relative path without the extension."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"目录不存在：{root}")
    index = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            key = path.relative_to(root).with_suffix("").as_posix()
            if key in index:
                raise ValueError(f"文件主名冲突：{index[key]} 和 {path}")
            index[key] = path
    return index


def annotation_index(root, fmt):
    return index_files(root, {".json"} if fmt == "labelme" else {".txt"})


def load_yaml(path):
    path = Path(path).expanduser()
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"YAML 必须是映射：{path}")
    return data


@dataclass
class Classes:
    names: dict
    ids: dict
    strip_instance_suffix: bool

    @classmethod
    def load(cls, path):
        data = load_yaml(path)
        raw = data.get("names")
        if isinstance(raw, list):
            raw = dict(enumerate(raw))
        if not isinstance(raw, dict) or not raw:
            raise ValueError("classes.yaml 必须包含非空 names")
        names = {}
        for key, name in raw.items():
            if type(key) is not int and not (
                isinstance(key, str) and re.fullmatch(r"[0-9]+", key)
            ):
                raise ValueError(f"无效类别 ID：{key!r}")
            idx = int(key)
            if idx in names or not isinstance(name, str) or not name.strip():
                raise ValueError(f"重复 ID 或无效类别名：{key!r}, {name!r}")
            names[idx] = name
        if set(names) != set(range(len(names))) or len(set(names.values())) != len(names):
            raise ValueError("类别 ID 必须从 0 连续编号，类别名称不得重复")
        ids = {name: idx for idx, name in names.items()}
        aliases = data.get("aliases", {})
        if not isinstance(aliases, dict):
            raise ValueError("aliases 必须是映射")
        for alias, name in aliases.items():
            if not isinstance(alias, str) or not alias.strip() or not isinstance(name, str) or name not in ids:
                raise ValueError(f"无效类别别名：{alias!r} -> {name!r}")
            if alias in ids and ids[alias] != ids[name]:
                raise ValueError(f"类别别名冲突：{alias}")
            if name not in names.values():
                raise ValueError(f"别名目标必须是正式类别名：{name}")
            ids[alias] = ids[name]
        strip = data.get("strip_instance_suffix", False)
        if type(strip) is not bool:
            raise ValueError("strip_instance_suffix 必须是 true 或 false")
        return cls(names, ids, strip)

    def resolve(self, label):
        key = label
        if key not in self.ids and self.strip_instance_suffix:
            key = re.sub(r"_\d+$", "", key)
        if key not in self.ids:
            raise ValueError(f"未知类别：{label!r}")
        return self.ids[key]

    def label(self, class_id):
        if class_id not in self.names:
            raise ValueError(f"未知类别 ID：{class_id}")
        return self.names[class_id]


def load_labelme(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        raise ValueError("缺少 LabelMe shapes 列表")
    return data


def shape_label(shape):
    if not isinstance(shape, dict):
        raise ValueError("标注必须是对象")
    label = shape.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("缺少有效 label")
    return label


def polygon(points):
    """Remove redundant closing/consecutive points and check polygon area."""
    cleaned = []
    for point in points:
        if not cleaned or cleaned[-1] != point:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[-1] == cleaned[0]:
        cleaned.pop()
    if len(set(cleaned)) < 3:
        raise ValueError("多边形至少需要 3 个不同顶点")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("多边形存在重复的非相邻顶点")
    area = math.fsum(
        x * ny - y * nx
        for (x, y), (nx, ny) in zip(cleaned, cleaned[1:] + cleaned[:1])
    )
    if abs(area) < 1e-12:
        raise ValueError("多边形面积无效或为零")
    return tuple(cleaned)


def polygon_key(points):
    """Canonical key independent of starting vertex and traversal direction."""
    start = points.index(min(points))
    ordered = points[start:] + points[:start]
    return min(ordered, ordered[:1] + ordered[:0:-1])


def labelme_points(shape, width, height, task):
    raw = shape.get("points")
    if not isinstance(raw, list):
        raise ValueError("points 必须是列表")
    points = []
    for point in raw:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("每个顶点必须包含 x、y 两个坐标")
        x, y = point
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in point):
            raise ValueError("坐标必须是有限数值")
        if not (0 <= x <= width and 0 <= y <= height):
            raise ValueError(f"坐标越界：{point}")
        points.append((x / width, y / height))

    kind = shape.get("shape_type", "polygon")
    if task == "detect" and kind == "rectangle":
        if len(points) != 2:
            raise ValueError("矩形标注必须包含两个对角点")
        (x1, y1), (x2, y2) = points
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        points = [(left, top), (right, top), (right, bottom), (left, bottom)]
    elif kind != "polygon":
        raise ValueError(f"{task} 模式不支持标注类型：{kind}")
    return polygon(points)


def labelme_rows(path, task, classes=None):
    """Return (image size, validated YOLO rows), using class names if no map."""
    data = load_labelme(path)
    width, height = data.get("imageWidth"), data.get("imageHeight")
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("imageWidth/imageHeight 必须为正整数")

    outlines = {}
    seen = set()
    for number, shape in enumerate(data["shapes"], 1):
        try:
            label = shape_label(shape)
            class_id = classes.resolve(label) if classes else label
            points = labelme_points(shape, width, height, task)
            duplicate = (class_id, polygon_key(points))
            if duplicate in seen:
                raise ValueError("同类别的重复轮廓")
            seen.add(duplicate)
            group = shape.get("group_id")
            if group is not None and type(group) not in (int, str):
                raise ValueError("group_id 必须是整数、字符串或 null")
            key = (class_id, ("group", group) if group is not None else ("shape", number))
            if task == "segment" and key in outlines:
                raise ValueError(f"实例 group_id={group} 含多个轮廓，请核对标注")
            outlines.setdefault(key, []).extend(points)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"第 {number} 个标注：{error}") from error

    rows = []
    boxes = set()
    for (class_id, _), points in outlines.items():
        if task == "detect":
            xs, ys = zip(*points)
            left, right = min(xs), max(xs)
            top, bottom = min(ys), max(ys)
            coords = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
            box = (class_id, tuple(f"{value:.12g}" for value in coords))
            if box in boxes:
                raise ValueError(f"转换后存在同类别的重复检测框：{class_id}")
            boxes.add(box)
        else:
            coords = tuple(coord for point in points for coord in point)
        rows.append((class_id, coords))
    return (width, height), rows


def read_yolo(path, task, classes=None):
    rows, seen = [], set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            tokens = line.split()
            if not tokens:
                continue
            try:
                if not re.fullmatch(r"[0-9]+", tokens[0]):
                    raise ValueError("类别 ID 必须为非负整数")
                class_id = int(tokens[0])
                if classes:
                    classes.label(class_id)
                coords = tuple(float(value) for value in tokens[1:])
                if any(not math.isfinite(v) or not 0 <= v <= 1 for v in coords):
                    raise ValueError("归一化坐标必须在 [0, 1] 内")
                if task == "detect":
                    if len(coords) != 4:
                        raise ValueError("检测框需要 xc yc w h 四个值")
                    x, y, w, h = coords
                    if w <= 0 or h <= 0:
                        raise ValueError("检测框宽高必须为正")
                    if min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
                        raise ValueError("检测框超出图像边界")
                    key = (class_id, coords)
                else:
                    if len(coords) < 6 or len(coords) % 2:
                        raise ValueError("分割标注需要至少三个完整的 x y 顶点")
                    points = polygon(list(zip(coords[::2], coords[1::2])))
                    key = (class_id, polygon_key(points))
                if key in seen:
                    raise ValueError("同类别的重复标注")
                seen.add(key)
                rows.append((class_id, coords))
            except (ValueError, OverflowError) as error:
                raise ValueError(f"第 {number} 行：{error}") from error
    return rows


def paired_indexes(images, labels, depth=None):
    indexes = {"labels": labels}
    if images is not None:
        indexes["images"] = index_files(images, IMAGE_EXTS)
    if images is None and depth is None:
        raise ValueError("至少指定一种图像输入")
    if depth is not None:
        indexes["depth"] = index_files(depth, DEPTH_EXTS)
    return indexes


def pairing_errors(indexes):
    """以标注文件为基准检查数据配对关系。"""

    keys = indexes["labels"]

    if not keys:
        yield "没有找到任何标注文件"

    for key in sorted(keys):
        missing = [
            name
            for name, index in indexes.items()
            if key not in index
        ]

        if missing:
            yield f"{key}：缺少 {', '.join(missing)}"
