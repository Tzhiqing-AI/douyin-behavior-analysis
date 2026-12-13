"""把 Spark GBT 导出的决策树文本还原成可执行模型，用于 Web 端实时推理。

Spark 的 DecisionTreeRegressionModel.toDebugString 格式（每级缩进 1 空格）：

    DecisionTreeRegressionModel (uid=dtr_...) of depth 2 with 5 nodes
      If (feature 3 <= 25.0)
       If (feature 6 <= 0.5)
        Predict: -0.1
       Else (feature 6 > 0.5)
        Predict: 0.2
      Else (feature 3 > 25.0)
       Predict: -0.3

GBTCClassificationModel 的二分类概率为 sigmoid(2 * margin)，
margin = 所有树叶子值之和（学习率已包含在叶子值里）。
"""
from __future__ import annotations

import math
from pathlib import Path


def _parse_condition(text: str):
    """'If (feature 3 <= 25.0)' -> (3, 25.0)"""
    inner = text[text.index("(") + 1: text.rindex(")")]
    # feature 3 <= 25.0
    idx = inner.index("feature") + len("feature")
    rest = inner[idx:].strip()
    op = "<=" if "<=" in rest else ">"
    feat_str, thr_str = rest.split(op)
    return int(feat_str.strip()), float(thr_str.strip())


def _parse_node(lines: list[str], i: int, indent: int) -> tuple[dict, int]:
    line = lines[i]
    stripped = line.strip()
    depth = len(line) - len(line.lstrip())

    if stripped.startswith("Predict:"):
        return {"v": float(stripped.split(":", 1)[1])}, i + 1

    feat, thr = _parse_condition(stripped)
    node = {"f": feat, "t": thr}
    left, i = _parse_node(lines, i + 1, depth + 1)
    node["l"] = left
    # 兄弟分支标记 Else，缩进与本层 If 相同
    if i < len(lines) and lines[i].strip().startswith("Else"):
        right, i = _parse_node(lines, i + 1, depth + 1)
        node["r"] = right
    return node, i


def parse_trees(text: str) -> list[dict]:
    """解析整个导出文件（用 ###TREE n### 分隔每棵树）。"""
    trees = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("###TREE"):
            if current:
                trees.append(current)
            current = []
            continue
        if line.startswith("DecisionTreeRegressionModel"):
            continue
        if line.strip():
            current.append(line.rstrip())
    if current:
        trees.append(current)
    return [_parse_node(t, 0, 0)[0] for t in trees if t]


def _walk(node: dict, x: list[float]) -> float:
    while "v" not in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["v"]


class GBTModel:
    """从导出的树结构重建的 GBT 二分类模型。

    Spark 的 GBT 不是简单把各树相加：第 1 棵树权重为 1.0，
    其余树的权重等于 stepSize（学习率），
    因此 rawPrediction = 1.0*t0 + stepSize*(t1 + ... + tn)。
    """

    def __init__(self, trees: list[dict], features: list[str],
                 name: str = "", step_size: float = 0.1):
        self.trees = trees
        self.features = features
        self.name = name
        self.step_size = step_size
        self.weights = build_weights(len(trees), step_size)

    @classmethod
    def from_trees(cls, trees: list[dict], features: list[str],
                   name: str = "", step_size: float = 0.1) -> "GBTModel":
        return cls(trees, features, name, step_size)

    @classmethod
    def load(cls, path: str | Path, features: list[str], name: str = "",
             step_size: float = 0.1) -> "GBTModel":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            import json
            return cls(json.loads(text)["trees"], features, name, step_size)
        return cls(parse_trees(text), features, name, step_size)

    def margin(self, x: list[float]) -> float:
        return sum(w * _walk(t, x) for w, t in zip(self.weights, self.trees))

    def predict_proba(self, x: list[float]) -> float:
        """二进制 GBT 的概率：Spark 对 [-m, m] 做 softmax，等价于 sigmoid(2m)。"""
        m = self.margin(x)
        return 1.0 / (1.0 + math.exp(-2.0 * m))

    def predict(self, x: list[float], threshold: float = 0.5) -> int:
        return 1 if self.predict_proba(x) >= threshold else 0


def build_weights(n_trees: int, step_size: float) -> list[float]:
    """Spark GBT 的树权重：首棵树 1.0，其余为 stepSize。"""
    return [1.0] + [step_size] * (n_trees - 1)
