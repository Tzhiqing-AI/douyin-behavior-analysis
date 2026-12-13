"""校验：本地决策树复现的打分是否与 Spark 完全一致。

用法（在项目根目录）:
    & D:\\miniconda3\\envs\\TeamWork\\python.exe -m webService.verify_model

读取 webService/model/ 下的 gbt_*.txt 与 gbt_*_validate.csv，
对比本地 numpy 遍历树 与 Spark 原始概率，输出最大误差。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from treeModel import GBTModel

MODEL_DIR = Path(__file__).resolve().parent / "model"


def main() -> int:
    meta_path = MODEL_DIR / "gbt_meta.json"
    if not meta_path.exists():
        print(f"缺少 {meta_path}，请先把集群导出的模型文件放到 webService/model/")
        return 1

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features = meta["features"]
    ok = True

    for task in ("like", "finish"):
        tree_file = MODEL_DIR / f"gbt_{task}.json"
        if not tree_file.exists():
            tree_file = MODEL_DIR / f"gbt_{task}.txt"
        csv_file = MODEL_DIR / f"gbt_{task}_validate.csv"
        if not tree_file.exists() or not csv_file.exists():
            print(f"[跳过] {task} 文件缺失")
            ok = False
            continue

        step = meta["tasks"][task]["params"].get("stepSize", 0.1)
        model = GBTModel.load(tree_file, features, task, step_size=step)
        df = pd.read_csv(csv_file)

        local = []
        for row in df[features].itertuples(index=False):
            local.append(model.predict_proba(list(row)))
        df["local_prob"] = local
        diff = (df["local_prob"] - df["spark_prob"]).abs()

        print(f"\n=== {task} ===")
        print(f"  树数量        : {len(model.trees)}")
        print(f"  校验样本      : {len(df)}")
        print(f"  最大绝对误差  : {diff.max():.3e}")
        print(f"  平均绝对误差  : {diff.mean():.3e}")
        print(f"  Spark AUC参考 : {meta['tasks'][task]['auc']}")

        if diff.max() > 1e-6:
            # 误差大时给出两种可能映射的对比，便于定位
            import math
            alt = [1 / (1 + math.exp(-m)) for m in
                   (model.margin(list(r)) for r in df[features].itertuples(index=False))]
            alt_diff = (df["spark_prob"] - pd.Series(alt)).abs().max()
            print(f"  ! 误差偏大；若改用 sigmoid(m) 误差为 {alt_diff:.3e}")
            ok = False
        else:
            print("  ✓ 与 Spark 一致（误差 < 1e-6）")

    print("\n结论:", "全部一致，可用于线上实时推理" if ok else "存在偏差，需要调整映射")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
