"""把集群导出的 CSV / JSON 装进本地 SQLite（results.db）。

前置：集群上 bash run_all.sh 跑完后，把 /root/bigdata/export/ 下的
所有文件取回本项目的 resultExports/ 目录，然后运行本脚本。

用法（在项目根目录执行）: & D:\miniconda3\envs\TeamWork\python.exe webService\build_sqlite.py
"""
import csv
import json
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXPORT = BASE.parent / "resultExports"
DB = BASE / "results.db"

# CSV -> 表名
TABLES = [
    "kpi", "daily", "hour", "channel", "duration", "longtail", "item_dist",
    "cluster_profile", "user_cluster", "rec_result", "rec_popular",
]
JSON_FILES = ["als_metrics.json", "kmeans_metrics.json", "predict_metrics.json"]


def infer_type(values):
    """根据非空样本推断列类型，生成建表 DDL。"""
    for cast, sql_t in ((int, "INTEGER"), (float, "REAL")):
        try:
            for v in values:
                if v not in ("", None):
                    cast(v)
            return sql_t
        except (ValueError, TypeError):
            continue
    return "TEXT"


def import_csv(conn: sqlite3.Connection, name: str) -> int:
    path = EXPORT / f"{name}.csv"
    if not path.exists():
        print(f"[跳过] 缺少 {path.name}")
        return 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]

    types = []
    for i, col in enumerate(header):
        col_vals = [r[i] if i < len(r) else "" for r in data[:200]]
        types.append(infer_type(col_vals))

    cols = ", ".join(
        f'"{c}" {t}' for c, t in zip(header, types)
    )
    conn.execute(f'DROP TABLE IF EXISTS "{name}"')
    conn.execute(f'CREATE TABLE "{name}" ({cols})')

    placeholders = ", ".join("?" for _ in header)
    inserted = 0
    for r in data:
        vals = []
        for i, t in enumerate(types):
            v = r[i] if i < len(r) else None
            if v == "":
                v = None
            elif t == "INTEGER":
                v = int(float(v))
            elif t == "REAL":
                v = float(v)
            vals.append(v)
        conn.execute(f'INSERT INTO "{name}" VALUES ({placeholders})', vals)
        inserted += 1
    conn.commit()
    print(f"[导入] {name}: {inserted:,} 行")
    return inserted


def import_json(conn: sqlite3.Connection, name: str) -> None:
    path = EXPORT / name
    if not path.exists():
        # 兼容：也检查 output 目录
        alt = BASE.parent / "localRunOutput" / "eval" / name
        if not alt.exists():
            print(f"[跳过] 缺少 {name}")
            return
        path = alt
    payload = json.loads(path.read_text(encoding="utf-8"))
    # 注意：不能在这里 DROP 表，否则每个 JSON 会互相覆盖，只留最后一个
    conn.execute(
        'INSERT INTO model_metrics VALUES (?, ?)',
        (name, json.dumps(payload, ensure_ascii=False)),
    )
    # 展开常用指标为扁平表，方便前端查询
    flat = {}
    if name == "als_metrics.json":
        flat.update({f"als_{k}": v for k, v in payload["metrics"].items()})
        flat.update({f"als_{k}": v for k, v in payload["matrix"].items()})
    elif name == "kmeans_metrics.json":
        flat["kmeans_best_k"] = payload["best_k"]
        flat["kmeans_silhouette"] = payload["silhouette"]
        flat["kmeans_total_users"] = payload["total_users"]
    elif name == "predict_metrics.json":
        for task, info in payload["tasks"].items():
            flat[f"{task}_svm_auc"] = info["svm_auc"]
            flat[f"{task}_gbt_auc"] = info["gbt_auc"]
    conn.execute("DROP TABLE IF EXISTS metrics_flat")
    conn.execute('CREATE TABLE metrics_flat ("metric" TEXT, "value" TEXT)')
    for k, v in flat.items():
        conn.execute("INSERT INTO metrics_flat VALUES (?, ?)", (k, json.dumps(v)))
    conn.commit()
    print(f"[导入] {name}")


def import_joblog(conn: sqlite3.Connection) -> None:
    for cand in (EXPORT / "job_log.jsonl", BASE.parent / "localRunOutput" / "eval" / "job_log.jsonl"):
        if cand.exists():
            break
    else:
        print("[跳过] 缺少 job_log.jsonl")
        return
    conn.execute("DROP TABLE IF EXISTS job_log")
    conn.execute(
        '''CREATE TABLE job_log (
            job_name TEXT, start_time TEXT, end_time TEXT,
            duration_sec REAL, status TEXT, detail TEXT)'''
    )
    with open(cand, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            conn.execute(
                "INSERT INTO job_log VALUES (?,?,?,?,?,?)",
                (r["job_name"], r["start_time"], r["end_time"],
                 r["duration_sec"], r["status"], r.get("detail", "")),
            )
    conn.commit()
    print(f"[导入] job_log: {cand}")


def main() -> None:
    if not EXPORT.exists():
        raise SystemExit(f"目录不存在: {EXPORT}，请先把集群结果取回到该目录")

    if DB.exists():
        DB.unlink()
    conn = sqlite3.connect(DB)

    for t in TABLES:
        import_csv(conn, t)

    # JSON 指标统一存 model_metrics（source = 文件名）
    conn.execute('CREATE TABLE model_metrics ("source" TEXT, "content" TEXT)')
    for j in JSON_FILES:
        import_json(conn, j)
    import_joblog(conn)

    # 建索引：推荐页/分群页按 uid 查询，避免每次全表扫描 59 万行
    conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_uid ON rec_result(uid)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_user_cluster_uid ON user_cluster(uid)")
    conn.commit()
    print("[索引] rec_result(uid) / user_cluster(uid)")

    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    print(f"\n[完成] {DB}")
    print(f"[表] {', '.join(tables)}")
    conn.close()


if __name__ == "__main__":
    main()
