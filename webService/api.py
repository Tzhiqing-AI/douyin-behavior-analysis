"""FastAPI 服务端：只读 SQLite，为前端 5 个页面提供数据接口。

设计原则（设计文档 1.4）：离线算、在线查 —— 所有数据均来自 Spark 作业
预计算结果（results.db），接口不触发任何 Spark 任务。

启动（在项目根目录执行）: & D:\miniconda3\envs\TeamWork\python.exe -m uvicorn webService.api:app --host 0.0.0.0 --port 8000
访问: http://127.0.0.1:8000
"""
import json
import sqlite3
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from .treeModel import GBTModel          # 以 webService.api 方式导入
except ImportError:                          # 在 webService 目录内直接运行
    from treeModel import GBTModel

BASE = Path(__file__).resolve().parent
DB = BASE / "results.db"
FRONTEND = BASE.parent / "frontendUi"

app = FastAPI(title="抖音短视频推荐与用户行为分析系统", version="1.0")


class PredictRequest(BaseModel):
    """实时预测入参。默认值取数据集中位数，便于页面直接点。"""
    task: str = "like"          # like / finish
    duration_time: float = 10
    hour: int = 20
    channel: int = 0
    user_views: float = 12
    item_views: float = 1
    author_views: float = 1
    user_days: float = 9
    user_finish_rate: float = 0.48
    user_like_rate: float = 0.01
    city_match: int = 0


def get_db() -> sqlite3.Connection:
    if not DB.exists():
        raise HTTPException(503, "results.db 不存在，请先运行 build_sqlite.py")
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn


def rows_to_list(cursor) -> list[dict]:
    return [dict(r) for r in cursor.fetchall()]


def query(sql: str, params=()) -> list[dict]:
    # sqlite3 的 with 语句只管事务不关连接，必须显式 close，否则 Windows 下锁库
    conn = get_db()
    try:
        return rows_to_list(conn.execute(sql, params))
    finally:
        conn.close()


def one(sql: str, params=()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


# ---------- 1. 行为总览 ----------

@app.get("/api/overview/kpi")
def overview_kpi():
    row = one("SELECT * FROM kpi LIMIT 1")
    if not row:
        raise HTTPException(404, "kpi 表为空")
    return row


@app.get("/api/overview/trend")
def overview_trend(start: str | None = None, end: str | None = None):
    sql, params = "SELECT * FROM daily", []
    if start and end:
        sql += " WHERE dt BETWEEN ? AND ?"
        params = [start, end]
    sql += " ORDER BY dt"
    return query(sql, params)


@app.get("/api/overview/hour")
def overview_hour():
    return query("SELECT * FROM hour ORDER BY hour")


@app.get("/api/overview/channel")
def overview_channel():
    return query("SELECT * FROM channel ORDER BY pv DESC")


@app.get("/api/overview/duration")
def overview_duration():
    return query("SELECT * FROM duration ORDER BY sort_key")


@app.get("/api/overview/longtail")
def overview_longtail():
    return query("SELECT * FROM longtail ORDER BY top_percent")


@app.get("/api/overview/item_dist")
def overview_item_dist():
    return query("SELECT * FROM item_dist ORDER BY interactions LIMIT 50")


# ---------- 2. 用户分群 ----------

@app.get("/api/clusters")
def clusters():
    return query("SELECT * FROM cluster_profile ORDER BY cluster_id")


@app.get("/api/users/{uid}")
def user_profile(uid: int):
    row = one("SELECT * FROM user_cluster WHERE uid = ?", (uid,))
    if not row:
        raise HTTPException(404, f"用户 {uid} 不在数据集中")
    cluster = one("SELECT * FROM cluster_profile WHERE cluster_id = ?", (row["cluster_id"],))
    return {**row, "cluster": cluster}


# ---------- 3. 个性化推荐 ----------

@app.get("/api/recommend")
def recommend(uid: int, topn: int = Query(10, ge=1, le=10)):
    recs = query(
        "SELECT rk, item_id, score, reason FROM rec_result "
        "WHERE uid = ? ORDER BY rk LIMIT ?",
        (uid, topn),
    )
    source = "ALS协同过滤"
    if not recs:
        # 冷启动兜底：全站热门
        recs = query(
            "SELECT item_id, pop_score AS score, '热门兜底' AS reason "
            "FROM rec_popular ORDER BY pop_score DESC LIMIT ?",
            (topn,),
        )
        source = "热门兜底（冷启动）"
    return {"uid": uid, "source": source, "recommendations": recs}


# ---------- 4. 行为预测 / 5. 模型监控 ----------

@app.get("/api/models/metrics")
def model_metrics():
    rows = query('SELECT source, content FROM model_metrics')
    out = {}
    for r in rows:
        out[r["source"]] = json.loads(r["content"])
    return out


@app.get("/api/jobs")
def jobs(limit: int = 50):
    return query(
        "SELECT * FROM job_log ORDER BY start_time DESC LIMIT ?", (limit,)
    )


@app.get("/api/health")
def health():
    tables = query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    return {"status": "ok", "db": DB.exists(), "tables": [t["name"] for t in tables]}


# ---------- 6. 实时推理（集群训练的 GBT，本地遍历决策树） ----------

MODEL_DIR = BASE / "model"
MODELS: dict[str, object] = {}
MODEL_META: dict = {}


def load_models() -> None:
    """启动时加载集群导出的 GBT 决策树，失败不阻塞服务。"""
    meta_path = MODEL_DIR / "gbt_meta.json"
    if not meta_path.exists():
        print("[模型] 未找到 gbt_meta.json，实时预测接口不可用")
        return
    MODEL_META.update(json.loads(meta_path.read_text(encoding="utf-8")))
    features = MODEL_META["features"]
    for task in ("like", "finish"):
        path = MODEL_DIR / f"gbt_{task}.json"
        if not path.exists():
            path = MODEL_DIR / f"gbt_{task}.txt"
        if path.exists():
            step = MODEL_META["tasks"][task]["params"].get("stepSize", 0.1)
            MODELS[task] = GBTModel.load(path, features, task, step_size=step)
            print(f"[模型] 已加载 {task}: {len(MODELS[task].trees)} 棵树, "
                  f"AUC={MODEL_META['tasks'][task]['auc']}")


@app.post("/api/predict")
def predict(payload: PredictRequest):
    """单条实时预测：输入特征，返回点赞/完播概率与耗时。"""
    if payload.task not in MODELS:
        raise HTTPException(503, f"模型 {payload.task} 未加载，请先导出模型")
    model = MODELS[payload.task]
    t0 = time.perf_counter()
    x = [float(getattr(payload, f)) for f in MODEL_META["features"]]
    prob = model.predict_proba(x)
    elapsed = (time.perf_counter() - t0) * 1000
    return {
        "task": payload.task,
        "task_name": "点赞预测" if payload.task == "like" else "完播预测",
        "probability": round(prob, 6),
        "prediction": int(prob >= 0.5),
        "threshold": 0.5,
        "features": dict(zip(MODEL_META["features"], x)),
        "model_auc": MODEL_META["tasks"][payload.task]["auc"],
        "trees": len(model.trees),
        "latency_ms": round(elapsed, 3),
    }


@app.get("/api/model/info")
def model_info():
    if not MODEL_META:
        raise HTTPException(503, "模型未加载")
    return {
        "features": MODEL_META["features"],
        "tasks": MODEL_META["tasks"],
        "loaded": {k: len(v.trees) for k, v in MODELS.items()},
    }


# ---------- 前端静态页 ----------

@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

# 启动即加载模型（文件不存在时只打印提示，不影响其他接口）
load_models()
