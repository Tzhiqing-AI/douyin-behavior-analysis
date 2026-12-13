"""作业日志：记录每次 Spark 任务的开始/结束、耗时、状态。

供监控页展示「Spark 确实跑过」的证据链。日志写到 driver 本地 output/job_log.jsonl。
"""
import json
import time
from datetime import datetime

from config import ensure_dirs, OUT_DIR

LOG_FILE = OUT_DIR / "job_log.jsonl"


class JobLogger:
    def __init__(self, name: str):
        self.name = name
        self.start = time.time()
        self.start_at = datetime.now()

    def finish(self, status: str = "SUCCESS", detail: str = "") -> None:
        ensure_dirs()
        record = {
            "job_name": self.name,
            "start_time": self.start_at.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": round(time.time() - self.start, 1),
            "status": status,
            "detail": detail,
        }
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[任务日志] {self.name} {status} 耗时 {record['duration_sec']}s")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finish("SUCCESS")
        else:
            self.finish("FAILED", f"{exc_type.__name__}: {exc}")
        return False
