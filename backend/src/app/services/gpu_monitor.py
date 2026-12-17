"""GPU 显存监控与任务调度闸门。

显存不足是任务挂起、worker 被占死的主要原因之一。本模块在派发 GPU 类任务
（OCR 解析、embedding 入库、图谱抽取、元数据标注）前查询空闲显存，低于阈值时
保持任务排队，等待显存释放后再投递，避免任务启动后因显存不足卡住 worker。

同时对外提供“服务器状态”所需的按卡显存信息与占用进程列表，供超级管理员在
模型管理页面查看。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


GPU_STEPS = {
    "parse",
    "index",
    "chunk_document",
    "graph_extract",
    "annotate_document_metadata",
    "annotate_chunks",
}

_cache: dict[str, Any] = {"at": 0.0, "free_mb": None}
_QUERY_TTL_SECONDS = 5.0
_NVIDIA_SMI_TIMEOUT = 5


def _run_nvidia_smi(args: list[str]) -> subprocess.CompletedProcess[str] | None:
    """执行 nvidia-smi 查询；无 nvidia-smi 或执行失败时返回 None。"""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
            check=False,
        )
    except Exception:
        logger.warning("nvidia-smi 执行失败: %s", args, exc_info=True)
        return None
    if result.returncode != 0:
        logger.warning("nvidia-smi 返回非零: %s", result.stderr.strip())
        return None
    return result


def gpu_free_vram_mb(*, ttl_seconds: float = _QUERY_TTL_SECONDS) -> int | None:
    """返回当前 GPU 空闲显存（MB）；无法获取（无 nvidia-smi/无 GPU）时返回 None。

    取所有 GPU 中空闲显存最小的值，作为全局保守估计。
    """
    now = time.monotonic()
    if now - _cache["at"] < ttl_seconds and "free_mb" in _cache:
        return _cache["free_mb"]
    free_mb = _query_free_vram_mb()
    _cache.update({"at": now, "free_mb": free_mb})
    return free_mb


def gpu_free_vram_mb_for(gpu_index: int | None) -> int | None:
    """返回指定 GPU 的空闲显存（MB）；gpu_index 为 None 时退化为全局最小值。"""
    if gpu_index is None:
        return gpu_free_vram_mb()
    result = _run_nvidia_smi(
        [
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    if result is None:
        return None
    for line in result.stdout.splitlines():
        parts = [col.strip() for col in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == gpu_index:
            return int(parts[1])
    return None


def _query_free_vram_mb() -> int | None:
    """调用 nvidia-smi 查询所有 GPU 中空闲显存最小的值（MB）。"""
    result = _run_nvidia_smi(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
    if result is None:
        return None
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    return min(values) if values else None


def gpu_status() -> dict[str, Any]:
    """查询服务器全部 GPU 的显存与占用进程，供服务器状态展示。

    返回结构：
      {
        "available": bool,
        "source": "nvidia-smi",
        "error": str | None,
        "cards": [
          {
            "index": int,
            "name": str,
            "uuid": str,
            "memory_total_mb": int,
            "memory_used_mb": int,
            "memory_free_mb": int,
            "utilization_percent": int,
            "processes": [{"pid": int, "process_name": str, "used_memory_mb": int}],
          }
        ],
        "processes": [{"gpu_index": int, "pid": int, "process_name": str, "used_memory_mb": int}],
      }
    """
    empty: dict[str, Any] = {
        "available": False,
        "source": "nvidia-smi",
        "error": "未找到 nvidia-smi，可能运行在无 GPU 的宿主机或容器未挂载 GPU。",
        "cards": [],
        "processes": [],
    }
    result = _run_nvidia_smi(
        [
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if result is None or not result.stdout.strip():
        if shutil.which("nvidia-smi") is None:
            return empty
        return {**empty, "error": "nvidia-smi 查询 GPU 信息失败。"}

    cards: list[dict[str, Any]] = []
    index_by_uuid: dict[str, int] = {}
    for line in result.stdout.splitlines():
        cols = [col.strip() for col in line.split(",")]
        if len(cols) < 7:
            continue
        try:
            index = int(cols[0])
            uuid = cols[1]
            card: dict[str, Any] = {
                "index": index,
                "name": cols[2],
                "uuid": uuid,
                "memory_total_mb": int(cols[3]),
                "memory_used_mb": int(cols[4]),
                "memory_free_mb": int(cols[5]),
                "utilization_percent": int(cols[6]) if cols[6].isdigit() else 0,
                "processes": [],
            }
        except ValueError:
            continue
        cards.append(card)
        index_by_uuid[uuid] = index

    compute = _run_nvidia_smi(
        [
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    processes: list[dict[str, Any]] = []
    if compute is not None:
        for line in compute.stdout.splitlines():
            cols = [col.strip() for col in line.split(",")]
            if len(cols) < 4:
                continue
            try:
                uuid, pid, name, memory = cols[0], int(cols[1]), cols[2], int(cols[3])
            except ValueError:
                continue
            entry = {"pid": pid, "process_name": name, "used_memory_mb": memory}
            gpu_index = index_by_uuid.get(uuid)
            processes.append({"gpu_index": gpu_index, **entry})
            for card in cards:
                if card["uuid"] == uuid:
                    card["processes"].append(entry)
                    break

    return {
        "available": True,
        "source": "nvidia-smi",
        "error": None,
        "cards": cards,
        "processes": processes,
    }


def gpu_gate_blocked(step: str, gpu_index: int | None = None) -> bool:
    """该步骤是否需要 GPU 且当前空闲显存低于阈值；无法查询显存时不拦截。

    传入 gpu_index 时只检查该卡的空闲显存，避免其它卡被占满导致全局误判。
    """
    if step not in GPU_STEPS:
        return False
    settings = get_settings()
    if not settings.gpu_vram_check_enabled:
        return False
    free_mb = gpu_free_vram_mb_for(gpu_index)
    if free_mb is None:
        return False
    return free_mb < settings.gpu_vram_min_free_mb
