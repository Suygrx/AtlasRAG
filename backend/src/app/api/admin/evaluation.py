"""后台评估数据集与运行接口。"""

import json
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_roles
from app.db.postgres import get_db
from app.schemas.evaluation import (
    BenchmarkGenerateRequest,
    EvaluationDatasetCreate,
    EvaluationDatasetUpdate,
    EvaluationRunCreate,
)
from app.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/evaluation", tags=["后台评估"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
admin_required = Depends(require_roles("knowledge_admin", "system_admin"))


@router.get("/datasets")
async def list_evaluation_datasets(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = Query(default=None, max_length=80),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    datasets, total = await EvaluationService(db).list_datasets(kb_id, page=page, page_size=page_size)
    return {"datasets": datasets, "page": page, "page_size": page_size, "total": total}


@router.post("/datasets", status_code=status.HTTP_201_CREATED)
async def create_evaluation_dataset(
    payload: EvaluationDatasetCreate,
    db: DatabaseSession,
    user: dict = admin_required,
):
    dataset = await EvaluationService(db).create_dataset(
        payload.kb_id,
        payload.name,
        payload.description,
        _operator_id(user),
    )
    await db.commit()
    return EvaluationService.dataset_out(dataset)


@router.get("/datasets/{dataset_id}")
async def get_evaluation_dataset(dataset_id: str, db: DatabaseSession, _user: dict = admin_required):
    return EvaluationService.dataset_out(await EvaluationService(db).get_dataset(dataset_id))


@router.put("/datasets/{dataset_id}")
async def update_evaluation_dataset(
    dataset_id: str,
    payload: EvaluationDatasetUpdate,
    db: DatabaseSession,
    _user: dict = admin_required,
):
    dataset = await EvaluationService(db).update_dataset(
        dataset_id,
        name=payload.name,
        description=payload.description,
    )
    await db.commit()
    return EvaluationService.dataset_out(dataset)


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_evaluation_dataset(dataset_id: str, db: DatabaseSession, _user: dict = admin_required):
    await EvaluationService(db).delete_dataset(dataset_id)
    await db.commit()


@router.post("/datasets/{dataset_id}/import")
async def import_evaluation_dataset(
    dataset_id: str,
    db: DatabaseSession,
    _user: dict = admin_required,
    file: UploadFile = File(..., description="JSONL 文件"),
    mode: str = Query(
        default="replace",
        pattern="^(replace|append)$",
        description="replace=全量替换（默认，历史行为）；append=追加（badcase 回流）",
    ),
):
    content = (await file.read()).decode("utf-8-sig")
    count = await EvaluationService(db).import_jsonl(dataset_id, content, mode=mode)
    await db.commit()
    return {"dataset_id": dataset_id, "imported": count, "mode": mode, "status": "ready"}


@router.get("/datasets/{dataset_id}/items")
async def list_evaluation_items(
    dataset_id: str,
    db: DatabaseSession,
    _user: dict = admin_required,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
):
    items, total = await EvaluationService(db).list_items(dataset_id, page=page, page_size=page_size)
    return {"items": items, "page": page, "page_size": page_size, "total": total}


@router.post("/datasets/{dataset_id}/generate")
async def generate_benchmark_dataset(
    dataset_id: str,
    payload: BenchmarkGenerateRequest,
    db: DatabaseSession,
    _user: dict = admin_required,
):
    from app.tasks.evaluation import generate_benchmark_dataset as generate_task

    service = EvaluationService(db)
    dataset = await service.get_dataset(dataset_id)
    await service.reset_dataset_items(dataset_id)
    metadata = dict(dataset.build_metadata or {})
    metadata.update(
        {
            "status": "queued",
            "testset_size": payload.testset_size,
            "max_chunks": payload.max_chunks,
            "num_personas": payload.num_personas,
            "completed_count": 0,
            "error_message": None,
        }
    )
    dataset.build_metadata = metadata
    await db.commit()
    task = generate_task.delay(
        dataset_id=dataset_id,
        testset_size=payload.testset_size,
        max_chunks=payload.max_chunks,
        num_personas=payload.num_personas,
    )
    metadata["celery_task_id"] = task.id
    dataset.build_metadata = metadata
    await db.commit()
    return {
        "dataset_id": dataset_id,
        "task_type": "generate_benchmark_dataset",
        "celery_task_id": task.id,
        "status": "queued",
        "testset_size": payload.testset_size,
        "max_chunks": payload.max_chunks,
        "num_personas": payload.num_personas,
    }


@router.post("/runs")
async def create_evaluation_run(
    payload: EvaluationRunCreate,
    db: DatabaseSession,
    user: dict = admin_required,
):
    from app.tasks.evaluation import run_evaluation as run_task

    service = EvaluationService(db)
    run = await service.create_run(
        payload.dataset_id,
        payload.name,
        payload.retrieval_config,
        created_by=_operator_id(user),
    )


    frozen = run_task.freeze(run_id=run.run_id)
    run.celery_task_id = getattr(frozen, "id", frozen)
    await db.commit()
    return {
        "run_id": run.run_id,
        "name": run.name,
        "kb_id": run.kb_id,
        "dataset_id": run.dataset_id,
        "celery_task_id": run.celery_task_id,
        "status": "queued",
    }


@router.get("/runs")
async def list_evaluation_runs(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = Query(default=None, max_length=80),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    runs, total = await EvaluationService(db).list_runs(kb_id, page=page, page_size=page_size)
    return {"runs": runs, "page": page, "page_size": page_size, "total": total}


@router.get("/runs/{run_id}")
async def get_evaluation_run(run_id: str, db: DatabaseSession, _user: dict = admin_required):
    return EvaluationService.run_out(await EvaluationService(db).get_run(run_id))


@router.get("/runs/{run_id}/progress")
async def evaluation_run_progress(run_id: str, db: DatabaseSession, _user: dict = admin_required):
    return await EvaluationService(db).run_progress(run_id)


@router.get("/runs/{run_id}/results")
async def evaluation_run_results(
    run_id: str,
    db: DatabaseSession,
    _user: dict = admin_required,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=100, ge=1, le=200),
):
    return await EvaluationService(db).run_results(run_id, page=page, page_size=page_size)


@router.get("/runs/{run_id}/export")
async def export_evaluation_run(
    run_id: str,
    db: DatabaseSession,
    _user: dict = admin_required,
    format: str = Query(default="json", pattern="^(json|jsonl)$"),
):
    result = await EvaluationService(db).run_results(run_id, page=1, page_size=10000)
    if format == "jsonl":
        content = "".join(
            f"{json.dumps(item, ensure_ascii=False, separators=(',', ':'), default=str)}\n"
            for item in result["items"]
        )
        return Response(
            content=content,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="evaluation-{run_id}.jsonl"'},
        )
    return {
        "run": result["run"],
        "items": result["items"],
        "total": result["total"],
    }


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_evaluation_run(run_id: str, db: DatabaseSession, _user: dict = admin_required):
    await EvaluationService(db).delete_run(run_id)
    await db.commit()


def _operator_id(user: dict) -> str | None:
    value = user.get("sub") or user.get("uid") or user.get("username")
    return str(value) if value else None
