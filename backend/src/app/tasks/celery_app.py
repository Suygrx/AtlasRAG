import redis as _redis_lib

from celery import Celery

from app.core.config import get_settings






_redis_connection_init = _redis_lib.connection.Connection.__init__
_redis_pool_init = _redis_lib.connection.ConnectionPool.__init__


def _resp2_connection_init(self, *args, **kwargs):
    kwargs.setdefault("protocol", 2)
    _redis_connection_init(self, *args, **kwargs)


def _resp2_pool_init(self, *args, **kwargs):
    kwargs.setdefault("protocol", 2)
    _redis_pool_init(self, *args, **kwargs)


_redis_lib.connection.Connection.__init__ = _resp2_connection_init
_redis_lib.connection.ConnectionPool.__init__ = _resp2_pool_init

settings = get_settings()

celery_app = Celery(
    "atlasrag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,





    task_default_queue="pipeline",
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,





    task_soft_time_limit=3600,
    task_time_limit=3900,


    task_annotations={
        "tasks.parse_document": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.ingest_document": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.extract_entities": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.graph_vector_index": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.annotate_document_metadata": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.annotate_chunks": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.run_evaluation": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.generate_benchmark_dataset": {"soft_time_limit": 7200, "time_limit": 7500},
        "tasks.build_image_index": {"soft_time_limit": 7200, "time_limit": 7500},
    },


    imports=[
        "app.tasks.knowledge",
        "app.tasks.metadata",
        "app.tasks.evaluation",
        "app.tasks.graph",
        "app.tasks.memory",
        "app.tasks.intake_checkpoint",
    ],
)

celery_app.conf.beat_schedule = {
    "sync-metadata-changes": {
        "task": "tasks.sync_metadata_changes",
        "schedule": 60,
    },



    "reconcile-stuck-document-tasks": {
        "task": "tasks.reconcile_stuck_documents",
        "schedule": 120,
    },

    "reconcile-stuck-evaluation-tasks": {
        "task": "tasks.reconcile_stuck_evaluation_tasks",
        "schedule": 120,
    },

    "reconcile-common-kb-imports": {
        "task": "tasks.reconcile_common_kb_imports",
        "schedule": 300,
    },

    "cleanup-orphan-upload-objects": {
        "task": "tasks.cleanup_orphan_upload_objects",
        "schedule": 900,
    },

    "purge-expired-memories": {
        "task": "tasks.purge_expired_memories",
        "schedule": 86400,
    },


    "sweep-intake-checkpoints": {
        "task": "tasks.sweep_intake_checkpoints",
        "schedule": settings.intent_confirm_sweep_interval_seconds,
    },

    "sweep-chat-threads": {
        "task": "tasks.sweep_chat_threads",
        "schedule": 6 * 3600,
    },
}


