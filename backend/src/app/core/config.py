from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    app_name: str = "atlasrag-backend"
    app_env: str = "development"
    debug: bool = True



    log_level: str = "INFO"
    secret_key: str = "change-me-in-production"
    access_token_expire_minutes: int = 120
    refresh_token_expire_days: int = 7


    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "atlasrag"
    postgres_password: str = "change-me"
    postgres_db: str = "atlasrag"
    database_pool_size: int = 10
    database_max_overflow: int = 10
    database_pool_timeout_seconds: int = 30
    database_pool_recycle_seconds: int = 1800

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{quote(self.postgres_user, safe='')}:"
            f"{quote(self.postgres_password, safe='')}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


    redis_url: str = "redis://localhost:6379/0"


    qdrant_host: str = "localhost"
    qdrant_port: int = 6333


    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change-me"


    es_host: str = "http://localhost:9200"
    es_user: str = "elastic"
    es_password: str = "change-me"


    minio_endpoint: str = "localhost:9000"
    minio_secure: bool = False
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "atlasrag"


    minio_direct_preview_enabled: bool = True
    minio_public_endpoint: str | None = None
    minio_public_secure: bool | None = None
    document_preview_url_ttl_seconds: int = 3600


    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"


    gpu_vram_min_free_mb: int = 2048
    gpu_vram_check_enabled: bool = True


    gpu_llm_device: int = 2
    gpu_vlm_device: int = 0
    gpu_embedding_device: int = 1
    gpu_reranker_device: int = 1
    gpu_ocr_device: int = 0


    mineru_ocr_max_wait_seconds: int = 3600


    parse_max_retries: int = 3





    graph_extract_concurrency: int = 1


    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "not-needed"
    llm_model: str = "qwen3-32b"


    llm_model_small: str = ""
    llm_model_large: str = ""

    llm_timeout_seconds: int = 120







    llm_fallback_enabled: bool = True
    llm_fallback_total_budget_seconds: float = 30.0
    llm_fallback_attempts_per_model: int = 2





    llm_model_history_requirements: str = "qwen3-32b"


    history_requirements_timeout_seconds: int = 30

    history_requirements_max_input_chars: int = 8000


    llm_context_window_tokens: int = 32768


    llm_output_reserve_tokens: int = 8192





    synthesis_history_per_msg_chars: int = 600
    synthesis_history_full_tail: int = 4




    evidence_payload_slim: bool = True



    session_summary_max_messages: int = 60
    session_summary_per_msg_chars: int = 500
    session_summary_max_input_chars: int = 20000



    llm_thinking_enabled: bool = False





    agent_workflow_mode: str = "active"

    classifier_timeout_seconds: int = 25








    agent_aggregate_graph_mode: str = "off"









    agent_composite_graph_mode: str = "off"







    agent_parallel_graph_mode: str = "off"









    agent_intake_graph_mode: str = "off"






    agent_intent_confirm_mode: str = "off"




    intent_confirm_confidence_threshold: float = 0.75


    intent_confirm_timeout_seconds: int = 20



    intent_confirm_timeout_action: str = "keep_gate_decision"




    intent_confirm_exhausted_action: str = "retrieve_all"


    intent_confirm_resplit_tier: str = "large"


    intent_confirm_checkpoint_ttl_seconds: int = 3600

    intent_confirm_sweep_interval_seconds: int = 300

    intent_confirm_pool_size: int = 4













    agent_synthesis_reflection_mode: str = "off"











    agent_synthesis_reflection_max_rounds: int = 2




    agent_synthesis_reflection_must_fix_only: bool = True

    agent_synthesis_reflection_min_ratio: float = 0.85

    agent_synthesis_reflection_min_draft_chars: int = 120


    agent_synthesis_reflection_critique_timeout: float = 20.0








    agent_synthesis_reflection_revision_timeout: float = 60.0
    agent_synthesis_reflection_revision_budget: float = 90.0

    agent_synthesis_reflection_max_evidence_chars: int = 12000



    agent_synthesis_reflection_replay_chunk_chars: int = 12
    agent_synthesis_reflection_replay_interval_ms: int = 6



    agent_structure_gate_enabled: bool = True





    gate_misroute_timeout_seconds: float = 8.0


    workflow_misroute_timeout_seconds: float = 8.0
    intent_confirm_pool_timeout_seconds: int = 10





    agent_research_enabled: bool = False





    agent_intent_gate: str = "off"



    intent_gate_timeout_seconds: int = 15






    intent_gate_rule_first: bool = True

    autonomous_timeout_seconds: int = 20




    celery_defer_seconds: int = 15





    memory_v2_mode: str = "off"

    memory_v2_collection: str = "memory_embeddings_v2"

    memory_v2_top_k: int = 5

    memory_v2_type_quota: str = "3,1,1"

    memory_v2_routing_enabled: bool = False


    memory_v2_half_life_days: str = "180,30,90"

    memory_v2_procedural_min_recurrence: int = 2

    memory_v2_health_review_enabled: bool = False
    memory_v2_health_review_dry_run: bool = True



    memory_v3_collection: str = "memory_store_v3"


    memory_v3_mode: str = "off"



    chat_shortterm_source: str = "repo"


    chat_thread_ttl_seconds: int = 7 * 24 * 3600





    llm_local_base_url: str = "http://localhost:11434/v1"




    llm_vllm_base_url: str = "http://llm-qwen32b:8000/v1"


    llm_qwen3_thinking_enabled: bool = False




    evaluation_llm_base_url: str = "http://llm-qwen32b:8000/v1"
    evaluation_llm_model: str = "qwen3-32b"


    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_api_key: str = ""



    llm_deepseek_max_tokens: int = 8192
    deepseek_model: str = "deepseek-v4-flash"

    embedding_base_url: str = "http://localhost:8001/v1"
    embedding_model: str = "bge-m3"
    embedding_api_key: str | None = None

    reranker_base_url: str = "http://localhost:8020"
    reranker_model: str = "bge-reranker-v2-m3"
    reranker_api_key: str | None = None





    reranker_timeout_seconds: float = 4.0


    vlm_base_url: str = "http://localhost:8030/v1"
    vlm_model: str = "qwen2.5-vl"


    mineru_api_url: str = "http://localhost:8040"


    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"




    skills_enabled: bool = True

    skills_cache_ttl_seconds: int = 30

    skills_shadow_render_sample_rate: float = 0.1

    skills_model_selection_enabled: bool = True

    skills_selector_timeout_seconds: float = 5.0

    skills_max_selected: int = 3


    skills_rollout_gate_enabled: bool = False

    skills_gate_failopen_threshold: int = 5

    skills_gate_eval_max_age_days: int = 7

    skills_resource_budget: int = 1500

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.llm_api_key if self.embedding_api_key is None else self.embedding_api_key

    @property
    def resolved_reranker_api_key(self) -> str:
        return self.llm_api_key if self.reranker_api_key is None else self.reranker_api_key

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE), env_file_encoding="utf-8"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
