from elasticsearch import AsyncElasticsearch

from app.core.config import get_settings

settings = get_settings()



es_client = AsyncElasticsearch(
    hosts=[settings.es_host],
    basic_auth=(settings.es_user, settings.es_password),
)
es_client._verified_elasticsearch = True


def get_es() -> AsyncElasticsearch:
    return es_client
