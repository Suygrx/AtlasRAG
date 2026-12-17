from neo4j import AsyncGraphDatabase

from app.core.config import get_settings

settings = get_settings()

neo4j_driver = AsyncGraphDatabase.driver(
    settings.neo4j_uri,
    auth=(settings.neo4j_user, settings.neo4j_password),
)


async def get_neo4j():
    async with neo4j_driver.session() as session:
        yield session
