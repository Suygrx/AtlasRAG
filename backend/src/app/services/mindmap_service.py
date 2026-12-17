"""知识导图与示例问题生成服务。"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select

from app.models.knowledge import KnowledgeBase, KnowledgeFile
from app.services.llm_client import LLMAnnotationClient


class MindmapService:
    """维护 knowledge_bases.mindmap / mindmap_file_ids / sample_questions。"""

    def __init__(self, session, *, generator: Any | None = None):
        self.session = session
        self.generator = generator or LLMAnnotationClient()

    async def get_kb(self, kb_id: str) -> KnowledgeBase:
        kb = (
            await self.session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
        ).scalar_one_or_none()
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        return kb

    async def generate(
        self,
        kb_id: str,
        *,
        file_ids: list[str] | None = None,
        incremental: bool = False,
    ) -> dict[str, Any]:
        kb = await self.get_kb(kb_id)
        files = await self._file_meta(kb_id, file_ids)
        stored_ids = set(kb.mindmap_file_ids or [])
        target_ids = [row["file_id"] for row in files]

        if incremental and kb.mindmap and stored_ids:
            removed_ids = stored_ids - set(target_ids)
            base_tree = _prune_tree(kb.mindmap, removed_ids)
            added_files = [row for row in files if row["file_id"] not in stored_ids]
            if added_files:
                tree = await self.generator.merge_mindmap(base_tree, added_files)
                _validate_tree_contract(tree, target_ids)
            else:
                tree = base_tree
            kb.mindmap = tree
            kb.mindmap_file_ids = target_ids
            return {"tree": tree, "file_ids": target_ids}

        tree = await self.generator.generate_mindmap(files)
        _validate_tree_contract(tree, target_ids)
        kb.mindmap = tree
        kb.mindmap_file_ids = target_ids
        return {"tree": tree, "file_ids": target_ids}

    async def get(self, kb_id: str) -> dict[str, Any]:
        kb = await self.get_kb(kb_id)
        return {
            "tree": kb.mindmap or {"name": kb.name, "children": []},
            "file_ids": kb.mindmap_file_ids or [],
        }

    async def diff(self, kb_id: str, *, file_ids: list[str] | None = None) -> dict[str, Any]:
        kb = await self.get_kb(kb_id)
        files = await self._file_meta(kb_id, file_ids)
        current_ids = {row["file_id"] for row in files}
        stored_ids = set(kb.mindmap_file_ids or [])
        added = sorted(current_ids - stored_ids)
        removed = sorted(stored_ids - current_ids)
        tree = _prune_tree(kb.mindmap or {"name": kb.name, "children": []}, set(removed))
        if removed:
            kb.mindmap = tree
            kb.mindmap_file_ids = [value for value in (kb.mindmap_file_ids or []) if value not in set(removed)]
        return {
            "tree": tree,
            "added": [{"file_id": file_id, "name": _file_name(file_id, files)} for file_id in added],
            "removed": removed,
        }

    async def prune_removed_files(self, kb_id: str, removed_file_ids: list[str]) -> bool:
        """从既有导图中移除文件叶子；无导图或无命中时保持幂等。"""
        if not removed_file_ids:
            return False
        kb = await self.get_kb(kb_id)
        removed = set(removed_file_ids)
        stored_ids = [value for value in (kb.mindmap_file_ids or []) if value not in removed]
        if len(stored_ids) == len(kb.mindmap_file_ids or []):
            return False
        kb.mindmap = _prune_tree(kb.mindmap or {"name": kb.name, "children": []}, removed)
        kb.mindmap_file_ids = stored_ids
        return True

    async def generate_sample_questions(
        self,
        kb_id: str,
        *,
        file_ids: list[str] | None = None,
        count: int = 5,
    ) -> list[str]:
        kb = await self.get_kb(kb_id)
        files = await self._file_meta(kb_id, file_ids)
        questions = await self.generator.generate_sample_questions(files, count=count)
        kb.sample_questions = questions
        return questions

    async def _file_meta(self, kb_id: str, file_ids: list[str] | None = None) -> list[dict[str, Any]]:
        stmt = select(KnowledgeFile).where(
            KnowledgeFile.kb_id == kb_id,
            KnowledgeFile.is_folder.is_(False),
        ).order_by(KnowledgeFile.filename)
        if file_ids:
            stmt = stmt.where(KnowledgeFile.file_id.in_(file_ids))
        rows = (
            (await self.session.execute(stmt.limit(20))).scalars().all()
        )
        return [
            {
                "file_id": row.file_id,
                "filename": row.filename,
                "original_filename": row.original_filename,
                "file_type": row.file_type,
                "status": row.status,
            }
            for row in rows
        ]


def _prune_tree(node: dict[str, Any], removed_ids: set[str]) -> dict[str, Any]:
    children = []
    for child in node.get("children") or []:
        if isinstance(child, dict) and child.get("file_id") in removed_ids:
            continue
        pruned = _prune_tree(child, removed_ids) if isinstance(child, dict) else child
        children.append(pruned)
    return {**node, "children": children}


def _file_name(file_id: str, files: list[dict[str, Any]]) -> str:
    return next((row["filename"] for row in files if row["file_id"] == file_id), file_id)


def _validate_tree_contract(tree: dict[str, Any], expected_file_ids: list[str]) -> None:
    actual_ids = _collect_file_ids(tree)
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("知识导图中存在重复文件节点")
    if set(actual_ids) != set(expected_file_ids):
        raise ValueError("知识导图文件节点与输入文件不一致")


def _collect_file_ids(node: dict[str, Any]) -> list[str]:
    ids = [node["file_id"]] if node.get("file_id") else []
    for child in node.get("children") or []:
        if isinstance(child, dict):
            ids.extend(_collect_file_ids(child))
    return ids
