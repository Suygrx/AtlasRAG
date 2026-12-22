"""Smoke test against an isolated AtlasRAG deployment using synthetic documents.

It creates a uniquely named test knowledge base and leaves it for inspection;
no existing knowledge base/document is overwritten. Run only on a test stack.
"""
import argparse
import os
import time
import uuid

import httpx

def wait_document(client, path, target, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = call(client, "GET", path)
        if row["parse_status"] == target:
            return row
        if row["parse_status"] == "failed" or row.get("status") == "failed":
            raise RuntimeError(f"Document processing failed: {row.get('error_message') or row['parse_status']}")
        time.sleep(3)
    raise TimeoutError(f"{target} not reached in {timeout}s: {path}")

def call(client, method, path, **kwargs):
    res = client.request(method, path, **kwargs)
    if not res.is_success:
        # Avoid printing request bodies or authorization header.
        raise RuntimeError(f"{method} {path} returned {res.status_code}: {res.text[:500]}")
    return res.json() if res.content else None

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def run(base, phone, password, timeout, storage_only, retrieval_only):
    suffix = uuid.uuid4().hex[:10]
    topic = "AtlasRAGTest" + suffix
    answer = "CODE-" + uuid.uuid4().hex[:12].upper()
    filename = topic + ".md"
    document = f"# {topic} 虚构测试资料\n\n{topic} 是一个仅用于部署验收的虚构项目。项目验收编号为 {answer}。该编号是本次测试的唯一编号。\n"
    root = base.rstrip("/")
    with httpx.Client(base_url=root + "/api/v1/", timeout=120, trust_env=False) as client:
        health = httpx.get(root.removesuffix("/atlasrag") + "/health", timeout=10, trust_env=False)
        require(health.is_success and health.json()["status"] == "ok", "API liveness failed")
        login = call(client, "POST", "auth/login", json={"phone": phone, "password": password})
        client.headers["Authorization"] = "Bearer " + login["access_token"]
        print("PASS health + login", flush=True)
        kb = call(client, "POST", "admin/knowledge/databases", json={
            "name": topic, "description": "Synthetic deployment test", "share_config": {"access_level": "admin"}})
        kb_id = kb["kb_id"]
        print(f"Created test KB {kb_id}; retained for inspection.", flush=True)
        doc = call(client, "POST", "admin/documents/upload", data={"kb_id": kb_id},
                   files={"file": (filename, document.encode("utf-8"), "text/markdown")})
        doc_id = doc["document_id"]
        doc_path = f"admin/documents/{doc_id}"
        source_path = doc.get("minio_url") or doc.get("path")
        require(source_path, "Upload did not return a stored file path.")
        call(client, "POST", doc_path + "/parse", data={"file_path": source_path, "mode": "txt"})
        wait_document(client, doc_path, "parsed", timeout)
        # The API intentionally refuses to publish documents without the three
        # required L3 human-confirmed metadata fields. This is our own generated
        # fictional test content, so approve only its own review rows.
        not_reviewed = client.post(doc_path + "/review", data={"review_status": "approved"})
        require(not_reviewed.status_code == 409, "Unconfirmed L3 review must be rejected")
        review_queue = call(client, "GET", "admin/metadata/review-queue", params={
            "target_type": "document", "target_id": doc_id, "status": "pending", "page_size": 100})
        pending = {r["field"]: r for r in review_queue["reviews"]
                   if r["target_type"] == "document" and r["target_id"] == doc_id}
        metadata = {
            "authority_level": "unofficial",
            "permission_level": "admin_only",
            "copyright": "虚构合成测试资料，仅用于本次部署验收，不对外传播",
        }
        for field, value in metadata.items():
            require(field in pending, f"Missing L3 review row for {field}")
            call(client, "POST", "admin/metadata/approve", json={
                "review_id": pending[field]["review_id"], "value": value,
                "comment": "仅确认本次生成的合成测试资料"})
        call(client, "POST", doc_path + "/review", data={"review_status": "approved"})
        print("PASS creation + upload + text parse + review", flush=True)
        if storage_only:
            print("Storage-only mode: indexing, retrieval and LLM QA were NOT tested.")
            return
        call(client, "POST", doc_path + "/build-index")
        wait_document(client, doc_path, "indexed", timeout)
        # Each retrieval pathway must independently return the actual indexed document.
        chunk_ids = set()
        for mode in ("keyword", "vector", "hybrid"):
            deadline = time.monotonic() + 45
            while True:
                result = call(client, "GET", "search", params={
                    "q": f"{topic} 项目验收编号", "kb_id": kb_id, "mode": mode,
                    "use_reranker": "false", "fusion_strategy": "rrf", "top_k": 10})
                hits = [r for r in result["results"] if r["document_id"] == doc_id and answer in r["content"]]
                if hits or time.monotonic() >= deadline:
                    break
                time.sleep(2)
            require(hits, f"{mode} search did not retrieve the indexed synthetic fact")
            chunk_ids.update(hit["chunk_id"] for hit in hits)
            print(f"PASS {mode} retrieval", flush=True)
        if retrieval_only:
            print("Retrieval-only mode: actual model QA was NOT tested.")
            return
        qa = call(client, "POST", "user/chat", json={
            "message": f"请根据知识库资料回答：{topic} 的项目验收编号是什么？请列出来源。",
            "agent_type": "admin", "stream": False, "include_citations": True})
        require(answer in qa.get("answer", ""), "QA did not return the synthetic fact")
        require(any(c.get("chunk_id") in chunk_ids or answer in str(c.get("content") or "")
                    for c in qa.get("citations", [])), "QA did not cite the indexed evidence")
        print("PASS grounded RAG QA with citation", flush=True)
        print("All configured smoke stages passed. This is a single synthetic case, not an accuracy benchmark.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://web/atlasrag")
    parser.add_argument("--timeout", type=int, default=600)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--retrieval-only", action="store_true", help="Test indexing and retrieval; skip answer generation")
    selection.add_argument("--storage-only", action="store_true",
                        help="Skip indexing/retrieval/answer generation when model services are unavailable")
    args = parser.parse_args()
    run(args.base, os.environ["ADMIN_PHONE"], os.environ["ADMIN_PASSWORD"], args.timeout, args.storage_only, args.retrieval_only)

if __name__ == "__main__":
    main()
