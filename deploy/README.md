# AtlasRAG Docker Compose 部署指南

适用于全新测试/演示环境，保留原来的 FastAPI、React、Celery 和数据库结构。这里的“一键”指应用及存储服务编排，不包含模型权重、GPU 推理服务或现成语料。

## 1. 准备工作

- Linux、Windows + Docker Desktop（Linux containers）或 macOS；Docker Engine + Compose v2。
- 推荐至少 8 GB 内存（不含模型服务）、4 核 CPU、20 GB 可用磁盘；根据数据量增加资源。Elasticsearch 需要足够的虚拟内存映射，例如 Linux 上执行 `sudo sysctl -w vm.max_map_count=262144`。
- 基础依赖自动启动：PostgreSQL 16、Redis 7.4、Qdrant 1.12、Elasticsearch 8.16、Neo4j 5.26、MinIO、FastAPI、两个 Celery worker、Celery beat、Nginx，以及一次性初始化容器。
- 提前准备 OpenAI 兼容 LLM 和 1024 维文本 embedding（默认 BGE-M3）服务。默认端点是宿主机；Linux 上这些服务需绑定 Docker 网桥可达的地址，而不是仅绑定宿主机的 127.0.0.1。可改为自己的内网/云服务，仅传入有权发送的测试文档。
- Reranker 的接口为 `POST /rerank`；Embedding 为 `POST /v1/embeddings`；LLM 为 OpenAI 兼容的 `/v1/chat/completions`。默认 embedding 维数固定为 1024，不要直接切换不同维数的模型。Compose 中 EMBEDDING_API_KEY、RERANKER_API_KEY 默认留空并与 LLM_API_KEY 隔离；若模型服务要求认证则分别设置。原本非 Compose 的旧配置未显式设置这些字段时保持兼容。其他可选模型（VLM/评测）仍可能复用 LLM_API_KEY，请仅配置受信任的端点。
- 文档用 `.txt` 或 `.md` 可绕过 MinerU。PDF/图片解析需要另行部署符合项目 MinerU API 契约的服务，图像问答需要 VLM。镜像不包含这些可选模型，也不代表它们已经测通。

## 2. 生成环境变量

从仓库根目录执行：

```bash
python3 deploy/init_env.py
```

Windows 可用 `python deploy/init_env.py`。输入符合应用登录规则的手机号（只用于本地登录，不会发送短信），脚本生成随机管理员密码、JWT 密钥、数据库和 MinIO 密钥，保存到被 Git 忽略的根目录 `.env`。不覆盖现有文件。

打开 `.env`，配置 LLM、Embedding、Reranker 地址和模型名；同一模型服务必须使用受信任的端点。管理员密码在本地查看，不要提交或粘贴到公开日志。生产环境请妥善保管并定期更换密钥。默认 Web 仅监听 127.0.0.1:18080，数据库、Redis、向量库和对象存储不发布宿主机端口。

## 3. 构建并启动

MinIO Community 旧镜像已无法稳定匿名拉取，因此配置默认从 [官方 MinIO 发布版本](https://github.com/minio/minio/releases/tag/RELEASE.2025-10-15T17-29-55Z) 编译并生成本地镜像（首次构建较慢）。不使用来路不明的镜像。该版本用于本地演示；生产请自行评估后续安全维护及兼容 S3 服务。

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps -a
docker compose logs -f init api worker worker-light
```

等待 init 退出码为 0，API 健康检查通过。init 先等待存储就绪再运行 Alembic，创建第一个超级管理员；重复启动不会修改已有管理员密码。旧数据库有管理员时，必须使用该管理员手机号，脚本不会自动替换/提升账号。初次在 Compose 以外启动时，在迁移后通过环境变量 ADMIN_PHONE / ADMIN_PASSWORD 调用 `python -c "import asyncio; from deploy_init import bootstrap; asyncio.run(bootstrap())"`（从 backend 目录，在已安装项目依赖的环境中执行）。

访问 http://127.0.0.1:18080/atlasrag/ ，使用 .env 中的管理员账号登录。

Nginx 把 `/atlasrag/api/` 转发到内部 API 的 `/api/`，支持 SSE 流式回复、上传及前端路由回退。默认 MinIO 不直接暴露，原文件预览走后端授权接口；生产若需直连预签名，可单独设置受信任的 S3 域名并配置 HTTPS/CORS。

在服务器上默认可用 SSH 转发（例如 `ssh -L 18080:127.0.0.1:18080 user@server`）。如果要公网开放，请增加域名、TLS、身份认证及合理的请求大小/超时策略，再配置 BIND_HOST。不要把内部数据服务暴露到公网。

## 4. 验收

只有在新建测试实例（或明确允许写入测试数据的实例）上执行：

```bash
curl -fsS http://127.0.0.1:18080/health
docker compose run --rm --no-deps init python deploy_smoke.py
```

脚本真实调用应用接口，创建唯一命名的管理员可见测试知识库，上传虚构 Markdown，等待解析，审核，构建索引，然后分别验证关键词、向量、混合检索能召回原文，并检查问答输出中的随机编号与原文引用。测试库留在系统中供检查；可在管理端手动删除。脚本不读取原有文档，也不会删除已有数据。

- 没有模型端点时运行 `docker compose run --rm --no-deps init python deploy_smoke.py --storage-only`，只检查健康、登录、创建库、上传、解析、审核。
- `--retrieval-only` 测试到索引和检索，不测 LLM 回答。仓库 CI 的 embedding stub 返回固定 1024 维向量，只验证接入链路，不代表语义召回准确率。真实效果须接入模型执行完整验收。
- 完整验收通过只表明一个合成问答可用，不是准确率基准。还应在实际业务样本上人工检查答对、答错、响应失败和无依据回答情况。

## 5. 排查及维护

```bash
docker compose logs --tail 100 init
docker compose logs --tail 100 api worker worker-light
docker compose ps -a
docker compose restart api worker worker-light beat
docker compose down             # 保留命名卷
```

- init 未完成：检查 PostgreSQL / Neo4j 健康检查、ES 启动日志、Qdrant/MinIO readiness；确认管理员手机号合法、密码至少 8 位且含字母数字。
- 登录失败：先确认 init exit 0；已有实例的密码不会因修改 .env 而自动重置。
- 解析正常、索引失败：检查 Embedding URL/模型维度、Qdrant、ES 和 pipeline worker；如使用宿主机推理，检查服务监听地址。
- 问答失败或无引用：先单独检查检索通过，再检查 LLM 端点及模型，不能只凭 HTTP 200 判断正确。
- 定期备份 PostgreSQL、MinIO、Qdrant、ES、Neo4j 的持久卷。不要在需要保留数据的环境执行 `docker compose down -v`。
- 初次管理员生成改变只作用于全新安装：原有迁移中的固定账号已改为初始化时显式配置，现有已完成迁移的数据库不重写。
