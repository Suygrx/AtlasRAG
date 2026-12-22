# AtlasRAG

面向自有文档的知识库问答系统。支持文档解析与分块、全文与向量检索、知识图谱、多轮问答和引用溯源。前端使用 React 和 TypeScript，后端使用 FastAPI。

本仓库提供应用源码、数据库迁移及 Compose 部署配置，不含预置语料、模型权重或评测集。请使用自己有权处理的文档。

## Docker Compose 部署

使用 [Docker Compose 部署指南](deploy/README.md) 启动应用、存储服务和独立 Nginx，生成首次管理员配置并进行 RAG 流程验收。推理模型服务需自行提供。

## 本地开发

使用 Python 3.11+ 和 Node.js 22.12+。准备 PostgreSQL 和 Redis，按所用功能配置 Elasticsearch、Qdrant、Neo4j、MinIO 及模型服务。配置字段见 [Settings](backend/src/app/core/config.py)。在 backend/.env 中设置 SECRET_KEY、数据库连接参数及模型端点，替换所有示例密码。使用外部模型前请确认文档内容可发送至该服务。

在已激活的 Python 虚拟环境中启动 API。

```sh
cd backend
python -m pip install -e .
alembic upgrade head
# 全新数据库需要先创建管理员，参见部署指南。
python serve.py
```

在另一个终端启动前端。

```sh
cd frontend
npm ci
npm run dev
```

打开开发服务器的 /atlasrag/ 路径。Vite 将 API 请求代理到本机 8080 端口。异步入库还需运行 Celery worker。生产构建使用 npm run build。

## 许可

[MIT](LICENSE)
