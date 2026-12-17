# AtlasRAG

面向自有文档的知识库问答系统。支持文档解析与分块、全文与向量检索、知识图谱、多轮问答和引用溯源。前端使用 React 和 TypeScript，后端使用 FastAPI。

本仓库仅提供应用源码和数据库迁移，不含预置语料、模型权重、评测集或生产部署配置。请使用自己有权处理的文档。

## 本地开发

使用 Python 3.11+ 和 Node.js 22.12+。准备 PostgreSQL 和 Redis，按所用功能配置 Elasticsearch、Qdrant、Neo4j、MinIO 及模型服务。配置字段见 [Settings](backend/src/app/core/config.py)。在 backend/.env 中设置 SECRET_KEY、数据库连接参数及模型端点，替换所有示例密码。使用外部模型前请确认文档内容可发送至该服务。

在已激活的 Python 虚拟环境中启动 API。

```sh
cd backend
python -m pip install -e .
alembic upgrade head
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
