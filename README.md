# Enterprise RAG Q&A System

企业内部RAG问答系统 — **双知识库分级匹配 + RAG增强检索**

## 架构概览

```
用户提问 → BERT分类器(通用/专业) → Redis缓存 → MySQL标准库 → Milvus向量RAG → LLM回答
```

### 三层知识库架构

| 层级 | 存储 | 功能 | 延迟 |
|------|------|------|------|
| L1 | **Redis** | 高频问答缓存，快速命中日常咨询 | ~1ms |
| L2 | **MySQL** | 标准问答库，结构化匹配常见问题 | ~10ms |
| L3 | **Milvus** | 向量RAG库，语义检索非结构化文档 | ~50ms+ |

### 问题分类

- **通用日常问题**：无需向量检索，Redis/MySQL命中或LLM直接回答
- **专业业务问题**：BGE M3嵌入 → Milvus向量检索 → Rerank重排序 → LLM+RAG生成

## 快速开始

### 1. 环境准备

```bash
# Python 3.10+
python --version

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env 填入必要的密钥
```

关键配置：
- `ANTHROPIC_API_KEY` - Claude API 密钥（必需）
- `MYSQL_PASSWORD` - MySQL密码
- `REDIS_PASSWORD` - Redis密码

### 3. 启动基础设施

```bash
# 启动所有服务（MySQL + Redis + Milvus + etcd + MinIO）
docker compose --profile full up -d

# 仅启动基础设施（不含app）
docker compose --profile infra up -d
```

### 4. 初始化数据库

```bash
# 创建MySQL表
python scripts/init_db.py

# 导入示例Q&A数据
python scripts/seed_qa_pairs.py
```

### 5. 导入文档

```bash
# 批量导入文档目录
python scripts/ingest_documents.py --dir ./sample_docs/

# 导入单个文件
python scripts/ingest_documents.py --file document.pdf
```

### 6. 启动应用

```bash
# 开发模式
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 或使用 Docker
docker compose --profile full up -d
```

访问 http://localhost:8000/docs 查看API文档。

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/query` | 主问答接口 |
| POST | `/api/v1/query/stream` | 流式问答（SSE） |
| GET | `/api/v1/query/{id}` | 查询历史记录 |
| POST | `/api/v1/documents/upload` | 上传文档 |
| POST | `/api/v1/documents/ingest` | 触发文档索引 |
| GET | `/api/v1/documents` | 文档列表 |
| DELETE | `/api/v1/documents/{id}` | 删除文档 |
| POST | `/api/v1/admin/qa-pairs` | 添加问答对 |
| POST | `/api/v1/admin/feedback` | 提交反馈 |
| GET | `/api/v1/admin/stats` | 系统统计 |
| GET | `/api/v1/health` | 健康检查 |

### 使用示例

```bash
# 提问
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "公司年假政策是什么？"}'

# 上传文档
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "files=@employee_handbook.pdf"
```

## 项目结构

```
app/
├── main.py              # FastAPI入口
├── api/                 # API端点
│   ├── deps.py          # 依赖注入
│   └── v1/              # v1版本
├── core/                # 核心配置
├── db/                  # 数据库连接
├── models/              # 数据模型
│   ├── sql/             # SQLAlchemy ORM
│   └── pydantic/        # Pydantic schemas
├── services/            # 业务服务
│   ├── classifier/      # BERT分类器
│   ├── embedding/       # BGE M3嵌入
│   ├── reranker/        # BGE重排序
│   ├── llm/             # LLM客户端
│   ├── router/          # 查询路由
│   ├── retriever/       # 检索引擎
│   └── ingestion/       # 文档索引
└── utils/               # 工具函数
```

## 关键技术栈

- **Web框架**: FastAPI + Uvicorn
- **数据库**: MySQL 8.0 (async), Redis 7, Milvus 2.4
- **嵌入模型**: BAAI/bge-m3 (1024-dim)
- **分类模型**: bert-base-chinese (fine-tuned)
- **重排序**: BAAI/bge-reranker-v2-m3
- **LLM**: Anthropic Claude API
- **文档解析**: PyMuPDF, python-docx

## 运行测试

```bash
# 单元测试
pytest tests/unit/ -v

# 集成测试（需要运行的服务）
pytest tests/integration/ -v

# 所有测试
pytest tests/ -v

# 覆盖率
pytest tests/ --cov=app --cov-report=html
```

## 同步与维护

```bash
# 同步Redis高频缓存与MySQL
python scripts/sync_redis_mysql.py

# 性能基准测试
python scripts/benchmark.py --iterations 5

# 训练BERT分类器
python scripts/train_bert_classifier.py --data training_data.json --output models/bert_classifier/
```

## 性能指标

| 路由 | 目标延迟 |
|------|----------|
| Redis命中 | < 50ms |
| MySQL命中 | < 200ms |
| Milvus RAG | < 2000ms |
| LLM直接 | < 1500ms |

## License

Internal use only.
