"""
Demo Mode Router — works offline without Redis/MySQL/Milvus/Claude API key.

Uses mock data and simulated routing to demonstrate the full pipeline:
  BERT Classifier → Redis (mock) → MySQL (mock) → Milvus RAG (mock) → LLM (mock)

All mock answers display clearly which route was taken and why.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.core.exceptions import EmptyQuestionError
from app.core.logging import get_logger
from app.services.reranker.bge_reranker import ChunkResult

logger = get_logger(__name__)

# ── Mock Q&A Data ──────────────────────────────────────────────

MOCK_REDIS_QA = {
    "公司年假政策是什么？": "【Redis 缓存命中】根据公司规定，员工入职满1年后享有5天带薪年假，满3年后每年递增1天，最高不超过15天。年假需提前1周在OA系统中申请。",
    "如何申请请假？": "【Redis 缓存命中】请假流程：1. 登录OA系统（oa.company.com）；2. 进入「考勤管理」→「请假申请」；3. 选择请假类型；4. 填写起止时间；5. 提交申请。",
    "如何重置公司VPN密码？": "【Redis 缓存命中】VPN密码重置：访问IT自助服务平台（it.company.com）→「密码管理」→验证身份→设置新密码。新密码5分钟内生效。",
    "如何预订会议室？": "【Redis 缓存命中】打开企业微信或OA系统 →「会议室预订」→选择日期和时间→筛选会议室→填写会议主题→确认预订。每个会议室每天最多预订4小时。",
}

MOCK_MYSQL_QA = {
    "公司食堂的开放时间是什么？": "【MySQL 标准库命中】食堂营业时间：早餐 7:30-9:00；午餐 11:30-13:30；晚餐 17:30-19:00。食堂位于B1层，员工可刷工卡消费，每月餐补500元。",
    "公司邮箱空间满了怎么办？": "【MySQL 标准库命中】1. 清理「已删除邮件」文件夹；2. 删除大附件邮件；3. 将重要附件保存到公司云盘；4. 联系IT申请扩容（默认10GB）。",
}

MOCK_MILVUS_DOCS = {
    "差旅费用": "【Milvus 向量检索 + RAG】差旅报销流程：出差前在OA提交申请→保管所有票据→结束后5个工作日内填写报销单→部门负责人→财务部逐级审批→3个工作日内打款。国内差旅住宿不超过500元/晚，餐补100元/天。",
    "数据安全": "【Milvus 向量检索 + RAG】公司数据安全管理要求：1. 数据分为公开、内部、机密、绝密四级；2. 机密级以上需双因素认证；3. 禁止使用个人邮箱传输工作文件；4. 办公电脑须安装DLP系统。",
    "合同审批": "【Milvus 向量检索 + RAG】合同审批流程：经办人起草合同→ERP系统提交→部门负责人→法务部→财务部→分管副总（<50万）或总经理（≥50万）→行政部盖章→归档。一般需3-7个工作日。",
    "产品发布": "【Milvus 向量检索 + RAG】产品上线标准流程：开发完成并通过测试→提交测试报告→产品经理签署上线确认书→运维检查→在发布窗口（周二/四 20:00-23:00）执行上线→冒烟测试→发送上线通告。",
    "项目管理": "【Milvus 向量检索 + RAG】项目管理规范：所有项目须使用公司指定项目管理工具进行跟踪。项目立项需提交项目章程，经PMO审批后启动。每周提交项目周报，关键里程碑需进行评审。",
}


def _find_mock_answer(question: str, question_type: str) -> tuple[str, str, list]:
    """Search through mock data and return (answer, route, sources)."""
    q_lower = question.lower().strip()

    # 1. Redis exact match
    for k, v in MOCK_REDIS_QA.items():
        if k.lower() in q_lower or q_lower in k.lower():
            return v, "redis", []

    # 2. MySQL match
    for k, v in MOCK_MYSQL_QA.items():
        if k.lower() in q_lower or q_lower in k.lower():
            return v, "mysql", []

    # 3. If professional → try Milvus mock
    if question_type == "professional":
        for k, v in MOCK_MILVUS_DOCS.items():
            if k in q_lower:
                return v, "milvus", [
                    {
                        "document_id": 1,
                        "chunk_index": 0,
                        "source": f"企业知识库文档 - {k}",
                        "relevance": 0.92,
                        "preview": v[:150] + "...",
                    }
                ]

        # Professional question without mock hit → return signal to use real LLM
        return "__USE_REAL_LLM__", "milvus", []

    # 4. General question → use real LLM if available
    return "__USE_REAL_LLM__", "llm_direct", []


# ── Simple keyword classifier (no ML model needed) ─────────────

PROFESSIONAL_KEYWORDS = [
    "合同", "审批", "报销", "数据安全", "合规", "发布", "上线", "安全",
    "制度", "管理", "流程", "政策", "标准", "规范", "预算", "审计",
    "项目", "技术", "架构", "运维", "开发", "测试", "产品", "设计",
    "财务", "税务", "法务", "合规", "人力资源政策", "薪酬",
]

GENERAL_KEYWORDS = [
    "食堂", "餐厅", "午饭", "晚饭", "早餐", "饭卡", "餐补",
    "会议室", "停车", "班车", "交通", "加班", "年假", "请假",
    "VPN", "密码", "邮箱", "WiFi", "打印", "电脑", "网络",
    "入职", "离职", "工牌", "门禁", "健身", "体检",
]


def _classify_by_keywords(question: str) -> tuple[str, float]:
    """Simple rule-based classifier — works offline without ML model."""
    p_score = sum(1 for kw in PROFESSIONAL_KEYWORDS if kw in question)
    g_score = sum(1 for kw in GENERAL_KEYWORDS if kw in question)

    total = p_score + g_score
    if total == 0:
        # Default: check question length (longer questions tend to be professional)
        if len(question) > 30:
            return "professional", 0.65
        return "general", 0.60

    if p_score > g_score:
        return "professional", min(0.95, 0.5 + (p_score - g_score) * 0.15)
    elif g_score > p_score:
        return "general", min(0.95, 0.5 + (g_score - p_score) * 0.15)
    else:
        return "general", 0.55


def _build_fallback_answer(question: str, question_type: str, error_detail: str = "") -> str:
    """Build a fallback answer when LLM call fails."""
    error_note = f"\n\n⚠️ 错误详情: {error_detail}" if error_detail else ""
    return f"""【演示模式 — 回答占位】

您的提问 "{question[:60]}..." 被分类为{'专业业务问题' if question_type == 'professional' else '通用日常问题'}。{error_note}

💡 系统当前处于演示模式（MySQL/Redis/Milvus 未启动），无法执行完整检索链路。
如已配置 LLM_API_KEY，请检查 API 是否可达、Key 是否有效。"""


# ── Demo Query Router ──────────────────────────────────────────

@dataclass
class QueryResult:
    query_id: str
    question: str
    answer: str
    question_type: str
    route: str
    found_in: Optional[str]
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: Optional[float] = None
    response_time_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)


class DemoRouter:
    """Demo router that works without ANY external services.

    Uses mock data + keyword-based classification to simulate
    the full Redis → MySQL → Milvus → LLM pipeline.
    """

    async def route(
        self,
        question: str,
        session_id: str | None = None,
        max_results: int = 5,
    ) -> QueryResult:
        if not question or not question.strip():
            raise EmptyQuestionError()

        question = question.strip()
        query_id = str(uuid.uuid4())
        t0 = time.perf_counter()

        # Step 1: Classify
        question_type, confidence = _classify_by_keywords(question)

        # Simulate pipeline latency
        logger.info(
            "[Demo] Question received",
            query_id=query_id,
            type=question_type,
            preview=question[:60],
        )

        # Step 2-4: Mock retrieval + generation
        answer, route, sources = _find_mock_answer(question, question_type)

        # If mock didn't have an answer, try real LLM (DeepSeek)
        if answer == "__USE_REAL_LLM__":
            try:
                from app.services.llm.client import get_llm_client, LLMError
                llm = get_llm_client()
                if llm.api_key:
                    logger.info("[Demo] Using real LLM for answer", provider=llm.provider)
                    try:
                        if question_type == "professional":
                            gen_result = await llm.generate_direct_answer(
                                question,
                                system_prompt="你是一个专业的企业内部问答助手。请基于你的知识回答以下专业问题。当前为演示模式，数据库未连接。",
                            )
                        else:
                            gen_result = await llm.generate_direct_answer(
                                question,
                                system_prompt="你是一个友好的企业内部助手，帮助员工解答日常办公问题。当前为演示模式。",
                            )

                        answer = f"{gen_result.text}\n\n---\n🤖 由 {llm.provider}/{gen_result.model} 生成 · 演示模式"
                        token_usage = {
                            "prompt_tokens": gen_result.prompt_tokens,
                            "completion_tokens": gen_result.completion_tokens,
                            "mode": "demo+lite_llm",
                        }
                    except LLMError as llm_err:
                        logger.error("[Demo] LLM call failed", error=str(llm_err))
                        answer = _build_fallback_answer(question, question_type, str(llm_err))
                        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "mode": "demo"}
                    except Exception as api_err:
                        logger.error("[Demo] Unexpected LLM error", error=str(api_err))
                        answer = _build_fallback_answer(question, question_type, str(api_err))
                        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "mode": "demo"}
                else:
                    logger.warning("[Demo] No API key available")
                    answer = _build_fallback_answer(question, question_type, "未配置 LLM_API_KEY")
                    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "mode": "demo"}
            except ImportError as ie:
                logger.error("[Demo] Import error", error=str(ie))
                answer = _build_fallback_answer(question, question_type, f"缺少依赖: {ie}")
                token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "mode": "demo"}
            except Exception as e:
                logger.error("[Demo] Failed to init LLM", error=str(e))
                answer = _build_fallback_answer(question, question_type, str(e))
                token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "mode": "demo"}
        else:
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "mode": "demo"}

        response_time_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "[Demo] Answer ready",
            query_id=query_id,
            route=route,
            time_ms=f"{response_time_ms:.0f}",
        )

        return QueryResult(
            query_id=query_id,
            question=question,
            answer=answer,
            question_type=question_type,
            route=route,
            found_in=route,
            sources=sources,
            confidence=confidence,
            response_time_ms=round(response_time_ms, 1),
            token_usage=token_usage,
        )


# Global instance
_demo_router: Optional[DemoRouter] = None


def get_demo_router() -> DemoRouter:
    global _demo_router
    if _demo_router is None:
        _demo_router = DemoRouter()
    return _demo_router
