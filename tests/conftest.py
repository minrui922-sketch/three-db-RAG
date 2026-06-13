"""
Pytest configuration and shared fixtures for the RAG Q&A system tests.
"""

import asyncio
import sys
from pathlib import Path
from typing import AsyncGenerator

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_questions():
    """Sample questions for testing classification and retrieval."""
    return {
        "general_1": "今天食堂有什么菜？",
        "general_2": "如何连接公司WiFi？",
        "general_3": "会议室怎么预订？",
        "professional_1": "项目合同金额超过50万的审批流程是什么？",
        "professional_2": "公司数据安全管理规定有哪些要求？",
        "professional_3": "产品上线发布需要经过哪些测试阶段？",
    }


@pytest.fixture
def sample_chinese_text():
    """Sample Chinese document text for chunker tests."""
    return """
第一章 总则

第一条 为规范公司内部管理，提高工作效率，特制定本制度。

第二条 本制度适用于公司全体员工，包括正式员工、试用期员工及外包人员。

第二章 考勤管理

第三条 公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。

第四条 员工每日工作时间不少于8小时，每周不少于40小时。

第五条 迟到或早退超过30分钟计为半天事假。

第三章 请假制度

第六条 员工请假须提前在OA系统提交申请。

第七条 年假需提前3个工作日申请，事假需提前1个工作日申请。

第八条 病假需在当日9:00前电话通知直属上级，并在3个工作日内补交医院证明。

第四章 加班管理

第九条 加班需经部门负责人书面审批。

第十条 工作日加班超过2小时的，可报销晚餐费用。

第十一条 法定节假日加班按国家规定支付加班费。
"""
