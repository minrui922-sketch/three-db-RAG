#!/usr/bin/env python3
"""
Seed the MySQL and Redis databases with sample Q&A pairs for testing.

Generates Chinese enterprise Q&A pairs covering:
  - HR policies (年假, 请假, 入职)
  - IT support (VPN, 密码, 邮箱)
  - Facilities (会议室, 食堂, 停车)
  - Business procedures (报销, 审批, 合同)
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import reload_settings
from app.db.mysql import init_mysql, close_mysql, get_session_ctx
from app.db.redis import init_redis, close_redis
from app.models.sql.qa_pair import QAPair
from app.services.retriever.redis_retriever import get_redis_retriever

# Sample Q&A pairs for testing
SAMPLE_QA_PAIRS = [
    # General — HR
    {
        "question": "公司年假政策是什么？",
        "answer": "根据公司规定，员工入职满1年后享有5天带薪年假，满3年后每年递增1天，最高不超过15天。年假需提前1周在OA系统中申请，经部门负责人审批后方可休假。未休完的年假可结转至次年3月31日前使用。",
        "category": "general",
        "tags": ["hr", "年假", "休假", "福利"],
        "priority": 1,
    },
    {
        "question": "如何申请请假？",
        "answer": "请假流程：1. 登录公司OA系统（oa.company.com）；2. 进入「考勤管理」→「请假申请」；3. 选择请假类型（年假、事假、病假、婚假等）；4. 填写起止时间和请假事由；5. 提交申请。申请提交后，系统会自动流转至您的直属上级审批，审批通过后即生效。",
        "category": "general",
        "tags": ["hr", "请假", "OA"],
        "priority": 1,
    },
    {
        "question": "新员工入职需要准备什么材料？",
        "answer": "新员工入职需准备以下材料：1. 身份证原件及复印件2份；2. 学历学位证书原件及复印件；3. 一寸白底彩色照片2张；4. 原单位离职证明（应届生不需要）；5. 体检报告（近3个月内）；6. 银行卡（用于发放工资）。入职当天请于9:00到达人力资源部报到。",
        "category": "general",
        "tags": ["hr", "入职", "新员工"],
        "priority": 1,
    },

    # General — IT
    {
        "question": "如何重置公司VPN密码？",
        "answer": "VPN密码重置步骤：1. 访问IT自助服务平台（it.company.com）；2. 点击「密码管理」→「VPN密码重置」；3. 验证身份（使用企业微信扫码或短信验证码）；4. 设置新密码（要求：长度8-16位，包含大小写字母、数字和特殊字符）；5. 确认修改。新密码将在5分钟内生效。如遇到问题，请联系IT帮助台（分机：8888）。",
        "category": "general",
        "tags": ["it", "vpn", "密码"],
        "priority": 1,
    },
    {
        "question": "公司邮箱空间满了怎么办？",
        "answer": "如果邮箱空间不足，建议：1. 清理「已删除邮件」文件夹；2. 删除大附件邮件（可在Outlook中按大小排序查找）；3. 将重要附件保存到公司云盘（cloud.company.com）；4. 清空「垃圾邮件」文件夹。如上述操作后仍不足，可联系IT部门申请扩容，普通员工邮箱默认空间为10GB。",
        "category": "general",
        "tags": ["it", "邮箱", "存储"],
        "priority": 0,
    },

    # General — Facilities
    {
        "question": "如何预订会议室？",
        "answer": "会议室预订方法：1. 打开企业微信或OA系统；2. 进入「会议室预订」应用；3. 选择日期和时间段；4. 筛选合适的会议室（可按楼层、容量筛选）；5. 填写会议主题和参会人数；6. 确认预订。注意：每个会议室每天最多预订4小时，如需延长请提前联系行政部。如临时取消，请在会议开始前30分钟内完成。",
        "category": "general",
        "tags": ["facilities", "会议室", "预订"],
        "priority": 1,
    },
    {
        "question": "公司食堂的开放时间是什么？",
        "answer": "公司食堂营业时间：早餐 7:30-9:00；午餐 11:30-13:30；晚餐 17:30-19:00。食堂位于B1层，提供中餐、面食、沙拉等多种选择。员工可刷工卡消费，每月餐补500元直接充入工卡，不可提现，当月未用完部分可结转至下月。",
        "category": "general",
        "tags": ["facilities", "食堂", "餐饮"],
        "priority": 0,
    },

    # Professional — Finance
    {
        "question": "差旅费用报销的流程和标准是什么？",
        "answer": "差旅报销流程：1. 出差前在OA系统提交「出差申请」，经部门负责人审批；2. 出差期间妥善保管所有票据（交通、住宿、餐饮发票）；3. 出差结束后5个工作日内，在OA「费用报销」模块填写报销单，上传发票照片；4. 提交后由部门负责人→财务部逐级审批；5. 审批通过后，报销款项在3个工作日内打入工资卡。\n\n差旅标准：国内出差住宿不超过500元/晚，餐补100元/天，交通以经济舱/高铁二等座为标准。超出标准部分需自行承担，特殊情况需提前申请特批。",
        "category": "professional",
        "tags": ["finance", "报销", "差旅"],
        "priority": 1,
    },
    {
        "question": "项目合同审批的流程是怎样的？",
        "answer": "合同审批流程如下：1. 经办人起草合同（使用公司标准合同模板或法务审核过的版本）；2. 在ERP系统提交合同审批申请，上传合同电子版；3. 审批链：部门负责人→法务部→财务部→分管副总（合同金额<50万）或总经理（合同金额≥50万）；4. 全部审批通过后，由行政部统一盖章；5. 盖章后的合同正本归档至档案室，副本交经办人保存。整个审批流程一般需要3-7个工作日，建议提前规划。",
        "category": "professional",
        "tags": ["business", "合同", "审批"],
        "priority": 1,
    },

    # Professional — Technical
    {
        "question": "公司数据安全管理规定有哪些要求？",
        "answer": "公司数据安全管理核心要求：1. 数据分级：分为公开、内部、机密、绝密四级；2. 访问控制：机密级以上数据需双因素认证，绝密数据需额外审批；3. 数据传输：禁止使用个人邮箱或网盘传输工作文件，应使用公司批准的渠道（企业微信、公司云盘）；4. 终端安全：所有办公电脑必须安装公司指定的杀毒软件和DLP（数据防泄漏）系统；5. 离职管理：员工离职前需完成数据交接，IT部门将收回所有系统权限；6. 违规处理：违反数据安全规定将视情节给予警告至解除劳动合同的处分。具体要求请查看OA「信息安全管理制度」文档。",
        "category": "professional",
        "tags": ["security", "数据安全", "合规"],
        "priority": 0,
    },
    {
        "question": "产品上线发布的标准流程是什么？",
        "answer": "产品上线发布标准流程（SOP）：1. 开发完成并通过单元测试和集成测试；2. 提交测试部进行SIT/UAT测试，测试报告需达到通过标准（P0/P1 bug清零，P2 bug不超过5个）；3. 产品经理签署上线确认书；4. 运维团队进行上线前检查（服务器资源、数据库备份、回滚方案）；5. 在发布窗口时间（周二/周四 20:00-23:00）执行上线；6. 上线后进行冒烟测试和线上监控观察（至少30分钟）；7. 发送上线通告邮件至相关团队。重要系统上线需提前3个工作日通知运维团队。",
        "category": "professional",
        "tags": ["engineering", "发布", "SOP"],
        "priority": 0,
    },
]


async def seed_mysql():
    """Seed Q&A pairs into MySQL."""
    async with get_session_ctx() as session:
        # Check if already seeded
        from sqlalchemy import select, func
        result = await session.execute(select(func.count()).select_from(QAPair))
        count = result.scalar()
        if count > 0:
            print(f"MySQL already has {count} Q&A pairs, skipping seed.")
            return count

        for qa_data in SAMPLE_QA_PAIRS:
            qa = QAPair(**qa_data)
            session.add(qa)

        await session.commit()
        print(f"Seeded {len(SAMPLE_QA_PAIRS)} Q&A pairs into MySQL")
        return len(SAMPLE_QA_PAIRS)


async def seed_redis():
    """Cache high-priority Q&A pairs in Redis."""
    retriever = get_redis_retriever()
    count = 0

    for qa_data in SAMPLE_QA_PAIRS:
        if qa_data["priority"] == 1:
            await retriever.cache_qa_pair(
                question=qa_data["question"],
                answer=qa_data["answer"],
                category=qa_data["category"],
            )
            count += 1

    print(f"Cached {count} high-priority Q&A pairs in Redis")
    return count


async def main():
    print("Seeding sample Q&A pairs...\n")

    # Load config
    reload_settings("dev")

    # Initialize connections
    await init_mysql()
    await init_redis()

    try:
        mysql_count = await seed_mysql()
        redis_count = await seed_redis()

        print(f"\nSeed complete! {mysql_count} in MySQL, {redis_count} in Redis cache")
    finally:
        await close_redis()
        await close_mysql()


if __name__ == "__main__":
    asyncio.run(main())
