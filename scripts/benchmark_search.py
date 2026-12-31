import asyncio
import json
import statistics
from math import ceil
from time import perf_counter

import httpx
from sqlalchemy import func, select

from memlord.config import settings
from memlord.dao import MemoryDao
from memlord.dao.user import UserDao
from memlord.dao.workspace import WorkspaceDao
from memlord.db import get_session_factory, session_dep
from memlord.embeddings import embed_local, embedding_pool
from memlord.main import app
from memlord.models import User
from memlord.schemas import MemoryType
from memlord.search import diagnostics
from memlord.ui.utils import make_session_token

CASES = [
    ("开会的纪要希望先看结论再看讨论细节", "会议记录怎么排版？"),
    ("差旅报销必须提交火车票和行程单", "坐高铁出差后要交什么凭证？"),
    ("业余电台通联日志用世界协调时间记录", "无线电联系要填哪个时区？"),
    ("家中路由器固定在周四凌晨维护", "家里的网络设备哪天检修？"),
    ("练习摩尔斯电码时每天听写十分钟", "我平时怎么训练抄报？"),
    ("早餐喜欢喝不加糖的燕麦拿铁", "早上喝咖啡放糖吗？"),
    ("夜间读书用暖色灯，避免冷白光", "晚上阅读时习惯什么照明？"),
    ("笔记本照片按拍摄年份归档在移动硬盘", "以前拍的相片按什么分类保存？"),
    ("出门露营会带折叠椅和防潮垫", "户外过夜要拿哪些装备？"),
    ("每周六上午去游泳馆练习自由泳", "周末通常什么时候下水运动？"),
    ("工作代码的合并请求需要两名同事审阅", "提交项目变更要几人审核？"),
    ("预发布环境的数据库备份保留十四天", "测试上线前的数据副本留多久？"),
    ("项目故障复盘要写明根因与预防措施", "线上事故总结应该包含哪些内容？"),
    ("采购办公设备超过预算需要主管签字", "买电脑超支由谁批准？"),
    ("内部培训资料统一放在团队共享盘", "新员工课程文件在哪里找？"),
    ("给客户的月报在每月最后一个工作日交付", "对外汇报本月进展的截止时间？"),
    ("线上告警优先发到值班群，严重时电话通知", "服务异常怎么联系当班人员？"),
    ("设计稿交接时附上颜色和字号表", "界面交付时要带哪些样式说明？"),
    ("服务上线前需要演练回滚并确认监控", "正式发布要提前检查什么？"),
    ("招聘技术面试采用现场编程和系统设计", "工程师面试有哪些考察环节？"),
    ("周末逛展优先坐地铁，避免停车困难", "去看展览一般怎么出行？"),
    ("颁奖活动在北楼三层报告厅举行", "领奖地点在几楼？"),
    ("家里的绿植冬天每两周浇一次水", "冷天盆栽要多久补水？"),
    ("短途旅行更喜欢靠窗座位", "坐车时喜欢靠过道还是窗边？"),
    ("清晨跑步通常绕湖两圈", "早锻炼一般跑哪条路线？"),
    ("手机通讯录每月导出到加密磁盘", "联系人列表如何做备份？"),
    ("自动化日报仅保留最近七天的发送记录", "每日简报的推送历史要保存几天？"),
    ("制作演示文稿时每页只放一个核心观点", "幻灯片一页讲几个重点？"),
    ("线上读书会安排在周三晚八点", "远程阅读交流活动几点开始？"),
    ("播客录制使用动圈麦克风减少房间回声", "录音时选了什么话筒？"),
]


async def main():
    if not settings.remote_embedding_configured:
        raise SystemExit("Configure an embedding endpoint for the synthetic benchmark")
    async with get_session_factory()() as s, embedding_pool():
        if await s.scalar(select(func.count()).select_from(User)):
            raise SystemExit("Use an empty isolated database")
        user = await UserDao(s).create("benchmark@example.com", "Benchmark", "unused")
        dao = MemoryDao(s, user.id)
        ws = WorkspaceDao(s, user.id)
        work = await ws.create("work")
        personal = await ws.get_personal()
        await embed_local("模型预热")
        for i, (content, _) in enumerate(CASES):
            await dao.create(
                content,
                MemoryType.fact,
                {"source": "synthetic"},
                set(),
                str(i),
                workspace_id=work.id if 10 <= i < 20 else personal.id,
                force=True,
                policy_version=1,
            )

        async def same_transaction():
            yield s

        app.dependency_overrides[session_dep] = same_transaction
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as api:
            api.cookies.set("memlord_session", make_session_token(user.id))
            for remote in [False, True]:
                settings.embedding_read_remote = remote
                times = []
                ranks = []
                paths = []
                for i, (_, query) in enumerate(CASES):
                    start = perf_counter()
                    r = await api.get("/api/search", params={"q": query})
                    r.raise_for_status()
                    times.append(round((perf_counter() - start) * 1000))
                    hits = [item["content"] for item in r.json()["results"]]
                    ranks.append(hits.index(CASES[i][0]) + 1 if CASES[i][0] in hits else None)
                    paths.append(diagnostics(user.id)["path"])
                print(
                    json.dumps(
                        {
                            "remote": remote,
                            "top1": ranks.count(1),
                            "top5": sum(r is not None and r <= 5 for r in ranks),
                            "p50": statistics.median(times),
                            "p95": sorted(times)[ceil(len(times) * 0.95) - 1],
                            "maximum": max(times),
                            "times": times,
                            "ranks": ranks,
                            "paths": paths,
                        }
                    ),
                    flush=True,
                )
        del app.dependency_overrides[session_dep]


if __name__ == "__main__":
    asyncio.run(main())
