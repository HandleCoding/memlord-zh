import asyncio
import json

import httpx
import numpy as np
from benchmark_search import CASES

from memlord.config import settings
from memlord.embeddings import _embeddings_url, embed_local

DISTRACTORS = [
    "会议记录由主持人在次日发给大家",
    "实验报告的版式采用双栏排版",
    "打车报销需要电子发票",
    "高铁出行可以提前在线选座",
    "无线电台天线必须接地",
    "服务器日志显示当地时间",
    "家里有两条宽带线路",
    "办公室网络检修定在周日",
    "学习外语时先练听力再练口语",
    "抄报用的耳机刚换过耳垫",
    "下午茶会给红茶加糖",
    "咖啡豆平时放进密封罐",
    "最近在读一本关于灯具设计的书",
    "书桌右侧放了一盏台灯",
    "证件照片必须是白色背景",
    "项目文件按部门归类",
    "露营地点选在森林公园",
    "登山时一定带登山杖",
    "游泳馆翻新后增加了两个泳道",
    "周末傍晚习惯去骑车",
    "提交变更前先写单元测试",
    "文档审核需要一位编辑确认",
    "生产环境备份保留三个月",
    "测试数据库每周一更新样本",
    "系统故障公告用统一模板",
    "产品月度总结侧重用户增长",
    "办公电脑统一使用轻薄本",
    "出差超支要由财务复核",
    "新员工培训第一天学习保密制度",
    "公司制度放在内部知识库",
    "每周五召开内部进展汇报会",
    "客户反馈由售后部门记录",
    "值班人员每周轮换一次",
    "客服电话印在产品包装上",
    "设计团队周三交付初稿",
    "产品说明书采用宋体排版",
    "正式发布窗口在周二下午",
    "上线完成后发版本公告",
    "产品经理面试有案例分析题",
    "工程师入职首月安排导师",
    "博物馆周一闭馆",
    "去机场一般坐出租车",
    "领奖凭证是带照片的胸牌",
    "年会晚宴在酒店二楼",
    "冬季不宜给绿植施肥",
    "夏天每天给花盆浇水",
    "长途夜车优先选择下铺",
    "短途旅游通常只带一个背包",
    "跑步鞋每半年换一双",
    "傍晚散步一般走河边小道",
    "手机照片自动上传云盘",
    "通讯录按姓氏排序方便查找",
    "每日简报在早上七点发送",
    "每周汇总邮件保存半年",
    "幻灯片用深色背景",
    "研究报告每章给出三个结论",
    "读书会主要讨论科幻小说",
    "线上技术分享在周五晚九点",
    "录音室安装了吸音棉",
    "视频会议使用耳麦",
]


async def main():
    if not settings.remote_embedding_configured:
        raise SystemExit("Configure an embedding endpoint")
    texts = [content for content, _ in CASES] + DISTRACTORS + [q for _, q in CASES]
    local = [await embed_local(text) for text in texts]
    remote = []
    async with httpx.AsyncClient(timeout=30) as client:
        for start in range(0, len(texts), 12):
            batch = texts[start : start + 12]
            r = await client.post(
                _embeddings_url(),
                headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
                json={
                    "input": batch,
                    "model": settings.embedding_model,
                    "encoding_format": "float",
                },
            )
            r.raise_for_status()
            items = sorted(r.json()["data"], key=lambda item: item["index"])
            if [it["index"] for it in items] != list(range(len(batch))):
                raise ValueError("Incomplete embedding batch")
            remote.extend(it["embedding"] for it in items)
    for label, vectors in [("local", local), ("remote", remote)]:
        matrix = np.asarray(vectors)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        for count in (len(CASES), len(CASES) + len(DISTRACTORS)):
            scores = matrix[-len(CASES) :] @ matrix[:count].T
            order = np.argsort(-scores, axis=1)
            ranks = [list(row).index(i) + 1 for i, row in enumerate(order)]
            print(
                json.dumps(
                    {
                        "model": label,
                        "candidates": count,
                        "dim": matrix.shape[1],
                        "top1": ranks.count(1),
                        "top5": sum(r <= 5 for r in ranks),
                        "ranks": ranks,
                    }
                )
            )


if __name__ == "__main__":
    asyncio.run(main())
