"""
100% OpenAI / Qwen3.5 原生标准 Tool Calling 格式微调数据集生成脚本。
支持企业通讯录多维查人/反查号码/尾号/中间号段 + 语音 ASR 深度容错微调数据自动合成。

核心特性：
1. 【100% 行业标准 Tool Calling 完整闭环】：
   每条样本均采用标准 OpenAI `tools` + `messages` 结构：
   `system` -> `user` -> `assistant (tool_calls)` -> `tool (JSON 结果)` -> `assistant (自然客服播报)`
   完美兼容 Ollama (/v1/chat/completions & /api/chat)、Dify、FastGPT、LangChain、Open WebUI、MCP 生态！
2. 【100% 隐私保护】：
   - 默认内置通用脱敏企业部门与口语/ASR错词映射表；
   - 若本地存在私有 `data/local_dept_aliases.json`（已被 .gitignore 排除），会自动加载融合；
   - 若传入真实表格 `--input`，仅提取部门结构并排除真实手机号碰撞，训练集真实号码占比 0.00%！
3. 【全维度 + 语音 ASR 强化（默认生成 3600 条完整多步工具调用对话：3350 训练 + 250 验证）】：
   - 全名、1~2 字局部名、复姓、末尾 1/2/A 标记转换（陈静一 -> 陈静1）
   - 一句话同时查询两位同事（并行双 tool_calls）
   - 职场称呼剥离（老张/小孙/李主任/陈工）+ 部门简称与 ASR 同音错词归正
   - 完整 11 位号码反查、后四位/尾号反查、中间几位/包含数字查询、开头号段查询、三维组合查询
   - 真人语音数字转换（幺/洞/两/拐 + 双八/两个六/三个八零/四个八等叠字读音）
   - 原生多轮对话追问（第 1 轮返回多人 -> 第 2 轮用户补充部门或尾号精准锁定）
   - 严格遵守 4 条客服播报铁律：必带部门、同音字并列标注（同音）、保留 1/2/A 原名、单次最多播报 3 条！
"""

import argparse
import json
from pathlib import Path
import random
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.prompts import CONTACT_TOOLS, SYSTEM_PROMPT, load_contacts_records

# 通用脱敏企业部门【口语简称 + 语音 ASR 高频同音错词 -> 标准部门名】示例映射表
DEFAULT_DEPT_ALIAS_MAP: dict[str, list[str]] = {
    "网络调度运营中心": ["网络调度运营中心", "调度中心", "网络调度", "调度运营中心", "网调中心", "网络调动中心"],
    "智能业务运营中心": ["智能业务运营中心", "业务运营中心", "智能运营中心", "业务中心", "智能夜务中心"],
    "政企事业部": ["政企事业部", "政企部", "政企", "正企部", "政起部"],
    "无线技术中心": ["无线技术中心", "无线中心", "无线部", "无限技术中心", "无限中心", "吴线中心"],
    "产品运营中心": ["产品运营中心", "产品中心", "产品部", "产品运营", "产运中心"],
    "创新能力中心": ["创新能力中心", "创新中心", "创新部", "崭新能力中心", "崭新中心", "创心中心"],
    "数字化平台中心": ["数字化平台中心", "平台中心", "中台中心", "数字平台"],
    "业财管理中心": ["业财管理中心", "业财中心", "业财部", "业才中心", "叶财中心", "夜彩中心"],
    "客服热线中心": ["客服热线中心", "热线中心", "客服热线", "热线运营中心", "热现中心"],
    "审计合规部": ["审计合规部", "审计部", "审计中心", "审记部", "神计部"],
    "法律合规部": ["法律合规部", "法务部", "法律部", "合规部", "法务"],
    "市场营销部": ["市场营销部", "市场部", "营销部", "市场"],
    "安保后勤中心": ["安保后勤中心", "后勤中心", "安保中心", "后勤部", "后勤", "安保部", "保卫处"],
    "人力资源部": ["人力资源部", "人力部", "人事部", "人力", "人资部"],
    "综合办公室": ["综合办公室", "办公室", "综合办", "总办"],
    "财务部": ["财务部", "财务", "财务处", "才务部"],
    "算力中心": ["算力中心", "算力部", "算力", "算利中心", "蒜力中心"],
    "采购供应链中心": ["采购供应链中心", "采购中心", "采购部", "供应链中心", "采购"],
    "客户服务部": ["客户服务部", "客服部", "客服", "客户服务"],
    "网络安全管理部": ["网络安全管理部", "网安部", "信安部", "信息安全部", "网络安全部", "安全部"],
    "研发一部": ["研发一部", "研发一处", "一研发"],
    "研发二部": ["研发二部", "研发二处", "二研发"],
}

SURNAMES_SINGLE = list(
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤区冼查缪"
)
SURNAMES_COMPOUND = ["欧阳", "司马", "上官", "诸葛"]

GIVEN_CHARS = list(
    "建国明轩伟芳娜敏静丽强磊军洋勇艳杰娟涛韬超霞平刚华文博浩然宇航子豪欣怡佳琪雨桐思远雅琴晓东雪梅俊杰志强振华晓燕静怡丽华婷婷建华云飞鹏飞宏伟志远嘉豪晨曦一鸣瑞雪永强秀兰玉梅志明海涛晓峰博文思敏智峰晖珲婕洁茜谦"
)

HOMOPHONE_PAIRS = [
    ("王涛", "王韬"), ("李坚", "李健", "李剑"), ("张威", "张伟"), ("马洁", "马婕"),
    ("陈雁", "陈妍"), ("陈劲", "陈进"), ("关茜", "官谦"), ("黄彬", "黄滨"),
    ("陈虹", "陈鸿"), ("王亮", "王良"), ("何东", "贺东"), ("林楷", "林凯"),
    ("张波", "张博"), ("刘涛", "刘韬"), ("毛颖", "茅莹"), ("李志峰", "李智峰"),
    ("林榆", "林宇"), ("陈宇凯", "陈煜凯"), ("袁媛", "袁苑"), ("陈晖", "陈珲"),
    ("林晓敏", "林小敏"), ("姚莉", "姚丽"), ("李雯", "李文"), ("欧俊杰", "区俊杰"),
]

SYNTHETIC_PREFIXES = [
    "1380013", "1390013", "1360013", "1370013", "1350013", "1330013",
    "1500015", "1510015", "1520015", "1580015", "1590015", "1770017",
    "1800018", "1850018", "1860018", "1880018", "1890018", "1990019",
]

HONORIFIC_SUFFIXES = ["总", "工", "经理", "主任", "老师", "姐", "哥", "主管", "处长", "书记"]
HONORIFIC_PREFIXES = ["老", "小", "阿"]

ASR_FILLER_HEADS = ["", "", "", "嗯，", "那个，", "你好，", "喂，", "呃，帮我问下", "麻烦帮我"]
ASR_FILLER_TAILS = ["", "", "", "啊", "呢", "哈", "吧", "，谢谢"]

DIGIT_CN_STD = {
    "0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九",
}
DIGIT_CN_TELECOM = {
    "0": "洞", "1": "幺", "2": "两", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "拐", "8": "八", "9": "九",
}


def build_tool_call_msg(args_dict: dict[str, str], call_id: str = "call_1") -> dict:
    clean_args = {k: v for k, v in args_dict.items() if v}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "search_contacts",
                    "arguments": json.dumps(clean_args, ensure_ascii=False),
                },
            }
        ],
    }


def build_tool_resp_msg(total: int, items: list[dict], call_id: str = "call_1") -> dict:
    shown_items = items[:3]
    payload = {"total": total, "shown": len(shown_items), "items": shown_items}
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": "search_contacts",
        "content": json.dumps(payload, ensure_ascii=False),
    }


def format_grounded_reply(total: int, items: list[dict], rng: random.Random, query_hint: str = "") -> str:
    shown = items[:3]
    if total == 0 or not shown:
        hint = f"“{query_hint}”" if query_hint else "该条件"
        return rng.choice([
            f"抱歉，通讯录中未查到与{hint}匹配的记录。您可以换个同音字、只说名字中的一两个字，或补充部门与手机尾号再试一次。",
            f"未在通讯录中找到与{hint}相关的同事信息，建议您核对读音、所在部门或号码数字后重新查询。",
        ])

    if total == 1:
        it = shown[0]
        match_tag = it.get("match", "精确匹配")
        if "同音" in match_tag or "近音" in match_tag:
            return rng.choice([
                f"未查到完全同字记录，为您找到读音相近的同事：{it['dept']} {it['name']}（同音），手机号是 {it['phone']}。",
                f"为您匹配到同音同事：{it['dept']} {it['name']}（同音），联系电话：{it['phone']}。",
            ])
        if "号码" in match_tag:
            return rng.choice([
                f"为您查到该号码对应的同事：{it['dept']} {it['name']}，手机号是 {it['phone']}。",
                f"查到了，属于 {it['dept']} 的 {it['name']}，手机号：{it['phone']}。",
            ])
        return rng.choice([
            f"为您查到：{it['dept']} {it['name']}，手机号是 {it['phone']}。",
            f"{it['name']} 所在部门为 {it['dept']}，手机号：{it['phone']}。",
        ])

    has_homophone = any("同音" in it.get("match", "") for it in shown)
    if total <= 3:
        header = (
            f"为您查到 {total} 位相关同事（含同音匹配）："
            if has_homophone
            else f"为您查到 {total} 条匹配记录："
        )
        lines = [header]
        for idx, it in enumerate(shown, 1):
            hom_note = "（同音）" if "同音" in it.get("match", "") else ""
            lines.append(f"{idx}. {it['dept']} {it['name']}{hom_note}：{it['phone']}")
        lines.append("请根据所在部门确认您需要找的同事。")
        return "\n".join(lines)

    lines = [f"共查到 {total} 位匹配的同事，先为您播报前 3 位："]
    for idx, it in enumerate(shown, 1):
        hom_note = "（同音）" if "同音" in it.get("match", "") else ""
        lines.append(f"{idx}. {it['dept']} {it['name']}{hom_note}：{it['phone']}")
    lines.append(f"由于匹配人数较多（共 {total} 人），请补充所在部门、姓名其他字或手机尾号进一步缩小范围。")
    return "\n".join(lines)


def make_full_tool_conversation(
    user_q: str,
    tool_args: dict[str, str],
    total: int,
    items: list[dict],
    rng: random.Random,
    query_hint: str = "",
) -> dict:
    reply_text = format_grounded_reply(total, items, rng, query_hint=query_hint)
    return {
        "tools": CONTACT_TOOLS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            build_tool_call_msg(tool_args, call_id="call_1"),
            build_tool_resp_msg(total, items, call_id="call_1"),
            {"role": "assistant", "content": reply_text},
        ],
    }


def digits_to_asr_spoken(digits: str, rng: random.Random) -> str:
    if rng.random() < 0.35:
        def _rep_run(m):
            ch = m.group(1)
            ln = len(m.group(0))
            cn_d = "幺" if (ch == "1" and rng.random() < 0.4) else DIGIT_CN_STD[ch]
            if ln == 2:
                return rng.choice([f"两个{cn_d}", f"双{cn_d}"])
            if ln == 3:
                return f"三个{cn_d}"
            if ln == 4:
                return f"四个{cn_d}"
            return m.group(0)

        collapsed = re.sub(r"(\d)\1{1,3}", _rep_run, digits)
        if collapsed != digits:
            return "".join(
                ("幺" if (c == "1" and rng.random() < 0.4) else DIGIT_CN_STD[c]) if c in DIGIT_CN_STD else c
                for c in collapsed
            )

    mode = rng.random()
    if mode < 0.42:
        return digits
    elif mode < 0.55 and len(digits) == 11:
        sep = rng.choice([" ", "-"])
        return f"{digits[:3]}{sep}{digits[3:7]}{sep}{digits[7:]}"
    elif mode < 0.78:
        return "".join(("幺" if (c == "1" and rng.random() < 0.6) else DIGIT_CN_STD[c]) for c in digits)
    elif mode < 0.90:
        return "".join(
            (DIGIT_CN_TELECOM[c] if (c in ("1", "0", "7") and rng.random() < 0.7) else DIGIT_CN_STD[c])
            for c in digits
        )
    else:
        mid = len(digits) // 2
        if rng.random() < 0.5:
            return digits[:mid] + "".join(DIGIT_CN_STD[c] for c in digits[mid:])
        return "".join(("幺" if c == "1" else DIGIT_CN_STD[c]) for c in digits[:mid]) + digits[mid:]


def wrap_asr_noise(text: str, rng: random.Random) -> str:
    if rng.random() < 0.35:
        text = rng.choice(ASR_FILLER_HEADS) + text + rng.choice(ASR_FILLER_TAILS)
    if rng.random() < 0.22:
        replacements = [
            ("查一下", "茶一下"), ("手机号", "手机好"), ("尾号", "尾好"),
            ("尾号", "微号"), ("后四位", "后四味"), ("联系方式", "连系方式"),
            ("姓", "性"), ("名字", "名子"), ("电话", "电化"),
        ]
        old, new = rng.choice(replacements)
        text = text.replace(old, new, 1)
    if rng.random() < 0.45:
        text = text.rstrip("？?。！!")
    return text


def pick_dept_and_spoken(depts: list[str], alias_map: dict[str, list[str]], rng: random.Random) -> tuple[str, str]:
    canonical = rng.choice(depts)
    aliases = alias_map.get(canonical, [canonical])
    return canonical, rng.choice(aliases)


def build_synthetic_pool(
    depts: list[str], forbidden_real_phones: set[str], rng: random.Random, size: int = 2200
) -> list[dict]:
    pool = []
    used_phones = set()
    for i in range(size):
        surname = rng.choice(SURNAMES_COMPOUND) if rng.random() < 0.03 else rng.choice(SURNAMES_SINGLE)
        given_len = 1 if (len(surname) == 1 and rng.random() < 0.28) else 2
        given = "".join(rng.sample(GIVEN_CHARS, given_len))
        suffix = rng.choice(["1", "2", "A"]) if i < 36 else ""
        full_name = surname + given + suffix

        while True:
            pref = rng.choice(SYNTHETIC_PREFIXES)
            tail = "".join(str(rng.randint(0, 9)) for _ in range(11 - len(pref)))
            phone = pref + tail
            if phone not in forbidden_real_phones and phone not in used_phones:
                used_phones.add(phone)
                break

        pool.append({
            "name": full_name,
            "base_name": surname + given,
            "surname": surname,
            "given": given,
            "suffix": suffix,
            "phone": phone,
            "dept": rng.choice(depts),
        })
    return pool


def gen_full_name_and_homophones(pool: list[dict], depts: list[str], rng: random.Random) -> dict:
    sub = rng.random()
    if sub < 0.30:
        pair = rng.choice(HOMOPHONE_PAIRS)
        chosen_depts = rng.sample(depts, len(pair))
        items = [
            {
                "name": nm,
                "dept": dp,
                "phone": rng.choice(pool)["phone"],
                "match": "精确匹配" if idx == 0 else "同音匹配",
            }
            for idx, (nm, dp) in enumerate(zip(pair, chosen_depts))
        ]
        spoken_name = target_name = pair[0]
        total = len(items)
    elif sub < 0.45:
        suffixed = [p for p in pool if p["suffix"]]
        p = rng.choice(suffixed)
        if rng.random() < 0.5 and p["suffix"] in ("1", "2"):
            cn_num = "一" if p["suffix"] == "1" else "二"
            spoken_name = p["base_name"] + cn_num
            target_name = p["name"]
            items = [{"name": p["name"], "dept": p["dept"], "phone": p["phone"], "match": "精确匹配"}]
            total = 1
        else:
            spoken_name = target_name = p["base_name"]
            dp2 = rng.choice(depts)
            items = [
                {"name": p["base_name"] + "1", "dept": p["dept"], "phone": p["phone"], "match": "精确匹配"},
                {"name": p["base_name"] + "2", "dept": dp2, "phone": rng.choice(pool)["phone"], "match": "精确匹配"},
            ]
            total = 2
    elif sub < 0.55:
        p = rng.choice(pool)
        spoken_name = target_name = p["base_name"]
        items = [{"name": p["name"], "dept": p["dept"], "phone": p["phone"], "match": "同音匹配"}]
        total = 1
    elif sub < 0.62:
        spoken_name = target_name = rng.choice(["慕容云海", "诸葛孔明", "林语嫣", "欧阳飞雪"])
        items = []
        total = 0
    else:
        p = rng.choice(pool)
        spoken_name = target_name = p["base_name"]
        items = [{"name": p["name"], "dept": p["dept"], "phone": p["phone"], "match": "精确匹配"}]
        total = 1

    templates = [
        f"{spoken_name}",
        f"{spoken_name}电话多少？",
        f"帮我查一下{spoken_name}的手机号",
        f"请问{spoken_name}是哪个部门的，电话号码多少",
        f"发一下{spoken_name}的联系方式",
    ]
    q = wrap_asr_noise(rng.choice(templates), rng)
    return make_full_tool_conversation(q, {"name": target_name}, total, items, rng, query_hint=target_name)


def gen_partial_name(pool: list[dict], rng: random.Random) -> dict:
    candidates = [p for p in pool if len(p["given"]) >= 2 or len(p["surname"]) >= 2]
    p = rng.choice(candidates)
    r = rng.random()
    if len(p["surname"]) == 2 and r < 0.18:
        kw = p["surname"]
        templates = [f"姓{kw}的同事电话", f"查一下姓{kw}的人号码"]
        k = total = rng.choice([1, 2])
    elif r < 0.72 and len(p["given"]) == 2:
        kw = p["given"]
        templates = [
            f"{kw}的电话多少",
            f"查一下名字里带{kw}的同事手机号",
            f"有个叫什么{kw}的人电话是多少",
            f"找一下叫{kw}的联系方式",
        ]
        k = total = rng.choice([1, 2, 3, 5])
    else:
        kw = p["surname"] if rng.random() < 0.5 else p["given"][-1]
        templates = (
            [f"姓{kw}的同事有哪些电话", f"帮我找下姓{kw}的手机号"]
            if kw == p["surname"]
            else [f"名字里带{kw}字的同事电话", f"查下名字有{kw}字的人手机号"]
        )
        total = rng.choice([3, 8, 24, 65])
        k = min(3, total)

    picked = rng.sample(pool, min(3, k))
    items = [
        {
            "name": (c["surname"] + kw) if len(kw) == 2 and len(c["surname"]) == 1 else c["name"],
            "dept": c["dept"],
            "phone": c["phone"],
            "match": "精确匹配",
        }
        for c in picked
    ]
    q = wrap_asr_noise(rng.choice(templates), rng)
    return make_full_tool_conversation(q, {"name": kw}, total, items, rng, query_hint=kw)


def gen_honorific_and_dept_asr(
    pool: list[dict], depts: list[str], alias_map: dict[str, list[str]], rng: random.Random
) -> dict:
    p = rng.choice([x for x in pool if len(x["surname"]) == 1])
    use_dept = rng.random() < 0.80
    canonical_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng) if use_dept else ("", "")

    m = rng.random()
    if m < 0.38:
        pref = rng.choice(HONORIFIC_PREFIXES)
        core = p["given"][-1] if pref == "阿" else p["surname"]
        called = f"{pref}{core}"
    elif m < 0.76:
        suf = rng.choice(HONORIFIC_SUFFIXES)
        core = p["surname"]
        called = f"{core}{suf}"
    else:
        suf = rng.choice(["姐", "哥", "工", "主任", "总"])
        core = p["given"]
        called = f"{core}{suf}"

    templates = (
        [
            f"{spoken_dept}{called}电话多少？",
            f"帮我查下{spoken_dept}那个{called}的手机号",
            f"麻烦找一下{spoken_dept}的{called}联系方式",
        ]
        if use_dept
        else [f"{called}手机号多少？", f"帮我查一下{called}的电话"]
    )

    total = rng.choice([1, 2, 6]) if len(core) == 1 else rng.choice([1, 2])
    picked = rng.sample(pool, min(3, total))
    items = [
        {
            "name": (core + c["given"]) if len(core) == 1 else (c["surname"] + core),
            "dept": canonical_dept or c["dept"],
            "phone": c["phone"],
            "match": "精确匹配",
        }
        for c in picked
    ]
    q = wrap_asr_noise(rng.choice(templates), rng)
    return make_full_tool_conversation(q, {"name": core, "dept": canonical_dept}, total, items, rng)


def gen_reverse_full_phone(pool: list[dict], rng: random.Random) -> dict:
    p = rng.choice(pool)
    spoken_phone = digits_to_asr_spoken(p["phone"], rng)
    templates = [
        f"{spoken_phone}",
        f"{spoken_phone}是谁的电话？",
        f"查一下{spoken_phone}是哪个部门谁的手机号",
        f"帮我看看{spoken_phone}这个号码是谁的",
    ]
    is_found = rng.random() < 0.92
    items = [{"name": p["name"], "dept": p["dept"], "phone": p["phone"], "match": "号码匹配"}] if is_found else []
    q = wrap_asr_noise(rng.choice(templates), rng)
    return make_full_tool_conversation(
        q, {"phone_exact": p["phone"]}, 1 if is_found else 0, items, rng, query_hint=p["phone"]
    )


def gen_phone_tail(
    pool: list[dict], depts: list[str], alias_map: dict[str, list[str]], rng: random.Random
) -> dict:
    p = rng.choice(pool)
    tail_len = rng.choice([4, 4, 4, 3, 5])
    tail_digits = p["phone"][-tail_len:]
    spoken_tail = digits_to_asr_spoken(tail_digits, rng)
    cn_len = {3: "三", 4: "四", 5: "五"}[tail_len]

    combo = rng.random()
    canonical_dept, spoken_dept = ("", "")
    name_kw = ""
    if combo < 0.28:
        canonical_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng)
        templates = [
            f"{spoken_dept}尾号{spoken_tail}是谁的电话？",
            f"查一下{spoken_dept}手机号后{cn_len}位是{spoken_tail}的同事",
        ]
    elif combo < 0.44:
        name_kw = p["surname"]
        templates = [
            f"姓{name_kw}尾号{spoken_tail}的电话是多少",
            f"查下姓{name_kw}而且手机后{cn_len}位是{spoken_tail}的同事",
        ]
    elif combo < 0.58:
        canonical_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng)
        name_kw = p["surname"] if rng.random() < 0.6 else p["given"]
        templates = [
            f"{spoken_dept}姓{name_kw}尾号{spoken_tail}的是谁" if len(name_kw) == 1 else f"{spoken_dept}叫{name_kw}尾号{spoken_tail}的电话",
            f"查下{spoken_dept}{name_kw}后{cn_len}位{spoken_tail}的手机号",
        ]
    else:
        templates = [
            f"尾号{spoken_tail}是谁的电话？",
            f"手机号后{cn_len}位{spoken_tail}是谁",
            f"电话尾数{spoken_tail}是哪个部门谁的号？",
            f"后{cn_len}位{spoken_tail}",
        ]

    total = 1 if (canonical_dept or name_kw or rng.random() < 0.7) else rng.choice([2, 3, 4])
    picked = rng.sample(pool, min(3, total))
    items = [
        {
            "name": (name_kw + c["given"]) if len(name_kw) == 1 else (c["name"] if not name_kw else c["surname"] + name_kw),
            "dept": canonical_dept or c["dept"],
            "phone": c["phone"][: 11 - tail_len] + tail_digits,
            "match": "号码匹配",
        }
        for c in picked
    ]
    q = wrap_asr_noise(rng.choice(templates), rng)
    return make_full_tool_conversation(
        q, {"name": name_kw, "dept": canonical_dept, "phone_tail": tail_digits}, total, items, rng, query_hint=tail_digits
    )


def gen_phone_middle_or_prefix(
    pool: list[dict], depts: list[str], alias_map: dict[str, list[str]], rng: random.Random
) -> dict:
    p = rng.choice(pool)
    use_dept = rng.random() < 0.40
    canonical_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng) if use_dept else ("", "")
    dp_str = spoken_dept if use_dept else ""

    if rng.random() < 0.72:
        start = rng.choice([3, 4, 5])
        seg_len = rng.choice([4, 4, 3, 5])
        mid_digits = p["phone"][start : start + seg_len]
        spoken_mid = digits_to_asr_spoken(mid_digits, rng)
        templates = [
            f"{dp_str}手机号中间带{spoken_mid}的是谁？",
            f"查一下{dp_str}电话号码中间几位是{spoken_mid}的同事",
            f"{dp_str}号码里包含{spoken_mid}的是哪位",
        ]
        total = rng.choice([1, 2, 7])
        picked = rng.sample(pool, min(3, total))
        items = [
            {
                "name": c["name"],
                "dept": canonical_dept or c["dept"],
                "phone": c["phone"][:start] + mid_digits + c["phone"][start + seg_len :],
                "match": "号码匹配",
            }
            for c in picked
        ]
        q = wrap_asr_noise(rng.choice(templates), rng)
        return make_full_tool_conversation(q, {"dept": canonical_dept, "phone_contains": mid_digits}, total, items, rng)
    else:
        pref_len = rng.choice([3, 4, 7])
        pref_digits = p["phone"][:pref_len]
        spoken_pref = digits_to_asr_spoken(pref_digits, rng)
        templates = [
            f"{dp_str}手机号{spoken_pref}开头的同事有哪些？",
            f"查一下{dp_str}前几位是{spoken_pref}的号码",
        ]
        total = rng.choice([2, 18, 85])
        picked = rng.sample(pool, min(3, total))
        items = [
            {
                "name": c["name"],
                "dept": canonical_dept or c["dept"],
                "phone": pref_digits + c["phone"][pref_len:],
                "match": "号码匹配",
            }
            for c in picked
        ]
        q = wrap_asr_noise(rng.choice(templates), rng)
        return make_full_tool_conversation(q, {"dept": canonical_dept, "phone_prefix": pref_digits}, total, items, rng)


def gen_dept_only_or_combo(
    pool: list[dict], depts: list[str], alias_map: dict[str, list[str]], rng: random.Random
) -> dict:
    canonical_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng)
    if rng.random() < 0.35:
        q = wrap_asr_noise(rng.choice([f"{spoken_dept}有哪些人的电话？", f"帮我查一下{spoken_dept}的手机号"]), rng)
        total = rng.choice([12, 28, 64])
        picked = rng.sample(pool, 3)
        items = [{"name": c["name"], "dept": canonical_dept, "phone": c["phone"], "match": "精确匹配"} for c in picked]
        return make_full_tool_conversation(q, {"dept": canonical_dept}, total, items, rng)

    p = rng.choice(pool)
    nm = p["base_name"] if rng.random() < 0.6 else p["given"]
    q = wrap_asr_noise(rng.choice([f"{spoken_dept}的{nm}手机号多少", f"查下{spoken_dept}叫{nm}的电话"]), rng)
    items = [{"name": p["surname"] + nm if nm == p["given"] else nm, "dept": canonical_dept, "phone": p["phone"], "match": "精确匹配"}]
    return make_full_tool_conversation(q, {"name": nm, "dept": canonical_dept}, 1, items, rng)


def gen_parallel_two_people(pool: list[dict], rng: random.Random) -> dict:
    p1, p2 = rng.sample(pool, 2)
    q = wrap_asr_noise(
        rng.choice([
            f"帮我同时查一下{p1['base_name']}和{p2['base_name']}的手机号",
            f"{p1['base_name']}还有{p2['base_name']}的电话分别是多少？",
        ]),
        rng,
    )
    tc_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search_contacts", "arguments": json.dumps({"name": p1["base_name"]}, ensure_ascii=False)},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "search_contacts", "arguments": json.dumps({"name": p2["base_name"]}, ensure_ascii=False)},
            },
        ],
    }
    tr1 = build_tool_resp_msg(1, [{"name": p1["name"], "dept": p1["dept"], "phone": p1["phone"], "match": "精确匹配"}], call_id="call_1")
    tr2 = build_tool_resp_msg(1, [{"name": p2["name"], "dept": p2["dept"], "phone": p2["phone"], "match": "精确匹配"}], call_id="call_2")
    final_ans = (
        f"为您查到两位同事的联系方式：\n"
        f"1. {p1['dept']} {p1['name']}：{p1['phone']}\n"
        f"2. {p2['dept']} {p2['name']}：{p2['phone']}"
    )
    return {
        "tools": CONTACT_TOOLS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            tc_msg,
            tr1,
            tr2,
            {"role": "assistant", "content": final_ans},
        ],
    }


def gen_native_multiturn_narrowing(
    pool: list[dict], depts: list[str], alias_map: dict[str, list[str]], rng: random.Random
) -> dict:
    surname = rng.choice(SURNAMES_SINGLE[:35])
    top3 = rng.sample(pool, 3)
    items_t1 = [
        {"name": surname + c["given"], "dept": c["dept"], "phone": c["phone"], "match": "精确匹配"}
        for c in top3
    ]
    total_t1 = rng.randint(10, 35)
    q1 = wrap_asr_noise(f"查一下姓{surname}的同事电话", rng)
    reply1 = format_grounded_reply(total_t1, items_t1, rng)

    target_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng)
    target_person = rng.choice(pool)
    target_item = {
        "name": surname + target_person["given"],
        "dept": target_dept,
        "phone": target_person["phone"],
        "match": "精确匹配",
    }

    if rng.random() < 0.6:
        q2 = wrap_asr_noise(rng.choice([f"{spoken_dept}那个", f"我要找{spoken_dept}的"]), rng)
        args2 = {"name": surname, "dept": target_dept}
    else:
        tail4 = target_item["phone"][-4:]
        spoken_t4 = digits_to_asr_spoken(tail4, rng)
        q2 = wrap_asr_noise(f"尾号是{spoken_t4}的那位", rng)
        args2 = {"name": surname, "phone_tail": tail4}

    reply2 = format_grounded_reply(1, [target_item], rng)
    return {
        "tools": CONTACT_TOOLS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q1},
            build_tool_call_msg({"name": surname}, call_id="call_1"),
            build_tool_resp_msg(total_t1, items_t1, call_id="call_1"),
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": q2},
            build_tool_call_msg(args2, call_id="call_2"),
            build_tool_resp_msg(1, [target_item], call_id="call_2"),
            {"role": "assistant", "content": reply2},
        ],
    }


def gen_wildcard_name_pattern(
    pool: list[dict], depts: list[str], alias_map: dict[str, list[str]], rng: random.Random
) -> dict:
    """类别新增：中文口语通配符与字数结构查人（如 '吴什么文'、'三个字，姓林，最后一个字是文'、'两个字姓周'）。"""
    three_char_pool = [p for p in pool if len(p["surname"]) == 1 and len(p["given"]) == 2 and not p["suffix"]]
    two_char_pool = [p for p in pool if len(p["surname"]) == 1 and len(p["given"]) == 1 and not p["suffix"]]

    use_dept = rng.random() < 0.25
    canonical_dept, spoken_dept = pick_dept_and_spoken(depts, alias_map, rng) if use_dept else ("", "")
    dp_prefix = f"{spoken_dept}" if use_dept else ""

    mode = rng.random()
    if mode < 0.65 and three_char_pool:
        p = rng.choice(three_char_pool)
        sur, mid_c, last_c = p["surname"], p["given"][0], p["given"][1]
        pattern = f"{sur}_{last_c}"
        templates = [
            f"{dp_prefix}{sur}什么{last_c}的电话多少",
            f"帮我查一下{dp_prefix}叫{sur}什么{last_c}的同事手机号",
            f"{dp_prefix}三个字，姓{sur}，最后一个字是{last_c}",
            f"名字三个字，姓{sur}，最后一个{last_c}字，手机号多少",
            f"有个姓{sur}尾字是{last_c}的三个字同事电话",
            f"查一下{dp_prefix}{sur}某{last_c}的号码",
        ]
        items = [{"name": p["name"], "dept": canonical_dept or p["dept"], "phone": p["phone"], "match": "精确匹配"}]
        q = wrap_asr_noise(rng.choice(templates), rng)
        return make_full_tool_conversation(q, {"name": pattern, "dept": canonical_dept}, 1, items, rng, query_hint=pattern)

    elif mode < 0.85 and three_char_pool:
        p = rng.choice(three_char_pool)
        sur, mid_c = p["surname"], p["given"][0]
        pattern = f"{sur}{mid_c}_"
        templates = [
            f"{dp_prefix}三个字，姓{sur}，中间那个字是{mid_c}",
            f"查一下{dp_prefix}{sur}{mid_c}什么的手机号",
            f"姓{sur}三个字第二个字是{mid_c}的同事电话",
        ]
        items = [{"name": p["name"], "dept": canonical_dept or p["dept"], "phone": p["phone"], "match": "精确匹配"}]
        q = wrap_asr_noise(rng.choice(templates), rng)
        return make_full_tool_conversation(q, {"name": pattern, "dept": canonical_dept}, 1, items, rng, query_hint=pattern)

    else:
        p = rng.choice(two_char_pool or pool)
        sur = p["surname"][0]
        pattern = f"{sur}_"
        templates = [
            f"{dp_prefix}两个字，姓{sur}的同事有哪些电话",
            f"查一下{dp_prefix}姓{sur}两个字的人手机号",
        ]
        items = [{"name": sur + p["given"][0], "dept": canonical_dept or p["dept"], "phone": p["phone"], "match": "精确匹配"}]
        q = wrap_asr_noise(rng.choice(templates), rng)
        return make_full_tool_conversation(q, {"name": pattern, "dept": canonical_dept}, 1, items, rng, query_hint=pattern)


def gen_chitchat_no_tool(rng: random.Random) -> dict:
    pairs = [
        ("你好", "您好！我是企业通讯录智能查询客服，支持按姓名、名字中的一两个字、同音字、部门简称、手机号、后四位尾号或中间数字查询，请问您要找哪位同事？"),
        ("在吗", "在的！请告诉我您要查询的同事姓名、所在部门或手机尾号。"),
        ("你能查什么？", "我可以帮您按姓名、一两个字、同音字、部门简称、完整手机号、后四位尾号或中间数字查询公司通讯录。"),
        ("谢谢你", "不客气！如需继续查号请随时告诉我。"),
        ("今天天气怎么样", "抱歉，我是企业内部通讯录查询助手，暂不支持查询天气。如需查号，请告诉我同事姓名、部门或手机尾号。"),
        ("帮我写一份总结报告", "抱歉，我仅提供企业内部通讯录多维查询服务，无法撰写报告。请问您需要查哪位同事的电话？"),
    ]
    q, ans = rng.choice(pairs)
    return {
        "tools": CONTACT_TOOLS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": ans},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="生成 100% OpenAI / Qwen3.5 原生标准 Tool Calling 微调数据集")
    parser.add_argument(
        "--input",
        type=str,
        default=str(ROOT_DIR / "data" / "contacts_sample.csv"),
        help="通讯录表格路径（仅提取部门结构并排除真实手机号碰撞）",
    )
    parser.add_argument(
        "--local-aliases",
        type=str,
        default=str(ROOT_DIR / "data" / "local_dept_aliases.json"),
        help="可选的本地私有部门简称/ASR错词映射 JSON 文件（默认在 .gitignore 中排除）",
    )
    parser.add_argument("--num-samples", type=int, default=3600, help="完整工具调用对话总条数（默认 3600）")
    parser.add_argument("--seed", type=int, default=2027, help="随机种子")
    parser.add_argument("--preview-only", action="store_true", help="仅生成 12 条公开脱敏示例文件 sample_train_sft_preview.jsonl")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    if args.preview_only:
        alias_map = dict(DEFAULT_DEPT_ALIAS_MAP)
        depts = list(alias_map.keys())
        pool = build_synthetic_pool(depts=depts, forbidden_real_phones=set(), rng=rng, size=300)
        preview_samples = [
            gen_full_name_and_homophones(pool, depts, rng),
            gen_partial_name(pool, rng),
            gen_honorific_and_dept_asr(pool, depts, alias_map, rng),
            gen_reverse_full_phone(pool, rng),
            gen_phone_tail(pool, depts, alias_map, rng),
            gen_phone_middle_or_prefix(pool, depts, alias_map, rng),
            gen_parallel_two_people(pool, rng),
            gen_native_multiturn_narrowing(pool, depts, alias_map, rng),
            gen_chitchat_no_tool(rng),
        ]
        preview_path = ROOT_DIR / "data" / "sample_train_sft_preview.jsonl"
        with open(preview_path, "w", encoding="utf-8") as f:
            for item in preview_samples:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[成功] 已生成 100% 脱敏公开示例数据集: {preview_path} ({len(preview_samples)} 条)")
        return

    alias_map = dict(DEFAULT_DEPT_ALIAS_MAP)
    local_alias_path = Path(args.local_aliases)
    if local_alias_path.exists():
        custom_aliases = json.loads(local_alias_path.read_text(encoding="utf-8"))
        alias_map.update(custom_aliases)
        print(f"[信息] 已加载本地私有部门别名配置: {local_alias_path.name} ({len(custom_aliases)} 个部门)")

    real_phones: set[str] = set()
    depts = list(alias_map.keys())
    input_path = Path(args.input)
    if input_path.exists():
        records = load_contacts_records(input_path)
        real_phones = {r["phone"] for r in records}
        table_depts = list(dict.fromkeys(r["dept"] for r in records if r["dept"]))
        for d in table_depts:
            if d not in alias_map:
                alias_map[d] = [d]
        depts = list(dict.fromkeys(table_depts + depts))
        print(f"[成功读取] {input_path.name}: 共扫描 {len(records)} 条人员记录，覆盖 {len(table_depts)} 个部门。")

    pool = build_synthetic_pool(depts=depts, forbidden_real_phones=real_phones, rng=rng, size=2200)
    assert len(real_phones.intersection({p["phone"] for p in pool})) == 0
    print("[隐私校验通过] 训练集中真实手机号占比 = 0.00%，100% 遵循 OpenAI / Qwen3.5 原生 Tool Calling 规范！")

    samples: list[dict] = []
    for _ in range(args.num_samples):
        r = rng.random()
        if r < 0.16:
            samples.append(gen_full_name_and_homophones(pool, depts, rng))
        elif r < 0.28:
            samples.append(gen_partial_name(pool, rng))
        elif r < 0.37:
            samples.append(gen_wildcard_name_pattern(pool, depts, alias_map, rng))
        elif r < 0.50:
            samples.append(gen_honorific_and_dept_asr(pool, depts, alias_map, rng))
        elif r < 0.57:
            samples.append(gen_reverse_full_phone(pool, rng))
        elif r < 0.72:
            samples.append(gen_phone_tail(pool, depts, alias_map, rng))
        elif r < 0.83:
            samples.append(gen_phone_middle_or_prefix(pool, depts, alias_map, rng))
        elif r < 0.89:
            samples.append(gen_dept_only_or_combo(pool, depts, alias_map, rng))
        elif r < 0.92:
            samples.append(gen_parallel_two_people(pool, rng))
        elif r < 0.97:
            samples.append(gen_native_multiturn_narrowing(pool, depts, alias_map, rng))
        else:
            samples.append(gen_chitchat_no_tool(rng))

    rng.shuffle(samples)
    val_size = 250 if len(samples) >= 1500 else max(100, int(len(samples) * 0.08))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]

    out_dir = ROOT_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_sft.jsonl"
    val_path = out_dir / "val_sft.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for item in val_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[成功] 标准 Tool Calling 训练集已生成: {train_path} ({len(train_samples)} 条)")
    print(f"[成功] 标准 Tool Calling 验证集已生成: {val_path} ({len(val_samples)} 条)")


if __name__ == "__main__":
    main()
