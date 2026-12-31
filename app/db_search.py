"""
企业通讯录多维度 + 语音 ASR 方言/同音字混合检索引擎 (SQLite)：
1. 支持 6 维单条件与任意组合查询：
   name（姓名/单双字/去后缀匹配）、dept（部门）、phone_exact（完整号码）、
   phone_tail（后几位尾号）、phone_prefix（开头号段）、phone_contains（中间或任意连续数字）。
2. 针对中文语音 ASR 的三层读音容错：
   - 标准普通话全拼 + 常见多音姓氏/人名多音字扩展（如 区=ou/qu, 覃=tan/qin, 曾=zeng/ceng, 查=zha/cha, 缪=miao/mou, 单=shan/dan, 仇=qiu/chou, 解=xie/jie, 茜=qian/xi）；
   - 南方/广东口音模糊音编码（平翘舌 zh/z, ch/c, sh/s 归一；前后鼻音 ing/in, eng/en, ang/an 归一）；
   - 精确汉字优先 + 同音异字同事并列召回（均附带所在部门并标记“同音匹配”），防止语音 ASR 生僻字漏人！
3. 原表后缀兼容与防刷屏截断：
   - 询问“陈静”自动命中“陈静1 / 陈静2”，询问“王敏”同时命中“王敏 / 王敏A”；
   - 默认单次最多返回前 3 条明细 + 总匹配条数 total。
"""

from itertools import product
from pathlib import Path
import re
import sqlite3
from typing import Any
from pypinyin import lazy_pinyin, Style

# 中文多音姓氏及常见人名多音字读音表
SURNAME_POLYPHONES: dict[str, list[str]] = {
    "区": ["ou", "qu"],
    "曾": ["zeng", "ceng"],
    "覃": ["tan", "qin"],
    "查": ["zha", "cha"],
    "单": ["shan", "dan"],
    "仇": ["qiu", "chou"],
    "解": ["xie", "jie"],
    "缪": ["miao", "mou"],
    "冼": ["xian"],
    "翟": ["zhai", "di"],
    "乐": ["yue", "le"],
    "佘": ["she"],
    "盖": ["ge", "gai"],
    "朴": ["piao", "pu"],
}

CHAR_POLYPHONES: dict[str, list[str]] = {
    "茜": ["qian", "xi"],
    "朝": ["chao", "zhao"],
    "传": ["chuan", "zhuan"],
    "行": ["xing", "hang"],
}

CN_NUM_SUFFIX_MAP = {"一": "1", "二": "2", "三": "3"}

_CLEAN_NOISE_RE = re.compile(
    r"(手机号|电话号码|联系电话|电话|号码|联系方式|是什么部门|在什么部门|哪个部门|属于什么|叫什么名字|有什么人|有哪些人|是多少|多少)"
)
_NON_SURNAME_CHARS = set("是在有查茶找问叫姓性那这哪个的了吗呢和与或把给帮请")


def extract_chinese_name_pattern(text: str) -> str:
    """
    识别中文口语中的【姓名通配符 / 字数位置描述】，自动编译为 SQLite 单字通配模式（'_' 代表恰好 1 个汉字）：
    支持示例：
      - "吴什么文" / "林某文" / "林?文" / "林*文"  -> "吴_文" / "林_文"
      - "吴文什么" / "叫吴文某的"                  -> "吴文_"
      - "什么博文"                                 -> "_博文"
      - "三个字，姓吴，最后一个字是文" / "三个字，姓吴，最后一个文字" -> "吴_文"
      - "三个字，姓吴，中间是文" / "姓李三个字第二个字是晓"         -> "吴文_" / "李晓_"
      - "两个字，姓吴" / "姓冯两字的同事"                           -> "吴_" / "冯_"
    未识别到通配结构时返回空字符串 ""。
    """
    raw = (text or "").strip()
    if not raw:
        return ""

    # 若本身已是显式下划线通配（如模型输出 "吴_文"）
    if re.fullmatch(r"[\u4e00-\u9fa5_]{2,5}", raw) and "_" in raw:
        return raw

    cleaned = _CLEAN_NOISE_RE.sub(" ", raw)

    # 1. 口语夹心占位：X什么Y / X某Y / X*Y / X?Y / X_Y
    m_mid = re.search(
        r"([\u4e00-\u9fa5])(?:什么|某|[\*\?_？×xX])([\u4e00-\u9fa5])",
        cleaned,
    )
    if m_mid and m_mid.group(1) not in _NON_SURNAME_CHARS and m_mid.group(2) not in set("的呢啊吗吧哈呀啦了字人名事号来"):
        return f"{m_mid.group(1)}_{m_mid.group(2)}"

    # 2. 末尾单字占位：XY什么 / XY某（如“吴文什么”）
    m_tail = re.search(r"([\u4e00-\u9fa5]{2})(?:什么|某)(?:来着|的|啊|呢|电话|\s|$)", cleaned)
    if m_tail and m_tail.group(1)[0] not in _NON_SURNAME_CHARS and m_tail.group(1)[1] not in _NON_SURNAME_CHARS:
        return f"{m_tail.group(1)}_"

    # 3. 开头单字占位：什么XY / 某XY（如“什么博文”）
    m_head = re.search(r"(?:叫|找|查)?(?:什么|某)([\u4e00-\u9fa5]{2})(?:的|来着|啊|呢|\s|$)", cleaned)
    if m_head and m_head.group(1)[0] not in _NON_SURNAME_CHARS:
        return f"_{m_head.group(1)}"

    # 4. 结构化拆解描述（字数 + 姓氏 + 中间字 / 最后一个字）
    target_len = 0
    if re.search(r"(?:两|二|2)\s*(?:个)?\s*字", raw):
        target_len = 2
    elif re.search(r"(?:三|3)\s*(?:个)?\s*字", raw):
        target_len = 3
    elif re.search(r"(?:四|4)\s*(?:个)?\s*字", raw):
        target_len = 4

    m_sur = re.search(r"(?:姓|性)\s*[“\"']?(欧阳|司马|上官|诸葛|东野|[\u4e00-\u9fa5])[”\"']?", raw)
    surname = m_sur.group(1) if m_sur else ""

    last_char = ""
    m_last = re.search(
        r"(?:最后(?:一(?:个)?)?字|尾字|末(?:尾)?(?:一(?:个)?)?字|第三(?:个)?字)\s*(?:是|叫|为|带|好像是)?\s*[“\"']?([\u4e00-\u9fa5])[”\"']?",
        raw,
    )
    if m_last:
        last_char = m_last.group(1)
    else:
        # 兼容口语“最后一个文字” / “最后一个明字”
        m_last_alt = re.search(r"最后(?:一(?:个)?)?\s*[“\"']?([\u4e00-\u9fa5])\s*字", raw)
        if m_last_alt:
            last_char = m_last_alt.group(1)

    mid_char = ""
    m_mid_desc = re.search(
        r"(?:中间(?:那(?:个)?|一(?:个)?)?字|第二(?:个)?字)\s*(?:是|叫|为|带|好像是)?\s*[“\"']?([\u4e00-\u9fa5])[”\"']?",
        raw,
    )
    if m_mid_desc:
        mid_char = m_mid_desc.group(1)
    else:
        m_mid_alt = re.search(r"中间(?:是|带|有个)\s*[“\"']?([\u4e00-\u9fa5])[”\"']?", raw)
        if m_mid_alt and m_mid_alt.group(1) not in set("人字的"):
            mid_char = m_mid_alt.group(1)

    if not any([target_len, last_char, mid_char]):
        return ""

    # 若指定了姓氏 + 中间字/尾字但未显式说“三个字”，默认按最常见的 3 字姓名处理（复姓默认 4 字）
    if target_len == 0:
        if surname and (last_char or mid_char):
            target_len = 4 if len(surname) == 2 else 3
        elif last_char or mid_char:
            target_len = 3

    if target_len < 2 or target_len > 4:
        return ""

    slots = ["_"] * target_len
    if surname:
        if len(surname) >= target_len:
            return ""
        for idx, ch in enumerate(surname):
            slots[idx] = ch
    if mid_char and target_len >= 3:
        mid_pos = 2 if len(surname) == 2 and target_len == 4 else 1
        slots[mid_pos] = mid_char
    if last_char:
        slots[-1] = last_char

    pattern = "".join(slots)
    # 至少包含一个已知汉字且包含通配符（或有明确字数约束如“两个字姓吴”->“吴_”）
    if "_" in pattern and any(c != "_" for c in pattern):
        return pattern
    return ""


def strip_name_suffix(name: str) -> str:
    """提取纯中文主干名，如 '王敏A' -> '王敏'，'陈静1' -> '陈静'。"""
    return re.sub(r"[0-9A-Za-z]+$", "", (name or "").strip())


def normalize_spoken_name_suffix(name: str) -> str:
    """将语音转写的末尾 '一/二' 规范为 '1/2'，如 '陈静一' -> '陈静1'。"""
    s = re.sub(r"\s+", "", (name or ""))
    if len(s) >= 3 and s[-1] in CN_NUM_SUFFIX_MAP:
        return s[:-1] + CN_NUM_SUFFIX_MAP[s[-1]]
    return s


def to_southern_fuzzy_syllable(syl: str) -> str:
    """将单个拼音音节转换为南方普通话模糊音码（平翘舌 + 前后鼻音归一）。"""
    s = syl.lower().strip()
    if not s:
        return ""
    for zh, z in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if s.startswith(zh):
            s = z + s[2:]
            break
    for nasal_back, nasal_front in (("ing", "in"), ("eng", "en"), ("ang", "an")):
        if s.endswith(nasal_back):
            s = s[: -len(nasal_back)] + nasal_front
            break
    return s


def expand_pinyin_variants(chinese_text: str) -> tuple[list[str], list[str], str]:
    """
    为姓名生成所有多音字音节组合：
    返回 (标准音节串列表, 南方模糊音节串列表, 首字母串)
    例如 '区茜' -> (['ou qian', 'ou xi', 'qu qian', 'qu xi'], [...], 'oq')
    """
    clean = re.sub(r"[^\u4e00-\u9fa5]", "", chinese_text)
    if not clean:
        return [], [], ""

    base_syllables = [s.lower() for s in lazy_pinyin(clean, style=Style.NORMAL)]
    initials = "".join(s[0] for s in base_syllables if s)

    per_char_options: list[list[str]] = []
    for idx, ch in enumerate(clean):
        opts = [base_syllables[idx]]
        if idx == 0 and ch in SURNAME_POLYPHONES:
            for p in SURNAME_POLYPHONES[ch]:
                if p not in opts:
                    opts.append(p)
        if ch in CHAR_POLYPHONES:
            for p in CHAR_POLYPHONES[ch]:
                if p not in opts:
                    opts.append(p)
        per_char_options.append(opts)

    std_variants = [" ".join(comb) for comb in product(*per_char_options)]
    fuzzy_variants = list(
        dict.fromkeys(
            " ".join(to_southern_fuzzy_syllable(x) for x in v.split())
            for v in std_variants
        )
    )
    return std_variants, fuzzy_variants, initials


def build_phonetic_columns(raw_name: str) -> tuple[str, str, str, str]:
    """
    返回存入 SQLite 的四个索引字段:
    (base_name, "|std1|std2|", "|fuzzy1|fuzzy2|", initials)
    每个音节串内部前后带空格以便做精确音节边界子串匹配。
    """
    base = strip_name_suffix(raw_name)
    std_list, fuzzy_list, initials = expand_pinyin_variants(base)
    std_packed = "|" + "|".join(f" {s} " for s in std_list) + "|" if std_list else ""
    fuzzy_packed = "|" + "|".join(f" {s} " for s in fuzzy_list) + "|" if fuzzy_list else ""
    return base, std_packed, fuzzy_packed, initials


def normalize_dept_keyword(dept: str) -> str:
    d = (dept or "").strip()
    if "/" in d:
        d = d.split("/")[0].strip()
    if "（" in d:
        d = d.split("（")[0].strip()
    for tail in ("事业部", "运营中心", "管理中心", "能力中心", "中心", "办公室", "工作组", "部", "室", "处", "科"):
        if len(d) > len(tail) + 1 and d.endswith(tail):
            return d[: -len(tail)]
    return d


def clean_digits(s: str) -> str:
    return re.sub(r"\D+", "", (s or ""))


class ContactDatabase:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"本地通讯录数据库不存在: {self.db_path}，请先运行 python scripts/1_build_db.py"
            )
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM contacts").fetchone()
            return int(row["cnt"]) if row else 0

    def search(
        self,
        name: str = "",
        dept: str = "",
        phone_exact: str = "",
        phone_tail: str = "",
        phone_prefix: str = "",
        phone_contains: str = "",
        max_shown: int = 3,
    ) -> dict[str, Any]:
        """
        多维联合检索 + 同音异字并列召回（严格默认最多展示 max_shown=3 条）。
        返回格式与 OpenAI Tool Calling 训练样本中的 role='tool' JSON 完全一致：
        {
            "total": int,
            "shown": int,
            "items": [{"name": ..., "dept": ..., "phone": ..., "match": ...}, ...]
        }
        """
        raw_name_kw = re.sub(r"\s+", "", (name or ""))
        detected_pat = extract_chinese_name_pattern(raw_name_kw)
        if detected_pat:
            raw_name_kw = detected_pat
        norm_name_kw = normalize_spoken_name_suffix(raw_name_kw)
        dept_kw = normalize_dept_keyword(dept)
        p_exact = clean_digits(phone_exact)
        p_tail = clean_digits(phone_tail)
        p_pref = clean_digits(phone_prefix)
        p_cont = clean_digits(phone_contains)

        if not any([raw_name_kw, dept_kw, p_exact, p_tail, p_pref, p_cont]):
            return {"total": 0, "shown": 0, "items": []}

        # 构建非姓名维度（部门 + 号码各维度）的公共 SQL 过滤条件
        base_clauses: list[str] = []
        base_params: list[Any] = []
        if dept_kw:
            base_clauses.append("dept LIKE ?")
            base_params.append(f"%{dept_kw}%")
        if p_exact:
            base_clauses.append("phone = ?")
            base_params.append(p_exact)
        if p_tail:
            base_clauses.append("phone LIKE ?")
            base_params.append(f"%{p_tail}")
        if p_pref:
            base_clauses.append("phone LIKE ?")
            base_params.append(f"{p_pref}%")
        if p_cont:
            base_clauses.append("phone LIKE ?")
            base_params.append(f"%{p_cont}%")

        is_phone_query = bool(p_exact or p_tail or p_pref or p_cont)

        with self._connect() as conn:
            # 情况 1：未指定姓名（纯号码反查 / 尾号 / 中间号段 / 纯部门查询）
            if not raw_name_kw:
                where_sql = " AND ".join(base_clauses)
                total = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS cnt FROM contacts WHERE {where_sql}",
                        base_params,
                    ).fetchone()["cnt"]
                )
                rows = conn.execute(
                    f"SELECT name, dept, phone FROM contacts WHERE {where_sql} "
                    f"ORDER BY id ASC LIMIT ?",
                    base_params + [max_shown],
                ).fetchall()
                m_tag = "号码匹配" if is_phone_query else "精确匹配"
                items = [
                    {"name": r["name"], "dept": r["dept"], "phone": r["phone"], "match": m_tag}
                    for r in rows
                ]
                return {"total": total, "shown": len(items), "items": items}

            # 情况 2：包含姓名维度 —— 严格执行【等长整名优先锁】，防止问 2 字全名时混入 3 字同事！
            seen_ids: set[int] = set()
            merged_rows: list[dict[str, str]] = []

            def _append_rows(rows_fetched, match_label: str):
                for r in rows_fetched:
                    rid = int(r["id"])
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        merged_rows.append({
                            "name": r["name"],
                            "dept": r["dept"],
                            "phone": r["phone"],
                            "match": match_label,
                        })

            extra_where = (" AND " + " AND ".join(base_clauses)) if base_clauses else ""
            clean_cn = strip_name_suffix(norm_name_kw)
            has_explicit_suffix = norm_name_kw != clean_cn and bool(clean_cn)

            # 字母首字母查询（如 "zjg"）
            if "_" in raw_name_kw and re.fullmatch(r"[\u4e00-\u9fa5_]{2,5}", raw_name_kw):
                # ==================== 通配符 / 字数结构精确检索（如 "吴_文"、"林_文"、"吴_"） ====================
                pat = raw_name_kw
                pat_len = len(pat)

                # W1. 精确位置与字数匹配（如 base_name LIKE '林_文' 且 LENGTH(base_name) = 3）
                w1_rows = conn.execute(
                    f"SELECT id, name, dept, phone FROM contacts "
                    f"WHERE LENGTH(base_name) = ? AND base_name LIKE ?{extra_where} "
                    f"ORDER BY LENGTH(name) ASC, id ASC",
                    [pat_len, pat] + base_params,
                ).fetchall()
                _append_rows(w1_rows, "号码匹配" if is_phone_query else "精确匹配")

                # W2. 同音同位置通配（如表里无“林_文”，自动按 3 音节查 'lin * wen' 同音异字同事）
                if not merged_rows:
                    slot_pinyins: list[list[str]] = []
                    for idx, ch in enumerate(pat):
                        if ch == "_":
                            slot_pinyins.append(["[a-z]+"])
                        else:
                            svs, _, _ = expand_pinyin_variants(ch)
                            if idx == 0 and ch in SURNAME_POLYPHONES:
                                svs = list(dict.fromkeys(svs + SURNAME_POLYPHONES[ch]))
                            slot_pinyins.append(svs or ["[a-z]+"])

                    syl_regex_parts = [
                        f"(?:{'|'.join(opts)})" if opts != ["[a-z]+"] else "[a-z]+"
                        for opts in slot_pinyins
                    ]
                    full_py_re = re.compile(r"\| " + " ".join(syl_regex_parts) + r" \|")
                    cand_rows = conn.execute(
                        f"SELECT id, name, dept, phone, pinyin_std FROM contacts "
                        f"WHERE LENGTH(base_name) = ?{extra_where} ORDER BY id ASC",
                        [pat_len] + base_params,
                    ).fetchall()
                    w2_matched = [r for r in cand_rows if full_py_re.search(r["pinyin_std"])]
                    _append_rows(w2_matched, "同音匹配")

                # W3. 记忆错位智能容错（例如问“吴什么文 / 三个字姓吴最后一个字是文”，全表无 吴X文，但有“吴文波 / 吴文莱”！）
                known_chars = [c for c in pat if c != "_"]
                if not merged_rows and len(known_chars) >= 2:
                    char_conds = ["LENGTH(base_name) = ?"]
                    char_params: list[Any] = [pat_len]
                    if pat[0] != "_":
                        char_conds.append("base_name LIKE ?")
                        char_params.append(f"{pat[0]}%")
                        other_chars = known_chars[1:]
                    else:
                        other_chars = known_chars
                    for ch in other_chars:
                        char_conds.append("base_name LIKE ?")
                        char_params.append(f"%{ch}%")
                    w3_sql = " AND ".join(char_conds)
                    w3_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts WHERE {w3_sql}{extra_where} ORDER BY id ASC",
                        char_params + base_params,
                    ).fetchall()
                    _append_rows(w3_rows, "模糊匹配")

            elif re.fullmatch(r"[A-Za-z]+", raw_name_kw):
                alpha = raw_name_kw.lower()
                py_rows = conn.execute(
                    f"SELECT id, name, dept, phone FROM contacts WHERE initials LIKE ?{extra_where} "
                    f"ORDER BY CASE WHEN LENGTH(initials) = ? THEN 0 ELSE 1 END, LENGTH(name) ASC, id ASC",
                    [f"%{alpha}%", len(alpha)] + base_params,
                ).fetchall()
                _append_rows(py_rows, "同音匹配")
            elif len(clean_cn) == 1:
                # 单字查询（如“姓张的”、“老唐”->“唐”、“名字带弢的”）：天然属于局部匹配，召回所有包含该字的人员
                sub_rows = conn.execute(
                    f"SELECT id, name, dept, phone FROM contacts WHERE name LIKE ?{extra_where} "
                    f"ORDER BY LENGTH(base_name) ASC, id ASC",
                    [f"%{clean_cn}%"] + base_params,
                ).fetchall()
                _append_rows(sub_rows, "号码匹配" if is_phone_query else "精确匹配")
                if not merged_rows:
                    std_vars, _, _ = expand_pinyin_variants(clean_cn)
                    if std_vars:
                        py_conds = " OR ".join("pinyin_std LIKE ?" for _ in std_vars)
                        py_vals = [f"% {sv} %" for sv in std_vars]
                        py_rows = conn.execute(
                            f"SELECT id, name, dept, phone FROM contacts WHERE ({py_conds}){extra_where} "
                            f"ORDER BY LENGTH(base_name) ASC, id ASC",
                            py_vals + base_params,
                        ).fetchall()
                        _append_rows(py_rows, "同音匹配")
            else:
                # ==================== 查询词 >= 2 个汉字：四级严格字数边界策略 ====================
                q_len = len(clean_cn)
                std_vars, fuzzy_vars, _ = expand_pinyin_variants(clean_cn)

                # 【第 1 级】等长整名汉字精确匹配（如问 2 字“王涛”只配 base_name='王涛' 或带后缀 '王敏A'，绝不混入 3 字人名）
                if has_explicit_suffix:
                    eq_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts WHERE name = ?{extra_where} ORDER BY id ASC",
                        [norm_name_kw] + base_params,
                    ).fetchall()
                else:
                    eq_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts WHERE base_name = ?{extra_where} ORDER BY LENGTH(name) ASC, id ASC",
                        [clean_cn] + base_params,
                    ).fetchall()
                _append_rows(eq_rows, "号码匹配" if is_phone_query else "精确匹配")

                # 【第 2 级】等长整名标准同音并列（严格要求 LENGTH(base_name) = q_len，如 2 字“王涛”并列召回 2 字“王韬”，严禁 3 字混入）
                if std_vars and not has_explicit_suffix:
                    py_conds = " OR ".join("pinyin_std LIKE ?" for _ in std_vars)
                    py_vals = [f"%| {sv} |%" for sv in std_vars]
                    eq_hom_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts "
                        f"WHERE LENGTH(base_name) = ? AND ({py_conds}){extra_where} "
                        f"ORDER BY LENGTH(name) ASC, id ASC",
                        [q_len] + py_vals + base_params,
                    ).fetchall()
                    _append_rows(eq_hom_rows, "同音匹配")

                # 若【第 1 + 2 级】已找到等长整名同事，直接锁定返回！不再向 3 字子串或方言模糊音扩散！
                if not merged_rows:
                    # 【第 3 级】无任何等长整名同事时，说明用户可能只问了 3 字人名中的 2 个字（如问“明轩”找“陈明轩”） -> 汉字子串精确包含
                    sub_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts WHERE name LIKE ?{extra_where} "
                        f"ORDER BY LENGTH(base_name) ASC, id ASC",
                        [f"%{norm_name_kw}%"] + base_params,
                    ).fetchall()
                    _append_rows(sub_rows, "号码匹配" if is_phone_query else "精确匹配")

                if not merged_rows:
                    # 【第 4 级】全表无任何精确汉字命中（说明是语音 ASR 同音/口音错字）：
                    # 4A. 先查【等长整名】南方方言模糊音（如 ASR 把 2 字带后鼻音听成前鼻音，严格锁 LENGTH(base_name) = q_len，绝不误伤 3 字同事！）
                    if fuzzy_vars:
                        fz_conds = " OR ".join("pinyin_fuzzy LIKE ?" for _ in fuzzy_vars)
                        fz_vals = [f"%| {fv} |%" for fv in fuzzy_vars]
                        eq_fz_rows = conn.execute(
                            f"SELECT id, name, dept, phone FROM contacts "
                            f"WHERE LENGTH(base_name) = ? AND ({fz_conds}){extra_where} "
                            f"ORDER BY LENGTH(name) ASC, id ASC",
                            [q_len] + fz_vals + base_params,
                        ).fetchall()
                        _append_rows(eq_fz_rows, "同音匹配")

                    # 4B. 若等长模糊音也无结果，说明用户是用同音错字只问了 3 字人名里的双名（如语音说“铭轩”找“陈明轩”） -> 仅用标准拼音查音节子串（严禁用模糊音跨字数截断！）
                    if not merged_rows and std_vars:
                        sub_py_conds = " OR ".join("pinyin_std LIKE ?" for _ in std_vars)
                        sub_py_vals = [f"% {sv} %" for sv in std_vars]
                        sub_py_rows = conn.execute(
                            f"SELECT id, name, dept, phone FROM contacts WHERE ({sub_py_conds}){extra_where} "
                            f"ORDER BY LENGTH(base_name) ASC, id ASC",
                            sub_py_vals + base_params,
                        ).fetchall()
                        _append_rows(sub_py_rows, "同音匹配")

                    # 4C. 最后兜底：跳字顺序匹配（如“张国” -> “张建国”）
                    if not merged_rows:
                        skip_pat = "%" + "%".join(list(clean_cn)) + "%"
                        skip_rows = conn.execute(
                            f"SELECT id, name, dept, phone FROM contacts WHERE name LIKE ?{extra_where} "
                            f"ORDER BY LENGTH(base_name) ASC, id ASC",
                            [skip_pat] + base_params,
                        ).fetchall()
                        _append_rows(skip_rows, "模糊匹配")

            total = len(merged_rows)
            shown_items = merged_rows[:max_shown]
            return {
                "total": total,
                "shown": len(shown_items),
                "items": shown_items,
            }
