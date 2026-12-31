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

            # 情况 2：包含姓名维度 —— 执行【精确/子串匹配 + 同音字并列补充 + 南方模糊音兜底】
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

            # 2A. 汉字精确与子串包含匹配（同时支持 raw_name_kw 与 '陈静一'->'陈静1'）
            if norm_name_kw != raw_name_kw:
                exact_sql = f"(name LIKE ? OR name LIKE ?){extra_where}"
                exact_params = [f"%{raw_name_kw}%", f"%{norm_name_kw}%"] + base_params
            else:
                exact_sql = f"name LIKE ?{extra_where}"
                exact_params = [f"%{raw_name_kw}%"] + base_params

            exact_rows = conn.execute(
                f"SELECT id, name, dept, phone FROM contacts WHERE {exact_sql} "
                f"ORDER BY CASE WHEN name = ? OR base_name = ? THEN 0 ELSE 1 END, LENGTH(name) ASC, id ASC",
                exact_params + [norm_name_kw, strip_name_suffix(norm_name_kw)],
            ).fetchall()
            _append_rows(exact_rows, "号码匹配" if is_phone_query else "精确匹配")

            # 2B. 标准同音字（含多音姓氏，如 欧<->区、王涛<->王韬）并列召回！
            # 当用户输入 2 字及以上全名/词组时，即使已有精确匹配，也并列召回同音异字同事并带部门展示；
            # 当用户输入单字（如姓氏“张”）且已有精确匹配时，不展开全部同音单字以免噪音过大。
            clean_cn = strip_name_suffix(norm_name_kw)
            if re.fullmatch(r"[A-Za-z]+", raw_name_kw):
                alpha = raw_name_kw.lower()
                py_rows = conn.execute(
                    f"SELECT id, name, dept, phone FROM contacts WHERE initials LIKE ?{extra_where} "
                    f"ORDER BY LENGTH(name) ASC, id ASC",
                    [f"%{alpha}%"] + base_params,
                ).fetchall()
                _append_rows(py_rows, "同音匹配")
            elif clean_cn and (len(clean_cn) >= 2 or len(merged_rows) == 0):
                std_vars, fuzzy_vars, _ = expand_pinyin_variants(clean_cn)

                if std_vars:
                    if len(clean_cn) >= 2 and len(merged_rows) > 0:
                        # 已有精确匹配时，并列补充【整名同音异字】同事（如 查"王涛"并列补充"王韬"）
                        py_conds = " OR ".join("pinyin_std LIKE ?" for _ in std_vars)
                        py_vals = [f"%| {sv} |%" for sv in std_vars]
                    else:
                        # 无精确汉字命中时，支持音节子串同音搜索（如 问"铭轩"命中"陈明轩"）
                        py_conds = " OR ".join("pinyin_std LIKE ?" for _ in std_vars)
                        py_vals = [f"% {sv} %" for sv in std_vars]

                    std_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts WHERE ({py_conds}){extra_where} "
                        f"ORDER BY LENGTH(name) ASC, id ASC",
                        py_vals + base_params,
                    ).fetchall()
                    _append_rows(std_rows, "同音匹配")

                # 2C. 南方/广东口音模糊音（平翘舌 z/zh, c/ch, s/sh + 前后鼻音 in/ing, en/eng, an/ang）
                if fuzzy_vars and (len(merged_rows) == 0 or len(clean_cn) >= 2):
                    if len(merged_rows) > 0:
                        fz_conds = " OR ".join("pinyin_fuzzy LIKE ?" for _ in fuzzy_vars)
                        fz_vals = [f"%| {fv} |%" for fv in fuzzy_vars]
                    else:
                        fz_conds = " OR ".join("pinyin_fuzzy LIKE ?" for _ in fuzzy_vars)
                        fz_vals = [f"% {fv} %" for fv in fuzzy_vars]

                    fz_rows = conn.execute(
                        f"SELECT id, name, dept, phone FROM contacts WHERE ({fz_conds}){extra_where} "
                        f"ORDER BY LENGTH(name) ASC, id ASC",
                        fz_vals + base_params,
                    ).fetchall()
                    _append_rows(fz_rows, "同音匹配")

            # 2D. 跳字顺序兜底（如 "张国" -> "张建国"）
            if not merged_rows and len(clean_cn) >= 2:
                skip_pat = "%" + "%".join(list(clean_cn)) + "%"
                skip_rows = conn.execute(
                    f"SELECT id, name, dept, phone FROM contacts WHERE name LIKE ?{extra_where} "
                    f"ORDER BY LENGTH(name) ASC, id ASC",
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
