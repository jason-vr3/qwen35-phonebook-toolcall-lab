"""
通讯录 AI 客服共享提示词、OpenAI 标准 Tool Calling 工具定义与零依赖表格读取工具。
注意：训练集生成 (scripts/2_generate_sft_data.py)、Colab 微调、Ollama 部署与业务后端
均严格共用此处的 SYSTEM_PROMPT 与 CONTACT_TOOLS，100% 遵循 OpenAI / Qwen3.5 原生工具调用规范。
"""

import csv
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

SYSTEM_PROMPT = (
    "你是企业内部通讯录智能查询客服助手。\n"
    "1. 当用户查询人员、部门或电话号码（含语音ASR转写口语）时，请调用 search_contacts 工具：自动将部门简称与ASR同音错词归正为标准部门名，剥离老/小/总/工/主任/书记/姐/哥等称呼，并将幺/洞/两/拐/双/三个等语音数字转为纯阿拉伯数字。\n"
    "2. 收到工具返回的检索结果后，请严格依据结果用简短自然的中文客服语气回答：\n"
    "- 每条结果必须带上【部门 + 姓名(保留1/2/A等原表后缀) + 手机号】，严禁编造或修改任何一位数字；\n"
    "- 若结果含同音或近音同事，一并带部门列出并注明（同音）；\n"
    "- 单次最多播报前3条，若总匹配人数超过3人，须告知总人数并引导补充部门、姓名或手机尾号缩小范围。\n"
    "3. 若用户只是日常问候或询问与通讯录查询无关的内容，无需调用工具，直接简短礼貌回复。"
)

# 100% 遵循 OpenAI Function Calling / Qwen3.5 原生 tools 规范的工具定义
CONTACT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_contacts",
            "description": "多维度检索企业内部通讯录，支持按姓名、名字中的一两个字、标准部门名、完整11位手机号、手机尾号后几位、开头号段或中间包含数字进行单条件或组合查询。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "姓名、名字中的一两个字，或带单字通配符'_'的姓名模式（如'林什么文'/'三个字姓林最后一个字是文'填'林_文'，'两个字姓吴'填'吴_'；须去掉老/小/总/工/主任/姐/哥等称呼；陈静一/二转为陈静1/2）",
                    },
                    "dept": {
                        "type": "string",
                        "description": "归正后的企业标准部门名称或部门关键词（自动纠正语音ASR同音错别字与口语简称）",
                    },
                    "phone_exact": {
                        "type": "string",
                        "description": "完整的11位纯阿拉伯数字手机号",
                    },
                    "phone_tail": {
                        "type": "string",
                        "description": "手机号末尾后几位数字（如后四位尾号，纯阿拉伯数字）",
                    },
                    "phone_prefix": {
                        "type": "string",
                        "description": "手机号开头前几位号段数字（纯阿拉伯数字）",
                    },
                    "phone_contains": {
                        "type": "string",
                        "description": "手机号中间或任意位置包含的连续数字片段（纯阿拉伯数字）",
                    },
                },
                "required": [],
            },
        },
    }
]


def clean_phone(val: str) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    s = re.sub(r"[\s\-]+", "", s)
    if s.startswith("+86"):
        s = s[3:]
    return s


def _col_letters_to_idx(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def _read_xlsx_rows(path: Path) -> list[list[str]]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("a:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))

        sheet_files = sorted(
            n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)
        )
        if not sheet_files:
            raise ValueError(f"未在 Excel 文件中找到工作表: {path}")

        root = ET.fromstring(z.read(sheet_files[0]))
        table: list[list[str]] = []
        for row_el in root.findall(".//a:sheetData/a:row", ns):
            cell_map: dict[int, str] = {}
            max_col = -1
            for c_el in row_el.findall("a:c", ns):
                ref = c_el.attrib.get("r", "")
                col_letters = re.sub(r"\d+", "", ref)
                col_idx = _col_letters_to_idx(col_letters) if col_letters else (max_col + 1)
                max_col = max(max_col, col_idx)

                c_type = c_el.attrib.get("t")
                v_el = c_el.find("a:v", ns)
                t_el = c_el.find(".//a:t", ns)
                if c_type == "s" and v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)]
                elif c_type == "inlineStr" and t_el is not None:
                    val = t_el.text or ""
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                else:
                    val = ""
                cell_map[col_idx] = val.strip()

            if max_col >= 0:
                table.append([cell_map.get(i, "") for i in range(max_col + 1)])
        return table


def _read_csv_rows(path: Path) -> list[list[str]]:
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                return [[cell.strip() for cell in row] for row in csv.reader(f)]
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"无法识别 CSV 文件编码: {last_err}")


def load_contacts_records(file_path: str | Path) -> list[dict[str, str]]:
    """
    读取通讯录 .xlsx 或 .csv 文件，自动识别 `姓名`、`手机号`、`部门` 列（忽略 `名次` 等多余列）。
    返回: [{"name": "...", "phone": "...", "dept": "..."}, ...]
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到通讯录文件: {path}")

    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        rows = _read_xlsx_rows(path)
    elif suffix == ".csv":
        rows = _read_csv_rows(path)
    else:
        raise ValueError(f"不支持的文件格式 {suffix}，请提供 .xlsx 或 .csv 文件")

    if not rows:
        return []

    headers = [h.strip() for h in rows[0]]
    try:
        name_idx = headers.index("姓名")
        phone_idx = headers.index("手机号")
    except ValueError:
        raise ValueError(f"表头必须包含 '姓名' 和 '手机号'，当前表头为: {headers}")

    dept_idx = headers.index("部门") if "部门" in headers else -1

    records: list[dict[str, str]] = []
    for r in rows[1:]:
        name = r[name_idx].strip() if name_idx < len(r) else ""
        phone = clean_phone(r[phone_idx]) if phone_idx < len(r) else ""
        dept = r[dept_idx].strip() if (dept_idx >= 0 and dept_idx < len(r)) else "未分配部门"
        if not dept:
            dept = "未分配部门"
        if name and phone:
            records.append({"name": name, "phone": phone, "dept": dept})

    return records
