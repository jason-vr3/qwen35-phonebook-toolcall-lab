"""
第 1 步（A）：将通讯录 Excel (.xlsx) 或 CSV 表格导入本地 SQLite 数据库 (data/contacts.db)，
自动构建原名、去后缀名、多音姓氏拼音、南方平翘舌/前后鼻音模糊音与手机号多维索引。

用法示例：
  python scripts/1_build_db.py --input data/contacts_sample.csv
  python scripts/1_build_db.py --input data/contacts.xlsx
"""

import argparse
from pathlib import Path
import sqlite3
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.db_search import build_phonetic_columns
from app.prompts import load_contacts_records


def build_database(input_file: Path, db_file: Path) -> int:
    records = load_contacts_records(input_file)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("DROP TABLE IF EXISTS contacts")
        conn.execute(
            """
            CREATE TABLE contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                base_name TEXT NOT NULL,
                phone TEXT NOT NULL,
                dept TEXT NOT NULL,
                pinyin_std TEXT NOT NULL,
                pinyin_fuzzy TEXT NOT NULL,
                initials TEXT NOT NULL
            )
            """
        )

        rows_to_insert = []
        for r in records:
            base_name, py_std, py_fuzzy, initials = build_phonetic_columns(r["name"])
            rows_to_insert.append(
                (
                    r["name"],
                    base_name,
                    r["phone"],
                    r["dept"],
                    py_std,
                    py_fuzzy,
                    initials,
                )
            )

        conn.executemany(
            """
            INSERT INTO contacts (
                name, base_name, phone, dept,
                pinyin_std, pinyin_fuzzy, initials
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.execute("CREATE INDEX idx_contacts_name ON contacts(name)")
        conn.execute("CREATE INDEX idx_contacts_base_name ON contacts(base_name)")
        conn.execute("CREATE INDEX idx_contacts_phone ON contacts(phone)")
        conn.execute("CREATE INDEX idx_contacts_dept ON contacts(dept)")
        conn.commit()
    finally:
        conn.close()

    return len(records)


def main():
    parser = argparse.ArgumentParser(description="导入通讯录表格到本地多维拼音/方言索引 SQLite 数据库")
    parser.add_argument(
        "--input",
        type=str,
        default=str(ROOT_DIR / "data" / "contacts_sample.csv"),
        help="通讯录 Excel (.xlsx) 或 CSV 文件路径（包含表头：姓名、手机号、部门）",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(ROOT_DIR / "data" / "contacts.db"),
        help="输出的 SQLite 数据库文件路径",
    )
    args = parser.parse_args()

    count = build_database(Path(args.input), Path(args.db))
    print(f"[成功] 已将 {count} 条通讯录记录及多音字/方言模糊音索引导入: {args.db}")


if __name__ == "__main__":
    main()
