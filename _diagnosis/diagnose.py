# -*- coding: utf-8 -*-
"""只读诊断：不改任何数据文件，仅输出结构/问题清单。"""
import json
import os
from pathlib import Path

import pandas as pd

D = Path(r"D:/中大/经济金融机器学习/个人综合作业-latest/第一题/data")
OUT = Path(r"D:/中大/经济金融机器学习/个人综合作业-latest/第一题/_diagnosis")
OUT.mkdir(exist_ok=True)

FILES = {
    "enterprise_profile.xlsx": "左表·企业基本信息",
    "enterprise_registry.csv": "名录·重点企业",
    "financial_batch_1.csv": "右表·财务指标第1批",
    "financial_batch_2.xlsx": "右表·财务指标第2批",
}

PLACEHOLDERS = {"--", "—", "-", "NA", "N/A", "nan", "NaN", "null", "NULL", "无", "未知", ""}


def read_raw(p: Path) -> pd.DataFrame:
    if p.suffix.lower() == ".csv":
        for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                return pd.read_csv(p, dtype=str, keep_default_na=False, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise RuntimeError("编码无法识别")
    return pd.read_excel(p, dtype=str, keep_default_na=False, engine="openpyxl")


report = {}
for fn, label in FILES.items():
    p = D / fn
    df = read_raw(p)
    cols = list(df.columns)
    info = {
        "label": label,
        "shape": list(df.shape),
        "columns": cols,
        "dtypes_raw": {c: str(df[c].dtype) for c in cols},
        "null_count_raw": {c: int((df[c].astype(str).str.strip() == "").sum()) for c in cols},
        "full_duplicates": int(df.duplicated().sum()),
        "duplicate_rows_sample": df[df.duplicated()].head(6).to_dict(orient="records"),
        "per_column": {},
    }
    for c in cols:
        s = df[c].astype(str)
        stripped = s.str.strip()
        vals = stripped.value_counts()
        num_try = pd.to_numeric(stripped.replace(list(PLACEHOLDERS), None), errors="coerce")
        entry = {
            "unique": int(stripped.nunique(dropna=False)),
            "top5": {str(k): int(v) for k, v in vals.head(5).items()},
            "leading_or_trailing_space": int((s != stripped).sum()),
            "placeholder_like": {k: int(v) for k, v in vals.items() if k.strip() in PLACEHOLDERS},
            "non_numeric_text": None,
            "numeric_range": None,
        }
        bad = stripped[(num_try.isna()) & (~stripped.isin(PLACEHOLDERS)) & (stripped != "")]
        if len(bad) > 0 and len(bad) < len(stripped):
            entry["non_numeric_text"] = {str(k): int(v) for k, v in bad.value_counts().head(8).items()}
        if num_try.notna().sum() > len(stripped) * 0.8:
            entry["numeric_range"] = [float(num_try.min()), float(num_try.max()),
                                      int(num_try.isna().sum())]
        info["per_column"][c] = entry
    report[fn] = info

# 关键键检查（按可能键列名探测）
for fn, info in report.items():
    cols = info["columns"]
    key_candidates = [c for c in cols if any(k in c.lower() for k in
                      ("code", "id", "编号", "代码", "企业", "ent_"))]
    info["key_candidates"] = key_candidates

(OUT / "diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

# 控制台摘要
for fn, info in report.items():
    print("=" * 70)
    print(fn, "|", info["label"], "| shape", info["shape"], "| 全行重复", info["full_duplicates"])
    print("columns:", info["columns"])
    for c, e in info["per_column"].items():
        print(f"  - {c}: 唯一{e['unique']}, 空白格{e['leading_or_trailing_space']}, "
              f"占位{e['placeholder_like'] or '{}'}, 非数值文本{e['non_numeric_text'] or '—'}, "
              f"范围{e['numeric_range'] or '—'}")
