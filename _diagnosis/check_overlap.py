# -*- coding: utf-8 -*-
"""只读：单位归一后判定跨批同键是"真冲突"还是"单位差异"。"""
import pandas as pd
from pathlib import Path

D = Path(r"D:/中大/经济金融机器学习/个人综合作业-latest/第一题/data")
COLS = ["revenue", "net_profit", "assets", "liabilities", "equity"]


def raw(p):
    if p.suffix.lower() == ".csv":
        for e in ("utf-8-sig", "utf-8", "gbk"):
            try:
                return pd.read_csv(p, dtype=str, keep_default_na=False, encoding=e)
            except UnicodeDecodeError:
                pass
    return pd.read_excel(p, dtype=str, keep_default_na=False, engine="openpyxl")


def clean(s):
    s = (s.astype(str).str.replace("¥", "", regex=False)
         .str.replace("￥", "", regex=False).str.replace(",", "", regex=False))
    return pd.to_numeric(s.replace({"": None, "--": None, "NA": None, "N/A": None}), errors="coerce")


def norm(df):
    d = df.copy()
    u = d["amount_unit"].str.strip()
    d["_scale"] = u.map({"元": 1 / 10000, "万元": 1.0, "百万元": 100.0})
    for c in COLS:
        d[c] = clean(d[c]) * d["_scale"]
    d["employees"] = clean(d["employees"])
    return d


f1, f2 = raw(D / "financial_batch_1.csv"), raw(D / "financial_batch_2.xlsx")
n1, n2 = norm(f1), norm(f2)
print("空单位行（五项金额应置缺失）:", int(n1["_scale"].isna().sum()), int(n2["_scale"].isna().sum()))
d1, d2 = n1.drop_duplicates(), n2.drop_duplicates()
print("去重:", len(f1), "->", len(d1), "|", len(f2), "->", len(d2))
pool = pd.concat([d1, d2], ignore_index=True)
print("两批合并:", len(pool))
keys = ["firm_id", "report_year"]
dup = pool[pool.duplicated(subset=keys, keep=False)]
print("合并后同键行:", len(dup), "| 键对数:", dup[keys].drop_duplicates().shape[0])

conf = same = 0
conf_examples = []
for k, g in pool.groupby(keys, dropna=False):
    if len(g) < 2:
        continue
    sub = g[COLS]
    differ = (sub.max() - sub.min()).abs().fillna(0) > 1e-6
    if differ.any():
        conf += 1
        if len(conf_examples) < 3:
            conf_examples.append((k, g[["amount_unit"] + COLS + ["employees"]].to_dict("records")))
    else:
        same += 1
print("归一后: 仍冲突", conf, "| 一致(可直接去重)", same)
print("唯一企业-年键:", pool[keys].drop_duplicates().shape[0])
print("示例冲突:", conf_examples)

# 员工数异常与文本污染定位
emp = pd.concat([clean(f1["employees"]), clean(f2["employees"])])
print("员工负值:", int((emp < 0).sum()), "| >10万:", int((emp > 100000).sum()))
big = pd.concat([f1.assign(_b="b1"), f2.assign(_b="b2")])[clean(pd.concat([f1["employees"], f2["employees"]])) > 100000]
print(big[["firm_id", "report_year", "amount_unit", "employees"]].to_string())
