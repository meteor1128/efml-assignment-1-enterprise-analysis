# -*- coding: utf-8 -*-
"""只读：交叉覆盖、会计恒等式、report_id 一致性、员工量级、名录同名。"""
import re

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


def num(s):
    s = (s.astype(str).str.replace("¥", "", regex=False).str.replace("￥", "", regex=False)
         .str.replace(",", "", regex=False))
    return pd.to_numeric(s.replace({"": None, "--": None, "NA": None, "N/A": None}), errors="coerce")


def norm(df):
    d = df.copy()
    scale = d["amount_unit"].str.strip().map({"元": 1 / 10000, "万元": 1.0, "百万元": 100.0})
    for c in COLS:
        d[c] = num(d[c]) * scale
    d["employees"] = num(d["employees"])
    return d


prof = raw(D / "enterprise_profile.xlsx")
reg = raw(D / "enterprise_registry.csv")
fin = pd.concat([norm(raw(D / "financial_batch_1.csv")),
                 norm(raw(D / "financial_batch_2.xlsx"))]).drop_duplicates(
    subset=["firm_id", "report_year"])

pkeys = set(zip(prof["firm_id"], prof["report_year"]))
fkeys = set(zip(fin["firm_id"], fin["report_year"].astype(str)))
print("profile 键:", len(pkeys), "| finance 唯一键:", len(fkeys))
print("交集(inner 预期行数):", len(pkeys & fkeys))
print("profile 有、finance 无:", len(pkeys - fkeys), "| finance 有、profile 无:", len(fkeys - pkeys))

# 会计恒等式（>0.03 万元）
m = fin.dropna(subset=["assets", "liabilities", "equity"]).copy()
m["diff"] = (m["assets"] - m["liabilities"] - m["equity"]).abs()
print("恒等式可检行:", len(m), "| 超 0.03 万元:", int((m["diff"] > 0.03).sum()),
      "| 超 1 万元:", int((m["diff"] > 1).sum()))

# report_id 与 firm/year 一致性
pat = re.compile(r"^REP-(E\d{6})-(\d{4})-(\d+)$")
bad = []
for r in fin.itertuples():
    mt = pat.match(str(r.report_id))
    if not mt or mt.group(1) != r.firm_id or mt.group(2) != str(r.report_year):
        bad.append((r.firm_id, r.report_year, r.report_id))
print("report_id 不符合 REP-<firm>-<year>-n 或与键不一致:", len(bad), bad[:5])

# 员工数
e = fin["employees"]
print("员工数: 缺失", int(e.isna().sum()), "| 负值", int((e < 0).sum()),
      "| 非整数", int(((e % 1) != 0).sum()), "| >10万", int((e > 100000).sum()),
      "| >1万", int((e > 10000).sum()))

# 名录同名
vc = reg["firm_name"].value_counts()
print("名录重名:", vc[vc > 1].to_dict())
dupnames = reg[reg["firm_name"].isin(vc[vc > 1].index)].sort_values("firm_name")
print(dupnames[["firm_id", "firm_name", "established_date"]].to_string(index=False))

print("名录 exit_date 非空:", int((reg["exit_date"].str.strip() != "").sum()))
print("营收=0 行:", int((fin["revenue"] == 0).sum()), "| 营收缺失:", int(fin["revenue"].isna().sum()))
print("零营收+员工=0 组合:", int(((fin["revenue"] == 0) & (fin["employees"] == 0)).sum()))
