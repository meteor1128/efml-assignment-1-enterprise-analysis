# -*- coding: utf-8 -*-
"""只读深度诊断：键对重复、跨批重叠冲突、单位与异常计数。不改任何数据。"""
import json
from pathlib import Path

import pandas as pd

D = Path(r"D:/中大/经济金融机器学习/个人综合作业-latest/第一题/data")
OUT = Path(r"D:/中大/经济金融机器学习/个人综合作业-latest/第一题/_diagnosis")


def raw(p: Path) -> pd.DataFrame:
    if p.suffix.lower() == ".csv":
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                return pd.read_csv(p, dtype=str, keep_default_na=False, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise RuntimeError(p)
    return pd.read_excel(p, dtype=str, keep_default_na=False, engine="openpyxl")


prof = raw(D / "enterprise_profile.xlsx")
reg = raw(D / "enterprise_registry.csv")
f1 = raw(D / "financial_batch_1.csv")
f2 = raw(D / "financial_batch_2.xlsx")
fin = pd.concat([f1.assign(_batch="batch1"), f2.assign(_batch="batch2")], ignore_index=True)

out = {}

# 1) 键对重复
for name, df, keys in [("profile", prof, ["firm_id", "report_year"]),
                       ("registry", reg, ["firm_id"]),
                       ("fin_b1", f1, ["firm_id", "report_year"]),
                       ("fin_b2", f2, ["firm_id", "report_year"]),
                       ("fin_pool", fin, ["firm_id", "report_year"])]:
    dup = df[df.duplicated(subset=keys, keep=False)]
    out[f"keydup_{name}"] = {"rows": int(len(dup)), "pairs": int(dup[keys].drop_duplicates().shape[0])}

# 2) report_id 重复
out["report_id_dup"] = {
    "batch1": int(f1["report_id"].duplicated(keep=False).sum()),
    "batch2": int(f2["report_id"].duplicated(keep=False).sum()),
    "cross": int(fin["report_id"].duplicated(keep=False).sum()),
}

# 3) 跨批同键不同值（2021/2022 重叠）
num_cols = ["revenue", "net_profit", "assets", "liabilities", "equity", "employees"]
def tonum(s):
    s = s.astype(str).str.replace("¥", "", regex=False).str.replace("￥", "", regex=False)
    s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s.replace({"": None, "--": None, "NA": None, "N/A": None}), errors="coerce")

b1 = f1.assign(**{c: tonum(f1[c]) for c in num_cols})
b2 = f2.assign(**{c: tonum(f2[c]) for c in num_cols})
ov_years = sorted(set(b1["report_year"]) & set(b2["report_year"]))
pairs1 = b1[b1["report_year"].isin(ov_years)].set_index(["firm_id", "report_year"])
pairs2 = b2[b2["report_year"].isin(ov_years)].set_index(["firm_id", "report_year"])
common_idx = pairs1.index.intersection(pairs2.index)
conf = 0
for (fid, yr) in common_idx:
    a, b = pairs1.loc[(fid, yr)], pairs2.loc[(fid, yr)]
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        conf += 1
        continue
    if any((pd.notna(a[c]) and pd.notna(b[c]) and abs(a[c] - b[c]) > 1e-9) for c in num_cols):
        conf += 1
out["overlap"] = {"years": ov_years, "common_keys": int(len(common_idx)),
                  "conflicting_keys": int(conf),
                  "only_b1": int(len(pairs1.index.difference(pairs2.index))),
                  "only_b2": int(len(pairs2.index.difference(pairs1.index)))}

# 4) 单位分布与空单位
out["amount_unit"] = {
    "b1": f1["amount_unit"].value_counts(dropna=False).to_dict(),
    "b2": f2["amount_unit"].value_counts(dropna=False).to_dict(),
}
out["empty_unit_ids"] = {
    "b1": b1[b1["amount_unit"].str.strip() == ""].index.tolist(),
    "b2": b2[b2["amount_unit"].str.strip() == ""].index.tolist(),
}

# 5) 异常计数
out["anomaly"] = {
    "employees_negative_b1": int((b1["employees"] < 0).sum()),
    "employees_negative_b2": int((b2["employees"] < 0).sum()),
    "employees_over_100k": int((fin.pipe(lambda x: tonum(x["employees"])) > 100000).sum()),
    "assets_negative_b1": int((b1["assets"] < 0).sum()),
    "assets_negative_b2": int((b2["assets"] < 0).sum()),
    "liabilities_negative": int((tonum(fin["liabilities"]) < 0).sum()),
    "revenue_negative": int((tonum(fin["revenue"]) < 0).sum()),
}

# 6) 文本污染
s = fin["revenue"].astype(str)
out["text_dirty"] = {
    "currency_symbol": int(s.str.contains("[¥￥]", regex=True).sum()),
    "thousand_comma": int(s.str.contains(",", regex=False).sum()),
    "parentheses_negative": int(s.str.contains(r"^\(.*\)$", regex=True).sum()),
    "sample": s[s.str.contains("[¥￥,]", regex=True)].head(5).tolist(),
}

# 7) 覆盖关系
ids = {"profile": set(prof["firm_id"]), "registry": set(reg["firm_id"]),
       "b1": set(f1["firm_id"]), "b2": set(f2["firm_id"])}
out["firm_coverage"] = {
    "profile": len(ids["profile"]), "registry": len(ids["registry"]),
    "b1": len(ids["b1"]), "b2": len(ids["b2"]),
    "fin_union": len(ids["b1"] | ids["b2"]),
    "profile_not_in_fin": len(ids["profile"] - (ids["b1"] | ids["b2"])),
    "fin_not_in_profile": len((ids["b1"] | ids["b2"]) - ids["profile"]),
    "registry_not_in_profile": len(ids["registry"] - ids["profile"]),
}

# 8) 日期/类别样例
out["dates"] = {
    "established_unique": sorted(reg["established_date"].unique().tolist())[:10],
    "published_unique": sorted(reg["published_date"].unique().tolist())[:15],
    "exit_nonnull": int((reg["exit_date"].str.strip() != "").sum()),
}
out["categories"] = {
    "industry": prof["industry"].value_counts(dropna=False).to_dict(),
    "district": prof["district"].value_counts(dropna=False).to_dict(),
    "enterprise_type": prof["enterprise_type"].value_counts(dropna=False).to_dict(),
}

# 9) 完整重复明细
out["full_dup_rows"] = {
    "b1": f1[f1.duplicated(keep=False)].to_dict(orient="records")[:6],
    "b2": f2[f2.duplicated(keep=False)].to_dict(orient="records")[:6],
}

# 10) profile 缺期
cnt = prof.groupby("firm_id").size().value_counts().sort_index().to_dict()
out["profile_periods_per_firm"] = {int(k): int(v) for k, v in cnt.items()}

(OUT / "diagnosis_deep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
