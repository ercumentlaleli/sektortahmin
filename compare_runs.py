"""İki aylık çalıştırmanın sonuçlarını karşılaştırır (SÜE ve Yİ-ÜFE).

Kullanım:
    python compare_runs.py --old 2026-11 --new 2026-12

Çıktı: outputs/<new>/Karsilastirma_<old>_<new>.xlsx
Karşılaştırılan değer: yıllık ortalama değişim; gerçekleşen yıllarda gerçekleşen, diğer yıllarda yakınsamalı tahmin.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
MODELS = {"SÜE": "app_data", "Yİ-ÜFE": "ufe/app_data"}
VAL = "Yakınsamalı tahmin büyüme %"
ACT = "Gerçekleşen büyüme %"


def value(a: pd.DataFrame) -> pd.Series:
    return a[VAL].fillna(a[ACT]) if VAL in a.columns else a["Model / Tahmin büyüme %"].fillna(a[ACT])


def load(run: str, sub: str) -> dict | None:
    d = OUT / run / sub
    if not (d / "annual.csv").exists():
        return None
    r = {n: pd.read_csv(d / f"{n}.csv") for n in ["annual", "models"]}
    for n in ["performance", "assumptions_annual"]:
        r[n] = pd.read_csv(d / f"{n}.csv") if (d / f"{n}.csv").exists() else pd.DataFrame()
    r["run_info"] = pd.read_csv(d / "run_info.csv", index_col=0)["Değer"]
    return r


def compare_model(o: dict, n: dict, old: str, new: str) -> dict[str, pd.DataFrame]:
    ao, an = o["annual"].copy(), n["annual"].copy()
    ao["v"], an["v"] = value(ao), value(an)
    ao["tür"], an["tür"] = ao["Tür"], an["Tür"]
    m = ao[["NACE", "Yıl", "v", "tür"]].merge(an[["NACE", "Yıl", "v", "tür"]], on=["NACE", "Yıl"], suffixes=(f" {old}", f" {new}"))
    m["Fark (puan)"] = m[f"v {new}"] - m[f"v {old}"]
    years = sorted(y for y in m["Yıl"].unique() if y >= m.loc[m[f"tür {new}"].str.startswith("Tahmin"), "Yıl"].min() - 1)

    med = m[m["Yıl"].isin(years)].groupby("Yıl").agg(**{
        f"Medyan {old}": (f"v {old}", "median"), f"Medyan {new}": (f"v {new}", "median"),
        "Medyan fark (puan)": ("Fark (puan)", "median"), "Ortalama |fark| (puan)": ("Fark (puan)", lambda x: x.abs().mean()),
        "Yukarı revize sektör": ("Fark (puan)", lambda x: int((x > 0.05).sum())),
        "Aşağı revize sektör": ("Fark (puan)", lambda x: int((x < -0.05).sum()))}).reset_index()

    names = n["models"].set_index("NACE")
    wide = m[m["Yıl"].isin(years)].pivot(index="NACE", columns="Yıl", values=[f"v {old}", f"v {new}", "Fark (puan)"])
    wide.columns = [f"{y} {c.replace('v ', '')}" if not c.startswith("Fark") else f"{y} fark" for c, y in wide.columns]
    wide = wide[[c for y in years for c in (f"{y} {old}", f"{y} {new}", f"{y} fark") if c in wide.columns]]
    mo = o["models"].set_index("NACE")["Model"]
    wide.insert(0, "Ad", names["Ad"])
    wide.insert(1, "Düzey", names["Düzey"])
    wide.insert(2, f"Model {old}", mo)
    wide.insert(3, f"Model {new}", names["Model"])
    wide.insert(4, "Model değişti", np.where(wide[f"Model {old}"] != wide[f"Model {new}"], "Evet", ""))

    fc_years = [y for y in years if y >= max(years) - 6 and y > years[0]]
    key_year = fc_years[1] if len(fc_years) > 1 else years[-1]
    top = m[m["Yıl"] == key_year].assign(Ad=lambda d: d["NACE"].map(names["Ad"]))
    top = pd.concat([top.nlargest(10, "Fark (puan)"), top.nsmallest(10, "Fark (puan)")])[
        ["NACE", "Ad", f"v {old}", f"v {new}", "Fark (puan)"]].rename(columns={f"v {old}": f"{key_year} {old}", f"v {new}": f"{key_year} {new}"})

    asm = pd.DataFrame()
    if not o["assumptions_annual"].empty and not n["assumptions_annual"].empty:
        so, sn = o["assumptions_annual"].set_index("Yıl"), n["assumptions_annual"].set_index("Yıl")
        cols = [c for c in sn.columns if c in so.columns]
        asm = pd.concat({old: so[cols], new: sn[cols], "Fark": sn[cols] - so[cols]}, axis=1).loc[lambda d: d.index >= min(years) - 1]
        asm.columns = [f"{c} – {k}" for k, c in asm.columns]

    perf = pd.DataFrame()
    if not o["performance"].empty and not n["performance"].empty:
        po = o["performance"].groupby("Ölçüt")[["RMSE", "Theil U (naif'e göre)"]].median()
        pn = n["performance"].groupby("Ölçüt")[["RMSE", "Theil U (naif'e göre)"]].median()
        perf = po.join(pn, lsuffix=f" {old}", rsuffix=f" {new}")

    info = pd.concat([o["run_info"].rename(old), n["run_info"].rename(new)], axis=1)
    info = info.loc[[i for i in info.index if not str(i).startswith("Modellenemeyen")]]
    info["Değişti"] = np.where(info[old].astype(str) != info[new].astype(str), "Evet", "")
    return {"Yıllık medyan": med, "Sektör bazında": wide.reset_index(), f"En büyük revizyonlar {key_year}": top,
            "Varsayımlar": asm.reset_index() if len(asm) else asm, "Tahmin performansı": perf.reset_index() if len(perf) else perf,
            "Veri dönemleri": info.reset_index().rename(columns={"index": "Bilgi"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    args = ap.parse_args()
    out = OUT / args.new / f"Karsilastirma_{args.old}_{args.new}.xlsx"
    res = {}
    for label, sub in MODELS.items():
        o, n = load(args.old, sub), load(args.new, sub)
        if o and n:
            res[label] = compare_model(o, n, args.old, args.new)
    with pd.ExcelWriter(out, engine="xlsxwriter") as xw:
        fmt = xw.book.add_format({"num_format": "0.00"})
        for label, tabs in res.items():
            for name, df in tabs.items():
                if df is None or df.empty:
                    continue
                sh = f"{label} {name}"[:31]
                df.to_excel(xw, sheet_name=sh, index=False)
                ws = xw.sheets[sh]
                ws.set_column(0, len(df.columns), 16, fmt)
                if "Ad" in df.columns:
                    ws.set_column(list(df.columns).index("Ad"), list(df.columns).index("Ad"), 45)
                if name in ("Veri dönemleri", "Varsayımlar"):
                    ws.set_column(0, len(df.columns), 30)
                ws.freeze_panes(1, 1)
                for j, c in enumerate(df.columns):
                    if "fark" in str(c).lower() or "Fark" in str(c):
                        ws.conditional_format(1, j, len(df), j, {"type": "3_color_scale", "min_color": "#F8696B",
                                                                 "mid_type": "num", "mid_value": 0, "mid_color": "#FFFFFF",
                                                                 "max_color": "#63BE7B"})
    for label, tabs in res.items():
        print(f"===== {label}")
        print(tabs["Yıllık medyan"].round(2).to_string(index=False))
    print(f"Çıktı: {out}")


if __name__ == "__main__":
    main()
