"""İki aylık çalıştırmanın sonuçlarını karşılaştırır; her model (SÜE, Yİ-ÜFE) için ayrı Excel üretir.

Kullanım:
    python compare_runs.py --old 2026-11 --new 2026-12
    python compare_runs.py --new 2026-12          # önceki çalıştırma otomatik bulunur

Çıktılar:
    outputs/<new>/Karsilastirma_SUE_<old>_<new>.xlsx
    outputs/<new>/ufe/Karsilastirma_YIUFE_<old>_<new>.xlsx

Karşılaştırılan değer: yıllık ortalama değişim; tamamen gerçekleşen yıllarda gerçekleşen,
diğer yıllarda yakınsamalı tahmin.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
MODELS = {  # etiket: (app_data alt klasörü, çıktı alt klasörü, dosya öneki, değişim sözcüğü)
    "SÜE": ("app_data", "", "SUE", "büyüme"),
    "Yİ-ÜFE": ("ufe/app_data", "ufe", "YIUFE", "değişim"),
}
VAL = "Yakınsamalı tahmin büyüme %"
ACT = "Gerçekleşen büyüme %"


def previous_run(new: str) -> str | None:
    runs = sorted(p.name for p in OUT.iterdir() if p.is_dir() and (p / "app_data" / "annual.csv").exists() and p.name < new)
    return runs[-1] if runs else None


def _value(a: pd.DataFrame) -> pd.Series:
    col = VAL if VAL in a.columns else "Model / Tahmin büyüme %"
    return a[col].fillna(a[ACT])


def _load(run: str, sub: str) -> dict | None:
    d = OUT / run / sub
    if not (d / "annual.csv").exists():
        return None
    r = {"annual": pd.read_csv(d / "annual.csv"), "models": pd.read_csv(d / "models.csv")}
    for n in ["performance", "assumptions_annual"]:
        r[n] = pd.read_csv(d / f"{n}.csv") if (d / f"{n}.csv").exists() else pd.DataFrame()
    r["run_info"] = pd.read_csv(d / "run_info.csv", index_col=0)["Değer"]
    return r


def _tables(o: dict, n: dict, old: str, new: str) -> dict:
    ao, an = o["annual"].copy(), n["annual"].copy()
    ao["v"], an["v"] = _value(ao), _value(an)
    m = ao[["NACE", "Yıl", "v", "Tür"]].merge(an[["NACE", "Yıl", "v", "Tür"]], on=["NACE", "Yıl"], suffixes=("_o", "_n"))
    m["fark"] = m["v_n"] - m["v_o"]
    first_fc = m.loc[m["Tür_n"].str.startswith("Tahmin"), "Yıl"].min()
    years = sorted(y for y in m["Yıl"].unique() if y >= first_fc - 1)
    m = m[m["Yıl"].isin(years)]

    med = m.groupby("Yıl").agg(o=("v_o", "median"), n=("v_n", "median"), d=("fark", "median"),
                               a=("fark", lambda x: x.abs().mean()),
                               up=("fark", lambda x: int((x > 0.05).sum())), dn=("fark", lambda x: int((x < -0.05).sum())))
    med.columns = [f"Medyan {old} (%)", f"Medyan {new} (%)", "Medyan fark (puan)", "Ortalama mutlak fark (puan)",
                   "Yukarı revize sektör", "Aşağı revize sektör"]
    med["Tür (yeni)"] = m.groupby("Yıl")["Tür_n"].agg(lambda x: x.mode().iloc[0].split(" (")[0])

    names = n["models"].set_index("NACE")
    wide = m.pivot(index="NACE", columns="Yıl", values=["v_o", "v_n", "fark"])
    cols = {}
    for y in years:
        cols[f"{y} {old}"] = wide[("v_o", y)]
        cols[f"{y} {new}"] = wide[("v_n", y)]
        cols[f"{y} fark"] = wide[("fark", y)]
    sec = pd.DataFrame(cols)
    mo = o["models"].set_index("NACE")["Model"]
    sec.insert(0, "Ad", names["Ad"])
    sec.insert(1, "Düzey", names["Düzey"].str.slice(0, 4))
    sec.insert(2, f"Model {old}", mo)
    sec.insert(3, f"Model {new}", names["Model"])
    sec.insert(4, "Model değişti", np.where(sec[f"Model {old}"] != sec[f"Model {new}"], "Evet", ""))
    sec = sec.reset_index()

    tops = {}
    for y in [y for y in years if y > years[0]][:3]:
        t = m[m["Yıl"] == y].assign(Ad=lambda d: d["NACE"].map(names["Ad"]))
        t = pd.concat([t.nlargest(10, "fark").assign(Yön="Yukarı"), t.nsmallest(10, "fark").assign(Yön="Aşağı")])
        tops[y] = t[["Yön", "NACE", "Ad", "v_o", "v_n", "fark"]].rename(
            columns={"v_o": f"{old} (%)", "v_n": f"{new} (%)", "fark": "Fark (puan)"})

    asm = pd.DataFrame()
    if len(o["assumptions_annual"]) and len(n["assumptions_annual"]):
        so, sn = o["assumptions_annual"].set_index("Yıl"), n["assumptions_annual"].set_index("Yıl")
        parts = {}
        for c in [c for c in sn.columns if c in so.columns]:
            parts[(c, old)] = so[c]
            parts[(c, new)] = sn[c]
            parts[(c, "Fark")] = sn[c] - so[c]
        asm = pd.DataFrame(parts)
        asm = asm[asm.index >= years[0] - 1]

    perf = pd.DataFrame()
    if len(o["performance"]) and len(n["performance"]):
        po = o["performance"].groupby("Ölçüt")[["RMSE", "Theil U (naif'e göre)"]].median()
        pn = n["performance"].groupby("Ölçüt")[["RMSE", "Theil U (naif'e göre)"]].median()
        perf = pd.DataFrame({f"RMSE {old}": po["RMSE"], f"RMSE {new}": pn["RMSE"],
                             f"Theil U {old}": po["Theil U (naif'e göre)"], f"Theil U {new}": pn["Theil U (naif'e göre)"]})
        order = [i for i in perf.index if "içi" in i] + sorted(i for i in perf.index if "h=" in i) + [i for i in perf.index if "kümülatif" in i]
        perf = perf.loc[order]

    skip = ("Modellenemeyen", "Çapraz doğrulama", "Uzun vade", "COVID", "Kısmi çeyrek", "Yİ-ÜFE / Dolar-TL projeksiyonu",
            "Brent projeksiyonu")
    info = pd.DataFrame({old: o["run_info"], new: n["run_info"]})
    info = info.loc[[i for i in info.index if not str(i).startswith(skip) and i != "Model"]]
    info["Değişti"] = np.where(info[old].astype(str) != info[new].astype(str), "Evet", "")
    return {"med": med, "sec": sec, "tops": tops, "asm": asm, "perf": perf, "info": info, "years": years}


def write_workbook(path: Path, label: str, word: str, T: dict, old: str, new: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        wb = xw.book
        H = wb.add_format({"bold": True, "bg_color": "#1F3864", "font_color": "white", "border": 1, "text_wrap": True, "valign": "top"})
        TT = wb.add_format({"bold": True, "font_size": 14})
        B = wb.add_format({"bold": True})
        N2 = wb.add_format({"num_format": "0.00"})
        WR = wb.add_format({"text_wrap": True, "valign": "top"})
        YES = wb.add_format({"bg_color": "#FFEB9C"})
        scale = {"type": "3_color_scale", "min_color": "#F8696B", "mid_type": "num", "mid_value": 0,
                 "mid_color": "#FFFFFF", "max_color": "#63BE7B"}

        def table(ws, df, r0, c0=0, index=True, idx_name=""):
            cols = ([idx_name or (df.index.name or "")] if index else []) + [str(c) for c in df.columns]
            for j, c in enumerate(cols):
                ws.write(r0, c0 + j, c, H)
            for i, (ix, row) in enumerate(df.iterrows(), start=1):
                vals = ([ix] if index else []) + list(row.values)
                for j, v in enumerate(vals):
                    if isinstance(v, (float, np.floating)):
                        if np.isnan(v):
                            ws.write_blank(r0 + i, c0 + j, None)
                        else:
                            ws.write_number(r0 + i, c0 + j, float(v), N2)
                    elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                        ws.write_number(r0 + i, c0 + j, int(v))
                    else:
                        ws.write(r0 + i, c0 + j, "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
            return r0 + len(df) + 1

        # ---------------- Özet
        ws = wb.add_worksheet("Özet")
        ws.set_column(0, 0, 34)
        ws.set_column(1, 2, 26, WR)
        ws.set_column(3, 7, 15)
        ws.write(0, 0, f"{label} sektörel tahminleri – {old} ile {new} karşılaştırması", TT)
        ws.write(1, 0, f"Değer: yıllık ortalama {word} (%). Tamamen gerçekleşen yıllarda gerçekleşen, diğer yıllarda yakınsamalı tahmin. "
                       f"Fark = {new} − {old} (yüzde puan). Revizyon eşiği ±0,05 puan.", WR)
        r = 3
        ws.write(r, 0, "Veri ve varsayım dönemleri", B)
        info = T["info"].copy()
        i0 = r + 1
        r = table(ws, info, i0, idx_name="Bilgi") + 1
        for i, flag in enumerate(info["Değişti"], start=1):
            if flag == "Evet":
                ws.write(i0 + i, 3, "Evet", YES)
        ws.write(r, 0, "Yıllık sektör medyanları", B)
        med = T["med"]
        m0 = r + 1
        r = table(ws, med, m0, idx_name="Yıl") + 1
        ws.conditional_format(m0 + 1, 3, m0 + len(med), 3, scale)
        ch = wb.add_chart({"type": "column"})
        for k, (col, color) in enumerate([(1, "#A5A5A5"), (2, "#1F3864")]):
            ch.add_series({"name": ["Özet", m0, col], "categories": ["Özet", m0 + 1, 0, m0 + len(med), 0],
                           "values": ["Özet", m0 + 1, col, m0 + len(med), col], "fill": {"color": color}})
        ch.set_title({"name": f"Sektör medyanı: yıllık {word} (%)"})
        ch.set_legend({"position": "bottom"})
        ch.set_y_axis({"name": "%", "major_gridlines": {"visible": True, "line": {"color": "#D9D9D9"}}})
        ch.set_size({"width": 620, "height": 330})
        ws.insert_chart(3, 9, ch)
        ch2 = wb.add_chart({"type": "column"})
        ch2.add_series({"name": "Yukarı revize", "categories": ["Özet", m0 + 1, 0, m0 + len(med), 0],
                        "values": ["Özet", m0 + 1, 5, m0 + len(med), 5], "fill": {"color": "#63BE7B"}})
        ch2.add_series({"name": "Aşağı revize", "categories": ["Özet", m0 + 1, 0, m0 + len(med), 0],
                        "values": ["Özet", m0 + 1, 6, m0 + len(med), 6], "fill": {"color": "#F8696B"}})
        ch2.set_title({"name": "Revize edilen sektör sayısı"})
        ch2.set_legend({"position": "bottom"})
        ch2.set_size({"width": 620, "height": 300})
        ws.insert_chart(21, 9, ch2)
        nchg = int((T["sec"]["Model değişti"] == "Evet").sum())
        ws.write(r, 0, f"Modeli (AIC gecikme seçimi) değişen sektör: {nchg} / {len(T['sec'])}", B)

        # ---------------- Sektör bazında
        sec = T["sec"]
        ws2 = wb.add_worksheet("Sektör bazında")
        table(ws2, sec, 0, index=False)
        ws2.set_column(0, 0, 8)
        ws2.set_column(1, 1, 48)
        ws2.set_column(2, 2, 6)
        ws2.set_column(3, 5, 14)
        ws2.set_column(6, len(sec.columns), 11)
        ws2.freeze_panes(1, 2)
        ws2.autofilter(0, 0, len(sec), len(sec.columns) - 1)
        for j, c in enumerate(sec.columns):
            if str(c).endswith("fark"):
                ws2.conditional_format(1, j, len(sec), j, scale)
        j = list(sec.columns).index("Model değişti")
        ws2.conditional_format(1, j, len(sec), j, {"type": "cell", "criteria": "==", "value": '"Evet"', "format": YES})

        # ---------------- En büyük revizyonlar
        ws3 = wb.add_worksheet("En büyük revizyonlar")
        ws3.set_column(0, 1, 9)
        ws3.set_column(2, 2, 52)
        ws3.set_column(3, 5, 13)
        r = 0
        for y, t in T["tops"].items():
            ws3.write(r, 0, f"{y}: en çok yukarı ve aşağı revize edilen 10'ar sektör", TT)
            r = table(ws3, t, r + 1, index=False)
            ws3.conditional_format(r - len(t), 5, r - 1, 5, scale)
            r += 2

        # ---------------- Varsayımlar
        if len(T["asm"]):
            ws4 = wb.add_worksheet("Varsayımlar")
            asm = T["asm"]
            ws4.write(0, 0, "Açıklayıcı değişken varsayımları (yıllık)", TT)
            ws4.write(2, 0, "Yıl", H)
            ws4.set_column(0, 0, 8)
            for j, (var, kind) in enumerate(asm.columns, start=1):
                ws4.write(1, j, var if kind == old else "", B)
                ws4.write(2, j, kind, H)
            for i, (y, row) in enumerate(asm.iterrows(), start=3):
                ws4.write_number(i, 0, int(y))
                for j, v in enumerate(row.values, start=1):
                    if pd.notna(v):
                        ws4.write_number(i, j, float(v), N2)
            ws4.set_column(1, len(asm.columns), 12)
            for j, (var, kind) in enumerate(asm.columns, start=1):
                if kind == "Fark":
                    ws4.conditional_format(3, j, 2 + len(asm), j, scale)

        # ---------------- Tahmin performansı
        if len(T["perf"]):
            ws5 = wb.add_worksheet("Tahmin performansı")
            ws5.write(0, 0, "Sektör medyanları (çeyreklik log-değişim, yüzde puan). Theil U < 1: model naif tahminden iyi.", B)
            table(ws5, T["perf"], 2, idx_name="Ölçüt")
            ws5.set_column(0, 0, 52)
            ws5.set_column(1, 4, 14)


def compare(old: str | None, new: str, verbose: bool = True) -> list[Path]:
    old = old or previous_run(new)
    if old is None:
        if verbose:
            print("Karşılaştırılacak önceki çalıştırma bulunamadı.")
        return []
    out = []
    for label, (sub, osub, prefix, word) in MODELS.items():
        o, n = _load(old, sub), _load(new, sub)
        if not (o and n):
            continue
        T = _tables(o, n, old, new)
        path = OUT / new / osub / f"Karsilastirma_{prefix}_{old}_{new}.xlsx"
        write_workbook(path, label, word, T, old, new)
        out.append(path)
        if verbose:
            print(f"===== {label}: {path}")
            print(T["med"].round(2).to_string())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None, help="Eski çalıştırma (YYYY-AA); verilmezse bir önceki bulunur")
    ap.add_argument("--new", required=True, help="Yeni çalıştırma (YYYY-AA)")
    a = ap.parse_args()
    compare(a.old, a.new)


if __name__ == "__main__":
    main()
