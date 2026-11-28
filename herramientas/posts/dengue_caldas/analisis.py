"""Tablas de la competencia de Caldas. Escoge en validación la variante de cada modelo y mide en prueba.

    python herramientas/posts/dengue_caldas/analisis.py        -> documentos/posts/dengue_caldas/tabla_prueba.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
DATOS = Path(__file__).resolve().parents[3] / "documentos" / "posts" / "dengue_caldas"
H = 2

def cargar(tramo):
    t = pd.read_csv(DATOS / f"pred_{tramo}.csv.gz", parse_dates=["origen", "fecha"])
    t["ea"] = (t.pred - t.real).abs(); t["ep"] = t.ea / t.real.clip(lower=1) * 100; t["sesgo"] = t.pred - t.real
    return t

def escogidos(val):
    """Por cada modelo, la variante con menor error porcentual medio en validación (cuatro horizontes). Igual que en Bucaramanga."""
    mape = val.pivot_table(index="modelo", columns="h", values="ep").mean(axis=1)
    familia = lambda m: "SIR" if m.startswith("SIR") else m.split(" (")[0]
    tabla = pd.DataFrame({"mape_val": mape, "familia": [familia(m) for m in mape.index]})
    return tabla.sort_values("mape_val").groupby("familia").head(1).rename_axis("modelo").reset_index().set_index("familia")

def diferencia(pru, a, b, h=H, B=4000, bloque=8, semilla=0):
    """Diferencia de error absoluto medio entre dos modelos, con intervalo de 90 % por bootstrap de bloques de 8 semanas."""
    x = pru[(pru.modelo == a) & (pru.h == h)].set_index("fecha").ea; y = pru[(pru.modelo == b) & (pru.h == h)].set_index("fecha").ea
    d = (x - y).dropna().values; n = len(d); k = int(np.ceil(n / bloque)); rng = np.random.default_rng(semilla)
    reps = [np.concatenate([d[i:i + bloque] for i in rng.integers(0, n - bloque + 1, k)])[:n].mean() for _ in range(B)]
    return d.mean(), np.percentile(reps, 5), np.percentile(reps, 95)

def tabla_prueba():
    val, pru = cargar("validacion"), cargar("prueba")
    esc = escogidos(val)
    mae_val = val[val.h == H].groupby("modelo").ea.mean()
    mae = pru.pivot_table(index="modelo", columns="h", values="ea")
    filas = []
    for fam, f in esc.iterrows():
        m = f.modelo
        d, lo, hi = (0, 0, 0) if m == "ingenuo" else diferencia(pru, m, "ingenuo")
        filas.append({"familia": fam, "modelo": m, "mape_val": f.mape_val, "mae_val_2": mae_val[m], **{f"mae_{h}": mae.loc[m, h] for h in (1, 2, 4, 8)},
                      "dif_ingenuo": d, "ic_bajo": lo, "ic_alto": hi})
    return pd.DataFrame(filas).set_index("familia").sort_values("mae_2"), val, pru

if __name__ == "__main__":
    t, val, pru = tabla_prueba()
    t.round(3).to_csv(DATOS / "tabla_prueba.csv")
    pd.set_option("display.width", 250)
    print(t.round(2).to_string())
    from scipy.stats import spearmanr
    ml = t.drop(index=["SIR", "ingenuo", "ingenuo estacional"])
    print("\nSemanas de prueba:", pru[pru.h == 1].fecha.nunique(), "| Spearman validación-prueba entre los 15 (MAE a 2 semanas):", round(spearmanr(ml.mae_val_2, ml.mae_2)[0], 2))
    print("Ganan al ingenuo con intervalo que excluye el cero:", list(t.index[t.ic_alto < 0]), "| pierden:", list(t.index[t.ic_bajo > 0]))
