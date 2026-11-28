"""SIR ajustado por máxima verosimilitud a las 52 semanas de 2024 en Caldas, y R0 según el relevo que se suponga.

    OMP_NUM_THREADS=1 python herramientas/posts/dengue_caldas/r0.py     -> documentos/posts/dengue_caldas/perfil_r0.csv y ajuste_2024.csv
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dengue"))
from sir import ajustar
DATOS = Path(__file__).resolve().parents[3] / "documentos" / "posts" / "dengue_caldas"
DIAS = 16                                       # relevo entre casos: Aldstadt y colaboradores (2012)
s = pd.read_csv(DATOS / "serie.csv", index_col=0, parse_dates=True)["casos"]
y = s["2023-12-31":"2024-12-22"].values.astype(float)        # semanas epidemiológicas 1 a 52 de 2024
assert len(y) == 52

a16 = ajustar(y, gamma=7 / DIAS); r = a16["beta"] - a16["gamma"]
print(f"{int(y.sum())} casos | relevo {DIAS} días: R0 = {a16['R0']:.3f} | r = {r:.4f} por semana | duplicación = {np.log(2) / r:.1f} semanas | N = {a16['N']:.0f} | k = {a16['k']:.1f} | logver = {a16['logver']:.2f}")
filas, anterior = [], None
for d in [0.25, 0.5, 1, 1.5, 2, DIAS / 7, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 32, 40]:
    mejor = None
    for ini in (anterior, None):
        a = ajustar(y, gamma=1 / d, inicio=ini)
        if mejor is None or a["logver"] > mejor["logver"]: mejor = a
    anterior = mejor["x"]
    filas.append({"duracion_semanas": d, "R0": mejor["R0"], "r": mejor["beta"] - mejor["gamma"], "N": mejor["N"], "logver": mejor["logver"]})
p = pd.DataFrame(filas); p.round(4).to_csv(DATOS / "perfil_r0.csv", index=False)
print(p.round(3).to_string(index=False))
cima = p.loc[p.logver.idxmax()]; dentro = p[p.logver >= cima.logver - 1.92]
print(f"cima: {cima.duracion_semanas:g} semanas, R0 = {cima.R0:.2f} | dentro de 1,92: {dentro.duracion_semanas.min():g} a {dentro.duracion_semanas.max():g} semanas | 16 días queda a {cima.logver - a16['logver']:.1f}")
pd.DataFrame({"casos": y, "sir_16_dias": a16["ajuste"]}, index=s["2023-12-31":"2024-12-22"].index).round(2).to_csv(DATOS / "ajuste_2024.csv")
