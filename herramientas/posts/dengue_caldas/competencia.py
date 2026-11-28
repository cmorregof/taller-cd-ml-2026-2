"""Dengue en Caldas: SIR reajustado cada semana contra quince modelos de aprendizaje automático, con origen rodante.

    python herramientas/posts/dengue_caldas/serie.py
    OMP_NUM_THREADS=1 python herramientas/posts/dengue_caldas/competencia.py validacion
    OMP_NUM_THREADS=1 python herramientas/posts/dengue_caldas/competencia.py prueba

Es el mismo diseño de herramientas/posts/dengue/competencia.py (Bucaramanga). Cambian la serie, los tramos y el catálogo,
que pasa de tres modelos a quince. Cada modelo se entrena dos veces: para predecir el nivel y para predecir el cambio.
"""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, AdaBoostRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dengue"))
from sir import ajustar
SALIDA = Path(__file__).resolve().parents[3] / "documentos" / "posts" / "dengue_caldas"

s = pd.read_csv(SALIDA / "serie.csv", index_col=0, parse_dates=True)["casos"]
y = s.values.astype(float); fechas = s.index; n = len(y)
H = [1, 2, 4, 8]
TRAMOS = {"validacion": ("2018-12-30", "2020-12-27"), "prueba": ("2023-01-01", "2024-12-22")}
def origenes(tramo):
    a, b = TRAMOS[tramo]
    return [t for t in range(n) if fechas[t] >= pd.Timestamp(a) - pd.Timedelta(weeks=1) and fechas[t] < pd.Timestamp(b)]

def sir_un_origen(args):
    t, W, gamma = args
    ventana = y[max(0, t - W + 1): t + 1]
    a = ajustar(ventana, gamma=gamma, extra=max(H))
    return t, W, gamma, [float(a["ajuste"][len(ventana) + h - 1]) for h in H], a["R0"], a["N"]

L = 8
def fila(t):
    lv = np.log1p(y[t - L + 1: t + 1])[::-1]
    ang = 2 * np.pi * fechas[t].dayofyear / 365.25
    return np.concatenate([lv, [lv[0] - lv[1], lv[0] - lv[3], np.sin(ang), np.cos(ang)]])
FILAS = {t: fila(t) for t in range(L - 1, n)}

def esc(m): return make_pipeline(StandardScaler(), m)
def modelos():
    """El catálogo: quince modelos de scikit-learn, de cinco familias."""
    return {
        # lineales
        "ridge": esc(Ridge(alpha=1.0)),
        "lasso": esc(Lasso(alpha=0.01, max_iter=5000)),
        "red elástica": esc(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)),
        "Huber": esc(HuberRegressor(max_iter=500)),
        "ridge bayesiana": esc(BayesianRidge()),
        # vecinos y núcleos
        "vecinos": esc(KNeighborsRegressor(n_neighbors=15, weights="distance")),
        "vectores de soporte": esc(SVR(C=1.0, epsilon=0.1)),
        "ridge de núcleo": esc(KernelRidge(kernel="rbf", alpha=1.0, gamma=0.05)),
        # árboles
        "árbol": DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=0),
        "bosque": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=1),
        "árboles extra": ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=1),
        # boosting
        "boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0),
        "boosting clásico": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0),
        "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=100, learning_rate=0.5, random_state=0),
        # red neuronal
        "red neuronal": esc(MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000, random_state=0)),
    }

def ml_un_origen(t):
    sal = {}
    for h in H:
        tr = [u for u in range(L - 1, t - h + 1)]            # pares (u, u+h) con u+h <= t: solo pasado
        X = np.array([FILAS[u] for u in tr]); base = np.log1p(y[tr]); obj = np.log1p(y[np.array(tr) + h])
        x = FILAS[t][None, :]
        for nombre, m in modelos().items():
            sal[(nombre, "nivel", h)] = float(np.expm1(m.fit(X, obj).predict(x)[0]))
            sal[(nombre, "cambio", h)] = float(np.expm1(np.log1p(y[t]) + m.fit(X, obj - base).predict(x)[0]))
    return t, sal

if __name__ == "__main__":
    tramo = sys.argv[1]
    O = origenes(tramo); a, b = map(pd.Timestamp, TRAMOS[tramo])
    if len(sys.argv) > 2: O = O[:int(sys.argv[2])]
    reg = []
    def anotar(modelo, t, h, pred):
        if t + h < n and a <= fechas[t + h] <= b:
            reg.append({"modelo": modelo, "origen": fechas[t], "h": h, "fecha": fechas[t + h], "real": y[t + h], "pred": max(pred, 0.0)})
    for t in O:
        for h in H:
            anotar("ingenuo", t, h, y[t])
            anotar("ingenuo estacional", t, h, y[t + h - 52])
    t0 = time.time()
    with Pool(2) as p:
        for t, sal in p.imap_unordered(ml_un_origen, O, chunksize=2):
            for (nombre, variante, h), pred in sal.items(): anotar(f"{nombre} ({variante})", t, h, pred)
        print("ML listo", round(time.time() - t0), "s", flush=True)
        tareas = [(t, W, g) for t in O for W in (16, 26, 52) for g in (1.0, 0.5, None)]
        extra = []
        for t, W, g, preds, R0, N in p.imap_unordered(sir_un_origen, tareas, chunksize=4):
            nombre = f"SIR (ventana {W}, " + ("gamma libre" if g is None else f"1/gamma = {1 / g:g} sem") + ")"
            for h, pr in zip(H, preds): anotar(nombre, t, h, pr)
            extra.append({"modelo": nombre, "origen": fechas[t], "R0": R0, "N": N})
        print("SIR listo", round(time.time() - t0), "s", flush=True)
    if len(sys.argv) > 2: print(pd.DataFrame(reg).groupby("modelo").size().shape); sys.exit()
    pd.DataFrame(reg).round({"pred": 3}).to_csv(SALIDA / f"pred_{tramo}.csv.gz", index=False)
    pd.DataFrame(extra).to_csv(SALIDA / f"sir_parametros_{tramo}.csv", index=False)
