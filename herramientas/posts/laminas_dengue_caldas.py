"""Carrusel: el dengue en Caldas, un SIR contra quince modelos de aprendizaje automático. Se corre desde la raíz.

Lee lo que dejan herramientas/posts/dengue_caldas/{serie,competencia,r0}.py en documentos/posts/dengue_caldas/.

    python herramientas/posts/laminas_dengue_caldas.py     -> documentos/posts/dengue_caldas/01.png … 08.png y el PDF
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "herramientas/posts/dengue_caldas"); sys.path.insert(0, "herramientas/posts/dengue")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker, matplotlib.dates as mdates
import numpy as np, pandas as pd
from taller import carrusel as c
import analisis
from sir import ajustar

DATOS = Path("documentos/posts/dengue_caldas"); SALIDA = DATOS
c.preparar_fuentes()
num = lambda v, d=0: c._numero(v, d)
ROJO, AZUL, GRIS, MORADO, TINTA = c.ROJO, c.AZUL, c.GRIS, c.MORADO, c.TINTA
PIE = "Fuente: conteos semanales de SIVIGILA publicados por el Instituto Nacional de Salud en datos.gov.co. Cálculos propios.\nCarlos Manuel Orrego Franco"
TOTAL, H = 8, 2
def guardar(fig, n): fig.savefig(SALIDA / f"{n:02d}.png", dpi=100, facecolor=c.FONDO); plt.close(fig)

serie = pd.read_csv(DATOS / "serie.csv", index_col=0, parse_dates=True)["casos"]
tabla, val, pru = analisis.tabla_prueba()
dos = pru[pru.h == H]
SIR, INGENUO = tabla.loc["SIR", "modelo"], "ingenuo"
ML = tabla.drop(index=["SIR", "ingenuo", "ingenuo estacional"])
assert len(ML) == 15
MEJOR_ML = ML.mae_2.idxmin()
print("SIR escogido:", SIR, "| mejor de los quince en prueba:", MEJOR_ML)
y2024 = serie["2023-12-31":"2024-12-22"]; total_2024 = int(y2024.sum()); total = int(serie.sum())
pico, cuando = int(y2024.max()), y2024.idxmax()
pico_2010, cuando_2010 = int(serie["2010"].max()), serie["2010"].idxmax()

# 1. Portada tipográfica
fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=c.FONDO)
fig.patches.append(plt.Rectangle((0, 0.9926), 1, 0.0074, transform=fig.transFigure, color=ROJO))
fig.text(0.067, 0.80, " DENGUE EN CALDAS ", fontsize=21, family=c.COND, weight="semibold", color="white", va="center", bbox=dict(boxstyle="square,pad=0.35", fc=ROJO, ec="none"))
fig.text(0.067, 0.74, "¿Quién pronostica\nmejor el dengue?", fontsize=78, family=c.SERIF, weight="bold", color=TINTA, va="top", linespacing=1.02)
fig.text(0.067, 0.47, "Un modelo de epidemias contra quince\nmodelos de aprendizaje automático", fontsize=32, family=c.SERIF, color="#2B2B2B", va="top", linespacing=1.25)
fig.text(0.067, 0.33, f"{num(total)} casos en todo el departamento, 2007 a 2024", fontsize=22, family=c.COND, color="#5F6B7A", va="top")
fig.text(0.067, 0.06, "Carlos Manuel Orrego Franco", fontsize=20, family=c.COND, weight="semibold", color=TINTA, va="bottom")
fig.text(0.067, 0.035, "Datos: SIVIGILA, Instituto Nacional de Salud", fontsize=15, family=c.COND, color="#5F6B7A", va="bottom")
fig.text(0.933, 0.06, "Desliza  →", fontsize=20, family=c.COND, weight="semibold", color=ROJO, ha="right", va="bottom")
guardar(fig, 1)

# 2. Dieciocho años de casos
parte = total_2024 / total * 100
assert 23 <= parte <= 25.5 and pico < pico_2010
fig, ax = c._lienzo("DENGUE EN CALDAS, 2007 A 2024", "2024 tuvo más casos que ningún\notro año, y un pico menor que 2010",
                    f"Casos por semana en todo el departamento. En 2024 llegó uno de cada cuatro\ncasos de dieciocho años. La semana más alta sigue siendo una de 2010.", PIE, f"2/{TOTAL}")
ax.fill_between(serie.index, serie.values, color=AZUL, alpha=0.18, lw=0); ax.plot(serie.index, serie.values, color=AZUL, lw=2.0)
ax.scatter([cuando_2010], [pico_2010], s=150, color=MORADO, zorder=3); ax.scatter([cuando], [pico], s=150, color=ROJO, zorder=3)
ax.annotate(f"{pico_2010} casos\nen una semana de 2010", (cuando_2010, pico_2010), xytext=(16, -4), textcoords="offset points", ha="left", va="center", fontsize=18, family=c.SERIF, weight="bold", color=MORADO, linespacing=1.1)
ax.annotate(f"{pico} casos, y\n{num(total_2024)} en el año", (cuando, pico), xytext=(-16, -2), textcoords="offset points", ha="right", va="center", fontsize=18, family=c.SERIF, weight="bold", color=ROJO, linespacing=1.1)
ax.set_ylim(0, pico_2010 * 1.12); ax.margins(x=0.01); c._fuente_ejes(ax); guardar(fig, 2)

# 3. La pregunta
fig = c.lamina_texto("LA PREGUNTA", "¿Cuántos casos habrá\nen dos semanas?", [
    "Es la misma pregunta que hice para Bucaramanga,\nahora con un departamento entero.",
    "«Igual que la última semana» supone que\nnada cambia. Es la vara que hay que superar.",
    "Quince modelos de aprendizaje automático suponen\nque el futuro se parece a los patrones que ya vieron.",
    "El modelo SIR supone un mecanismo: la gente se\ncontagia, se recupera y deja de ser susceptible.",
], PIE, f"3/{TOTAL}"); guardar(fig, 3)

# 4. El pronóstico a dos semanas
def pronostico(m): return dos[dos.modelo == m].sort_values("fecha").set_index("fecha").pred
mae_ing, mae_ml, mae_sir = tabla.loc["ingenuo", "mae_2"], ML.loc[MEJOR_ML, "mae_2"], tabla.loc["SIR", "mae_2"]
media = dos[dos.modelo == INGENUO].real.mean()
assert 6.4 <= mae_ing <= 6.9 and 6.5 <= mae_ml <= 7.0 and 7.9 <= mae_sir <= 8.4 and 26 <= media <= 29
fig, ax = c._lienzo("DOS SEMANAS ANTES", "Repetir el último dato\nfue lo más difícil de superar",
                    f"Pronóstico hecho dos semanas antes. Hubo unos 28 casos por semana. Repetir\nel último dato falla por 7, el mejor de los quince también, y el SIR por 8.", PIE, f"4/{TOTAL}")
real = serie["2023-01-01":]
ax.plot(real.index, real.values, color=TINTA, lw=3.6, solid_capstyle="round", label="Casos que hubo")
ax.plot(pronostico(INGENUO), color=GRIS, lw=2.4, label="Igual que la última semana")
ax.plot(pronostico(ML.loc[MEJOR_ML, "modelo"]), color=AZUL, lw=2.0, label="El mejor de los quince (vecinos más cercanos)")
ax.plot(pronostico(SIR), color=ROJO, lw=2.4, label="Modelo SIR")
assert MEJOR_ML == "vecinos"
ax.legend(loc="upper left", frameon=False, prop={"family": c.COND, "size": 18}); ax.margins(x=0.01); ax.set_ylim(0, 150)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y")); c._fuente_ejes(ax); guardar(fig, 4)

# 5. Los dieciséis frente al ingenuo
NOMBRES = {"vecinos": "Vecinos más cercanos", "bosque": "Bosque aleatorio", "árboles extra": "Árboles extra", "árbol": "Árbol de decisión", "AdaBoost": "AdaBoost",
           "vectores de soporte": "Vectores de soporte", "ridge de núcleo": "Ridge de núcleo", "boosting": "Boosting por histogramas", "boosting clásico": "Boosting clásico",
           "red neuronal": "Red neuronal", "lasso": "Lasso", "red elástica": "Red elástica", "ridge bayesiana": "Ridge bayesiana", "ridge": "Ridge", "Huber": "Huber", "SIR": "Modelo SIR"}
filas = tabla.drop(index=["ingenuo", "ingenuo estacional"]).sort_values("dif_ingenuo")
ganan, pierden = int((filas.ic_alto < 0).sum()), int((filas.ic_bajo > 0).sum())
print("ganan:", ganan, "| pierden con intervalo que excluye el cero:", pierden, list(filas.index[filas.ic_bajo > 0]))
assert ganan == 0 and pierden == 6 and len(filas) == 16 and (filas.dif_ingenuo > 0).all()
fig, ax = c._lienzo("¿ES AZAR?", "Ninguno de los dieciséis le ganó\na repetir el último dato",
                    "Diferencia de error frente a «igual que la última semana», con su margen\nde incertidumbre. En seis modelos el margen queda entero del lado del error.", PIE, f"5/{TOTAL}", izquierda=0.33, derecha=0.94)
for i, (fam, f) in enumerate(filas[::-1].iterrows()):
    color = ROJO if fam == "SIR" else AZUL
    ax.plot([f.ic_bajo, f.ic_alto], [i, i], color=color, lw=6, solid_capstyle="round", alpha=0.45); ax.scatter([f.dif_ingenuo], [i], s=150, color=color, zorder=3)
ax.axvline(0, color=TINTA, lw=1.6)
ax.set_yticks(range(len(filas))); ax.set_yticklabels([NOMBRES[f] for f in filas.index[::-1]], fontsize=17); ax.set_ylim(-0.8, len(filas) + 0.3)
for etiqueta in ax.get_yticklabels():
    if etiqueta.get_text() == "Modelo SIR": etiqueta.set_color(ROJO); etiqueta.set_weight("bold")
ax.set_xlim(-2.2, 5.4)
ax.text(-2.2, len(filas) + 0.05, "← menos error", fontsize=16, family=c.COND, color="#5F6B7A", ha="left", va="center")
ax.text(5.4, len(filas) + 0.05, "más error →", fontsize=16, family=c.COND, color="#5F6B7A", ha="right", va="center")
ax.set_xlabel("casos por semana de diferencia", fontsize=18, family=c.COND, color="#3A3A3A")
ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#DADDE1", lw=1); ax.spines["bottom"].set_visible(False); c._fuente_ejes(ax)
for etiqueta in ax.get_yticklabels(): etiqueta.set_fontsize(17)
guardar(fig, 5)

# 6. Los parámetros del SIR, interpretados
DIAS = 16
a16 = ajustar(y2024.values.astype(float), gamma=7 / DIAS)
r16 = a16["beta"] - a16["gamma"]; duplicacion = np.log(2) / r16
print(f"2024, relevo {DIAS} días: R0 = {a16['R0']:.3f} | r = {r16:.4f} | duplicación = {duplicacion:.1f} semanas | N = {a16['N']:.0f}")
assert 12.8 <= a16["R0"] * 10 <= 13.4 and 4.8 <= duplicacion <= 5.4 and 6300 <= a16["N"] <= 6700
fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=c.FONDO)
fig.patches.append(plt.Rectangle((0, 0.9926), 1, 0.0074, transform=fig.transFigure, color=ROJO))
fig.text(0.067, 0.935, " LO QUE DICE EL MODELO ", fontsize=19, family=c.COND, weight="semibold", color="white", va="center", bbox=dict(boxstyle="square,pad=0.35", fc=ROJO, ec="none"))
fig.text(0.067, 0.885, "Cuatro números del SIR y\nlo que significa cada uno", fontsize=44, family=c.SERIF, weight="bold", color=TINTA, va="top", linespacing=1.05)
parametros = [
    (num(r16, 2), "por semana", "Velocidad", f"Al comienzo de 2024 los casos se\nduplicaban cada {duplicacion:.0f} semanas.", ROJO),
    (f"{DIAS}", "días", "Relevo", "Tiempo entre un caso y los que contagia.\nNo sale del dato: lo tomé de un estudio.", GRIS),
    (num(a16["R0"], 2), "R0", "Contagio", "Cada diez enfermos dejaban unos trece\nnuevos. Por encima de 1, la epidemia crece.", AZUL),
    (num(round(a16["N"], -2), 0), "personas", "Alcance", "La gente que el modelo necesita para explicar\nla curva. No es la población de Caldas.", MORADO),
]
yy = 0.705
for valor, unidad, nombre, significado, color in parametros:
    fig.text(0.067, yy, valor, fontsize=50, family=c.SERIF, weight="bold", color=color if color != GRIS else "#5F6B7A", va="top")
    fig.text(0.067, yy - 0.062, unidad, fontsize=18, family=c.COND, color="#5F6B7A", va="top")
    fig.text(0.37, yy - 0.004, nombre, fontsize=26, family=c.SERIF, weight="bold", color=TINTA, va="top")
    fig.text(0.37, yy - 0.042, significado, fontsize=20.5, family=c.SERIF, color="#2B2B2B", va="top", linespacing=1.3)
    yy -= 0.158
fig.text(0.067, 0.035, "SIR ajustado por máxima verosimilitud a las 52 semanas de 2024. Relevo entre casos: Aldstadt y colaboradores (2012).\nCarlos Manuel Orrego Franco", fontsize=15, family=c.COND, color="#5F6B7A", va="bottom", linespacing=1.35)
fig.text(0.933, 0.035, f"6/{TOTAL}", fontsize=16, family=c.COND, weight="semibold", color="#5F6B7A", ha="right", va="bottom")
guardar(fig, 6)

# 7. El R0 según el relevo. Lee el perfil que deja r0.py
perfil = pd.read_csv(DATOS / "perfil_r0.csv").set_index("duracion_semanas")
holgura = perfil.logver.max() - perfil.logver.min()      # 2,1 unidades de log-verosimilitud entre el mejor y el peor relevo
print("log-verosimilitud, del mejor al peor relevo:", round(holgura, 2))
assert holgura < 2.3 and perfil.R0.min() < 1.05 and 6.3 < perfil.R0.max() < 6.6 and perfil.r.between(0.12, 0.145).all()
fig, ax = c._lienzo("LO QUE EL DATO NO DICE", "El mismo dato admite un R0\nde 1,03 o de 6,5",
                    "R0 que resulta según cuánto se suponga que dura el relevo entre casos.\nTodos estos valores explican la curva de 2024 casi igual de bien.", PIE, f"7/{TOTAL}")
ax.plot(perfil.index, perfil.R0, color=AZUL, lw=4, solid_capstyle="round")
ax.scatter([DIAS / 7], [a16["R0"]], s=260, color=ROJO, zorder=3)
ax.annotate(f"Relevo de {DIAS} días,\nel que mide un estudio:\nR0 = {num(a16['R0'], 2)}", (DIAS / 7, a16["R0"]), xytext=(9, 1.9), textcoords="data", fontsize=18, family=c.COND, weight="semibold", color=ROJO, va="center", linespacing=1.25,
            arrowprops=dict(arrowstyle="-", color=ROJO, lw=1.2, shrinkA=4, shrinkB=8))
ax.axhline(1, color="#3A3A3A", lw=1); ax.set_ylim(0.6, perfil.R0.max() * 1.05)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
ax.set_xticks([0, 8, 16, 24, 32, 40]); ax.set_xlabel("relevo entre casos que se supone (semanas)", fontsize=18, family=c.COND, color="#3A3A3A"); c._fuente_ejes(ax); guardar(fig, 7)

# 8. Cierre
from scipy.stats import spearmanr
rho = spearmanr(ML.mae_val_2, ML.mae_2)[0]
bajada = dos[dos.fecha > cuando].groupby("modelo").sesgo.mean()
print("Spearman validación-prueba:", round(rho, 2), "| sesgo en la bajada: SIR", round(bajada[SIR], 1), "| ingenuo", round(bajada[INGENUO], 1), "| quince:", round(bajada[ML.modelo].min(), 1), "a", round(bajada[ML.modelo].max(), 1))
assert abs(rho) < 0.1 and 6 <= bajada[SIR] <= 7.4 and bajada[ML.modelo].min() > 8 and bajada[INGENUO] > 10.5
fig = c.lamina_texto("CIERRE", "Lo que me llevo", [
    "En Bucaramanga el SIR empató con el mejor. En Caldas quedó\natrás, porque 2024 tuvo dos crestas y el SIR dibuja una sola.",
    "Pasar de tres modelos a quince no cambió el resultado. El orden\nde los quince en 2019 y 2020 no anticipó su orden en la prueba.",
    "Cuando la epidemia bajó, todos anunciaron casos de más.\nEl SIR fue el que menos, con unos 7 por semana.",
    "Es la serie ya consolidada de un solo departamento.\nEn tiempo real las últimas semanas llegan incompletas.",
], "Código y datos: github.com/cmorregof/taller-cd-ml-2026-2\nCarlos Manuel Orrego Franco", f"8/{TOTAL}"); guardar(fig, 8)

from PIL import Image
paginas = [Image.open(p).convert("RGB") for p in sorted(SALIDA.glob("0[1-8].png"))]
paginas[0].save(Path("documentos/posts") / "carrusel_dengue_caldas.pdf", save_all=True, append_images=paginas[1:], resolution=100)
print("PDF con", len(paginas), "páginas")
