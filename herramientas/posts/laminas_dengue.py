"""Carrusel de LinkedIn: ¿quién pronostica mejor el dengue? Se corre desde la raíz del repositorio.

El análisis se fija en el pronóstico a dos semanas y una lámina interpreta los parámetros del SIR.

Lee lo que dejan herramientas/posts/dengue/serie.py y competencia.py en documentos/posts/dengue/.
La portada (01) lleva foto y se arma con herramientas/posts/portada.py dengue.

    python herramientas/posts/laminas_dengue.py            -> documentos/posts/dengue/02.png … 08.png y el PDF
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from taller import carrusel as c

DATOS = Path("documentos/posts/dengue")
SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else DATOS)
SALIDA.mkdir(parents=True, exist_ok=True)
c.preparar_fuentes()
num = lambda v, d=0: c._numero(v, d)

serie = pd.read_csv(DATOS / "serie.csv", index_col=0, parse_dates=True)["casos"]
val = pd.read_csv(DATOS / "pred_validacion.csv.gz", parse_dates=["origen", "fecha"])
pru = pd.read_csv(DATOS / "pred_prueba.csv.gz", parse_dates=["origen", "fecha"])
for t in (val, pru):
    t["ea"] = (t.pred - t.real).abs(); t["ep"] = t.ea / t.real.clip(lower=1) * 100; t["sesgo"] = t.pred - t.real

# El representante de cada familia se escoge en validación (2019-2020), por error porcentual medio en los cuatro horizontes.
mape_val = val.pivot_table(index="modelo", columns="h", values="ep").mean(axis=1)
def mejor(prefijo):
    return mape_val[[m for m in mape_val.index if m.startswith(prefijo)]].idxmin()
SIR, RIDGE, BOSQUE, BOOSTING, INGENUO = mejor("SIR"), mejor("ridge"), mejor("bosque"), mejor("boosting"), "ingenuo"
print("Escogidos en validación:", SIR, "|", RIDGE, "|", BOSQUE, "|", BOOSTING)
mae = pru.pivot_table(index="modelo", columns="h", values="ea")
H = 2          # el análisis se fija en el pronóstico a dos semanas
print(mae.loc[[SIR, INGENUO, RIDGE, BOSQUE, BOOSTING]].round(1).to_string())
semanas = pru[pru.h == 1].fecha.nunique()

sys.path.insert(0, "herramientas/posts/dengue")
from sir import ajustar

def diferencia(a, b, h=H, B=4000, bloque=8, semilla=0):
    """Diferencia de error absoluto medio entre dos modelos, con intervalo de 90 % por bootstrap de bloques de 8 semanas."""
    x = pru[(pru.modelo == a) & (pru.h == h)].set_index("fecha").ea; y = pru[(pru.modelo == b) & (pru.h == h)].set_index("fecha").ea
    d = (x - y).dropna().values; n = len(d); k = int(np.ceil(n / bloque)); rng = np.random.default_rng(semilla)
    reps = [np.concatenate([d[i:i + bloque] for i in rng.integers(0, n - bloque + 1, k)])[:n].mean() for _ in range(B)]
    return d.mean(), np.percentile(reps, 5), np.percentile(reps, 95)

dos = pru[pru.h == H]
mae2 = dos.groupby("modelo").ea.mean(); mape2 = dos.groupby("modelo").ep.mean()
contra = {m: diferencia(m, INGENUO) for m in (SIR, RIDGE, BOSQUE, BOOSTING)}
for m, (d, lo, hi) in contra.items(): print(f"{m} menos ingenuo, a {H} semanas: {d:+.1f} ({lo:+.1f} a {hi:+.1f})")
assert all(lo < 0 < hi for _, lo, hi in contra.values()), "La lámina 5 supone que los cuatro intervalos incluyen el cero."

PIE = "Fuente: fichas de SIVIGILA publicadas por la Alcaldía de Bucaramanga en datos.gov.co. Cálculos propios.\nCarlos Manuel Orrego Franco"
TOTAL = 8
ROJO, AZUL, GRIS, MORADO, TINTA = c.ROJO, c.AZUL, c.GRIS, c.MORADO, c.TINTA
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
def guardar(fig, n):
    fig.savefig(SALIDA / f"{n:02d}.png", dpi=100, facecolor=c.FONDO); plt.close(fig)

# 2. Once años de casos
pico, cuando = int(serie.max()), serie.idxmax()
antes = serie[:"2022-12-31"]; pico_antes, cuando_antes = int(antes.max()), antes.idxmax()
parte_2024 = serie["2024-01-07":"2024-12-29"].sum() / serie.sum() * 100
assert 38 <= parte_2024 <= 42, parte_2024
fig, ax = c._lienzo("DENGUE EN BUCARAMANGA, 2015 A 2025", "En 2024 el dengue se salió\nde la escala",
                    f"Casos notificados por semana. En un solo año llegaron cuatro de cada diez\ncasos de once años. El pico fue cuatro veces el mayor que se había visto.", PIE, f"2/{TOTAL}")
assert 3.8 <= pico / pico_antes <= 4.3, pico / pico_antes
ax.fill_between(serie.index, serie.values, color=AZUL, alpha=0.18, lw=0); ax.plot(serie.index, serie.values, color=AZUL, lw=2.2)
ax.scatter([cuando], [pico], s=160, color=ROJO, zorder=3)
ax.annotate(f"{pico} casos\nen una semana", (cuando, pico), xytext=(-16, -6), textcoords="offset points", ha="right", va="center", fontsize=20, family=c.SERIF, weight="bold", color=ROJO, linespacing=1.1)
ax.set_ylim(0, pico * 1.08); ax.margins(x=0.01); c._fuente_ejes(ax); guardar(fig, 2)

# 3. La pregunta y los tres supuestos
fig = c.lamina_texto("LA PREGUNTA", "¿Cuántos casos habrá\nen dos semanas?", [
    "Es un plazo corto, y aun así es el plazo en que\nun pronóstico todavía sirve para prepararse.",
    "«Igual que la última semana» supone que\nnada cambia. Es la vara que hay que superar.",
    "El aprendizaje automático supone que el futuro\nse parece a los patrones que ya vio.",
    "El modelo SIR supone un mecanismo: la gente se\ncontagia, se recupera y deja de ser susceptible.",
], PIE, f"3/{TOTAL}"); guardar(fig, 3)

# 4. El pronóstico a dos semanas
def pronostico(m): return dos[dos.modelo == m].sort_values("fecha").set_index("fecha").pred
error_medio = np.mean([mae2[SIR], mae2[INGENUO], mae2[RIDGE]]); porcentual = np.mean([mape2[SIR], mape2[INGENUO], mape2[RIDGE]])
assert 18 <= porcentual <= 23, porcentual
fig, ax = c._lienzo("DOS SEMANAS ANTES", "Los tres se equivocan\ncasi lo mismo",
                    f"Pronóstico hecho dos semanas antes, frente a lo que pasó. En promedio fallan\npor unos {error_medio:.0f} casos por semana, cerca de uno de cada cinco.", PIE, f"4/{TOTAL}")
real = serie["2023-01-01":]
ax.plot(real.index, real.values, color=TINTA, lw=3.6, solid_capstyle="round", label="Casos que hubo")
ax.plot(pronostico(INGENUO), color=GRIS, lw=2.4, label="Igual que la última semana")
ax.plot(pronostico(RIDGE), color=AZUL, lw=2.0, label="Aprendizaje automático (regresión)")
ax.plot(pronostico(SIR), color=ROJO, lw=2.4, label="Modelo SIR")
ax.legend(loc="upper left", frameon=False, prop={"family": c.COND, "size": 18}); ax.margins(x=0.01); ax.set_ylim(0, 680)
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y")); c._fuente_ejes(ax); guardar(fig, 4)

# 5. ¿Qué significa «casi lo mismo»? La diferencia con su margen
fig, ax = c._lienzo("¿ES AZAR?", "Ninguno le gana con certeza\na repetir el último dato",
                    "Diferencia de error frente a «igual que la última semana», con su margen\nde incertidumbre. Si el margen toca el cero, la ventaja puede ser azar.", PIE, f"5/{TOTAL}", izquierda=0.30, derecha=0.92)
filas = [(SIR, "Modelo SIR", ROJO), (BOSQUE, "Bosque aleatorio", AZUL), (BOOSTING, "Boosting", AZUL), (RIDGE, "Regresión\ncon rezagos", AZUL)]
for i, (m, nombre, color) in enumerate(filas[::-1]):
    d, lo, hi = contra[m]
    ax.plot([lo, hi], [i, i], color=color, lw=7, solid_capstyle="round", alpha=0.45); ax.scatter([d], [i], s=260, color=color, zorder=3)
ax.axvline(0, color=TINTA, lw=1.6)
ax.set_yticks(range(len(filas))); ax.set_yticklabels([f[1] for f in filas[::-1]], fontsize=20); ax.set_ylim(-0.7, len(filas) - 0.3)
limite = max(abs(v) for d in contra.values() for v in d[1:]) * 1.25; ax.set_xlim(-limite, limite)
ax.text(-limite, len(filas) - 0.42, "← se equivoca menos", fontsize=17, family=c.COND, color="#5F6B7A", ha="left", va="center")
ax.text(limite, len(filas) - 0.42, "se equivoca más →", fontsize=17, family=c.COND, color="#5F6B7A", ha="right", va="center")
ax.set_xlabel("casos por semana de diferencia", fontsize=18, family=c.COND, color="#3A3A3A")
ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#DADDE1", lw=1); ax.spines["bottom"].set_visible(False); c._fuente_ejes(ax); guardar(fig, 5)

# 6. Los parámetros del SIR, interpretados. Ajuste a las 52 semanas de 2024 con el relevo entre casos fijo en 16 días.
DIAS = 16
y2024 = serie["2024-01-07":"2024-12-29"].values.astype(float)
a16 = ajustar(y2024, gamma=7 / DIAS)
r16 = a16["beta"] - a16["gamma"]; duplicacion = np.log(2) / r16
print(f"2024 con relevo de {DIAS} días: R0 = {a16['R0']:.3f} | r = {r16:.4f} | duplicación = {duplicacion:.1f} semanas | N = {a16['N']:.0f}")
assert 6.0 <= a16["R0"] * 5 <= 6.4 and 6.5 <= duplicacion <= 7.5
fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=c.FONDO)
fig.patches.append(plt.Rectangle((0, 0.9926), 1, 0.0074, transform=fig.transFigure, color=ROJO))
fig.text(0.067, 0.935, " LO QUE DICE EL MODELO ", fontsize=19, family=c.COND, weight="semibold", color="white", va="center", bbox=dict(boxstyle="square,pad=0.35", fc=ROJO, ec="none"))
fig.text(0.067, 0.885, "Cuatro números del SIR y\nlo que significa cada uno", fontsize=44, family=c.SERIF, weight="bold", color=TINTA, va="top", linespacing=1.05)
parametros = [
    (f"{c._numero(r16, 2)}", "por semana", "Velocidad", f"Al comienzo de 2024 los casos se\nduplicaban cada {duplicacion:.0f} semanas.", ROJO),
    (f"{DIAS}", "días", "Relevo", "Tiempo entre un caso y los que contagia.\nNo sale del dato: lo tomé de un estudio.", GRIS),
    (f"{c._numero(a16['R0'], 2)}", "R0", "Contagio", "Cada cinco enfermos dejaban unos seis\nnuevos. Por encima de 1, la epidemia crece.", AZUL),
    (f"{c._numero(round(a16['N'], -2), 0)}", "personas", "Alcance", "La gente que el modelo necesita para explicar\nla curva. No es la población de la ciudad.", MORADO),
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

# 7. Lo que el dato no deja medir: el R0 que resulta según el relevo que se suponga
duraciones = np.array([0.5, 1, 1.5, 2, DIAS / 7, 3, 4, 5, 6, 8, 10, 13, 16, 20])
perfil, anterior = [], None
for d in duraciones:
    a = ajustar(y2024, gamma=1 / d, inicio=anterior); anterior = a["x"]; perfil.append((d, a["R0"], a["logver"]))
perfil = pd.DataFrame(perfil, columns=["duracion", "R0", "logver"]).set_index("duracion")
cima = perfil.logver.idxmax(); R0_cima = perfil.loc[cima, "R0"]
print(f"Cima de la verosimilitud perfilada: relevo de {cima:.0f} semanas, R0 = {R0_cima:.2f}; con {DIAS} días, R0 = {a16['R0']:.2f}")
assert abs(R0_cima - 2.6) < 0.06 and abs(a16["R0"] - 1.23) < 0.01 and cima == 13
fig, ax = c._lienzo("LO QUE EL DATO NO DICE", "El mismo dato admite un R0\nde 1,2 o de 2,6",
                    "R0 que resulta según cuánto se suponga que dura el relevo entre casos.\nLa curva de casos fija la velocidad de la epidemia y deja libre ese supuesto.", PIE, f"7/{TOTAL}")
ax.plot(perfil.index, perfil.R0, color=AZUL, lw=4, solid_capstyle="round")
ax.scatter([DIAS / 7], [a16["R0"]], s=260, color=ROJO, zorder=3)
ax.annotate(f"Relevo de {DIAS} días,\nel que mide un estudio:\nR0 = {c._numero(a16['R0'], 2)}", (DIAS / 7, a16["R0"]), xytext=(6.6, 1.62), textcoords="data", fontsize=18, family=c.COND, weight="semibold", color=ROJO, va="top", linespacing=1.25,
            arrowprops=dict(arrowstyle="-", color=ROJO, lw=1.2, shrinkA=4, shrinkB=8))
ax.scatter([cima], [R0_cima], s=260, color=MORADO, zorder=3)
ax.annotate(f"Relevo de {cima:.0f} semanas,\nel que prefiere el modelo solo:\nR0 = {c._numero(R0_cima, 1)}", (cima, R0_cima), xytext=(-18, 26), textcoords="offset points", fontsize=18, family=c.COND, weight="semibold", color=MORADO, ha="right", va="bottom", linespacing=1.25)
ax.axhline(1, color="#3A3A3A", lw=1); ax.set_ylim(0.8, perfil.R0.max() * 1.05)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.set_xticks([0, 4, 8, 12, 16, 20]); ax.set_xlabel("relevo entre casos que se supone (semanas)", fontsize=18, family=c.COND, color="#3A3A3A"); c._fuente_ejes(ax); guardar(fig, 7)

# 8. Cierre
bajada = dos[dos.fecha > cuando].groupby("modelo").sesgo.mean()
print("Sesgo en la bajada, a dos semanas:", {m: round(bajada[m], 1) for m in (SIR, INGENUO, RIDGE, BOSQUE, BOOSTING)})
assert abs(bajada[SIR]) < 2 and all(11 <= bajada[m] <= 14 for m in (INGENUO, RIDGE, BOSQUE, BOOSTING))
fig = c.lamina_texto("CIERRE", "Lo que me llevo", [
    "A dos semanas, un modelo con mecanismo y uno\nsin mecanismo pronostican parecido.",
    "El mecanismo se nota cuando la epidemia baja. Ahí los\notros anuncian unos 13 casos de más, y el SIR casi ninguno.",
    "El SIR entrega además números que se pueden leer\ny discutir. El R0 depende de un supuesto que el dato\nno alcanza a comprobar.",
    "Usé la serie ya consolidada. En tiempo real las últimas\nsemanas llegan incompletas, y eso no lo medí.",
], "Código y datos: github.com/cmorregof/taller-cd-ml-2026-2\nCarlos Manuel Orrego Franco", f"8/{TOTAL}"); guardar(fig, 8)

from PIL import Image
portada = Path("documentos/posts/dengue_01_portada.png")
paginas = [Image.open(p).convert("RGB") for p in ([portada] if portada.exists() else []) + sorted(SALIDA.glob("0[2-9].png"))]
paginas[0].save(Path("documentos/posts") / "carrusel_quien_pronostica_el_dengue.pdf", save_all=True, append_images=paginas[1:], resolution=100)
print("PDF con", len(paginas), "páginas")
