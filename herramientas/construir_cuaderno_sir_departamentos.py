"""Genera cursos/metodos_numericos/sir_dengue_por_departamento.ipynb.

    python herramientas/construir_cuaderno_sir_departamentos.py

Cuaderno de Métodos Numéricos: un modelo SIR resuelto con RK4 y ajustado por máxima verosimilitud a la ola de dengue
más grande del departamento que el estudiante escoja. Es autocontenido: no usa el paquete `taller`, solo numpy, scipy,
pandas y matplotlib, y lee datos/dengue_semanal_departamentos.csv desde GitHub. Va completo, sin huecos.
"""
from pathlib import Path
import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
NOMBRE = "sir_dengue_por_departamento"
CARPETA = "cursos/metodos_numericos"
COLAB = f"https://colab.research.google.com/github/cmorregof/taller-cd-ml-2026-2/blob/main/{CARPETA}/{NOMBRE}.ipynb"
DATOS = "https://raw.githubusercontent.com/cmorregof/taller-cd-ml-2026-2/main/datos/dengue_semanal_departamentos.csv"

CELDAS = [
("md", f'''
# El dengue de tu departamento, con RK4 y máxima verosimilitud

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

Carlos Manuel Orrego Franco · Métodos Numéricos · Universidad Nacional de Colombia, Sede Manizales

Este cuaderno toma la ola de dengue más grande de un departamento de Colombia y le ajusta un modelo SIR. El sistema de ecuaciones diferenciales se resuelve con un Runge-Kutta de orden 4 escrito a mano, y los parámetros se estiman por máxima verosimilitud. Es el mismo ejercicio que ya hicimos en clase, ahora para cualquier departamento.

**Lo único que tienes que cambiar está en la celda 1.** Todo lo demás se corre tal cual: **Entorno de ejecución → Ejecutar todas**. Tarda entre uno y dos minutos.

> **Los datos.** Son los casos de dengue y dengue grave que notifica el sistema SIVIGILA, contados por semana epidemiológica y por departamento donde ocurrió el contagio. Los publica el Instituto Nacional de Salud en datos.gov.co en dos conjuntos: [2007 a 2021](https://www.datos.gov.co/d/4hyg-wa9d) (licencia CC BY-SA 4.0) y [2022 a 2024](https://www.datos.gov.co/d/wns8-p38i) (CC BY 4.0). Ábrelos y míralos antes de empezar. Yo los junté en [un solo archivo](https://github.com/cmorregof/taller-cd-ml-2026-2/blob/main/datos/dengue_semanal_departamentos.csv) con [este script](https://github.com/cmorregof/taller-cd-ml-2026-2/blob/main/herramientas/construir_dengue_departamentos.py), y ese archivo es el que lee el cuaderno.
'''),
("md", r'''
## 1. Lo que puedes cambiar
'''),
("code", r'''
# ══════════════════════ ✏️  CAMBIA AQUÍ ══════════════════════

DEPARTAMENTO = "CALDAS"
# El departamento que quieres estudiar. Da igual si lo escribes con mayúsculas, minúsculas o sin tilde.
# La celda 3 imprime la lista de nombres válidos. Ejemplos: "Tolima", "boyaca", "VALLE", "Nariño".

PICO = None
# None: el cuaderno busca la ola más grande de toda la serie.
# Un año, por ejemplo 2019: estudia la ola cuyo pico cae en ese año.

SEMANAS = None
# None: la ventana de la ola se calcula sola, de valle a valle (ver la sección 4).
# Para fijarla a mano, escribe el domingo de inicio y el de fin, por ejemplo ("2023-09-24", "2024-12-08").

RELEVO_DIAS = 16
# Días que pasan, en promedio, entre un caso y los casos que ese caso produce.
# 16 días es lo que midieron Aldstadt y colaboradores (2012). Es el supuesto que más pesa en R0 (sección 10).

PASOS = 4
# Pasos de RK4 por semana: h = 1/PASOS. La sección 5 muestra por qué 4 basta.

# ═════════════════════════════════════════════════════════════
'''),
("md", r'''
## 2. Arranque

Esta celda carga las librerías y define los colores. No hay que cambiarle nada.
'''),
("code", f'''
import time, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, brentq
from scipy.special import gammaln

URL_DATOS = "{DATOS}"
AZUL, ROJO, MORADO, GRIS, TINTA = "#1D4E89", "#D7263D", "#6C4AB6", "#9AA5B1", "#121212"
plt.rcParams.update({{"figure.figsize": (10, 4), "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.prop_cycle": plt.cycler(color=[AZUL, ROJO, MORADO, GRIS]),
                     "date.converter": "concise"}})
reloj = time.time()
print("Listo.")
'''),
("md", r'''
## 3. Los datos

El archivo tiene una fila por departamento y por semana epidemiológica, que va de domingo a sábado. La tabla dice, para cada departamento, cuántos casos tuvo en total y cuál fue su peor año. Los de abajo tienen tan pocos casos que el ajuste no diría nada: el cuaderno se detiene si escoges uno de ellos.
'''),
("code", r'''
datos = pd.read_csv(URL_DATOS, parse_dates=["semana_inicio"])
datos["año"] = (datos["semana_inicio"] + pd.Timedelta(days=3)).dt.year        # el año epidemiológico es el del miércoles de la semana

anual = datos.groupby(["departamento", "año"])["casos"].sum().unstack()
resumen = pd.DataFrame({"casos 2007-2024": anual.sum(axis=1), "peor año": anual.idxmax(axis=1), "casos ese año": anual.max(axis=1)})
print(f"{datos['departamento'].nunique()} departamentos, {datos['semana_inicio'].nunique()} semanas, {datos['casos'].sum():,} casos".replace(",", " "))
display(resumen.sort_values("casos 2007-2024", ascending=False))

def normalizar(texto):
    """Quita tildes, espacios de sobra y mayúsculas, para que «Boyacá» y «BOYACA» sean lo mismo."""
    return unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().upper().strip()

validos = {normalizar(d): d for d in datos["departamento"].unique()}
if normalizar(DEPARTAMENTO) not in validos:
    raise ValueError(f"No encuentro «{DEPARTAMENTO}». Escribe en la celda 1 uno de estos: {', '.join(sorted(validos.values()))}")
DPTO = validos[normalizar(DEPARTAMENTO)]
serie = datos[datos["departamento"] == DPTO].set_index("semana_inicio")["casos"].astype(float)

fig, eje = plt.subplots(figsize=(11, 3.6))
eje.fill_between(serie.index, serie.values, color=AZUL, alpha=0.18, lw=0); eje.plot(serie.index, serie.values, color=AZUL, lw=1.2)
eje.set(title=f"Dengue en {DPTO.title()}: casos por semana, 2007 a 2024", ylabel="casos por semana"); plt.show()
'''),
("md", r'''
## 4. La ola

El SIR describe una sola ola: sube, llega a un pico y baja. Hay que darle un tramo de la serie que se parezca a eso. El año calendario es mala ventana, porque las epidemias de dengue suelen empezar en un año y terminar en el siguiente, y cortar en enero le quita al modelo la subida.

Por eso la ventana se calcula así: se suaviza la serie con una media móvil de cinco semanas, se busca el pico de la ola y se toma desde la semana más baja del año anterior al pico hasta la semana más baja del año siguiente. Es una ventana de valle a valle. Si `SEMANAS` no es `None`, se usa la que escribiste.
'''),
("code", r'''
MINIMO_DE_CASOS = 500        # por debajo de esto, el ajuste dice más del ruido que de la epidemia

def ventana_de_valle_a_valle(serie, pico=None):
    suave = serie.rolling(5, center=True, min_periods=1).mean()
    cuando = suave.idxmax() if pico is None else suave[suave.index.year == int(pico)].idxmax()
    i = serie.index.get_loc(cuando)
    inicio = suave.iloc[max(0, i - 52): i + 1].idxmin()
    fin = suave.iloc[i: i + 53].idxmin()
    return inicio, fin

if SEMANAS is None:
    inicio, fin = ventana_de_valle_a_valle(serie, PICO)
else:
    inicio, fin = pd.Timestamp(SEMANAS[0]), pd.Timestamp(SEMANAS[1])
ola = serie[inicio:fin]
y = ola.values
fechas = ola.index

print(f"{DPTO.title()}: ola del {inicio.date()} al {fin.date()} | {len(y)} semanas | {int(y.sum()):,} casos | pico de {int(y.max())} en la semana del {ola.idxmax().date()}".replace(",", " "))
if y.sum() < MINIMO_DE_CASOS or len(y) < 15:
    raise RuntimeError(f"La ola de {DPTO.title()} tiene {int(y.sum())} casos en {len(y)} semanas. Con tan poco el ajuste no dice nada. "
                       "Escoge otro departamento, u otro año en PICO, en la celda 1.")

fig, eje = plt.subplots(figsize=(11, 3.6))
desde = max(serie.index[0], inicio - pd.Timedelta(weeks=60)); hasta = min(serie.index[-1], fin + pd.Timedelta(weeks=60))
eje.plot(serie[desde:hasta].index, serie[desde:hasta].values, color=GRIS, lw=1.2, label="serie")
eje.plot(fechas, y, color=AZUL, lw=2, label="la ola que se ajusta")
eje.axvspan(inicio, fin, color=AZUL, alpha=0.08)
eje.set(title=f"La ventana de la ola en {DPTO.title()}", ylabel="casos por semana"); eje.legend(frameon=False); plt.show()
'''),
("md", r'''
## 5. El modelo y el integrador

El SIR divide una población efectiva de tamaño $N$ en susceptibles $S$, infectados $I$ y recuperados $R$. Con el tiempo $t$ en semanas,

$$S' = -\beta\,\frac{S\,I}{N},\qquad I' = \beta\,\frac{S\,I}{N}-\gamma\,I,\qquad R'=\gamma\,I,\qquad S(0)=N-I_0,\quad I(0)=I_0.$$

$1/\gamma$ es el relevo: el tiempo medio entre un caso y los que produce. El número reproductivo es $R_0=\beta/\gamma$, y al comienzo de la ola los casos crecen como $e^{rt}$ con $r=\beta-\gamma$. El dato no ve $I(t)$: ve los casos nuevos de cada semana, que en el modelo son los susceptibles que dejaron de serlo,

$$\mu_w = S(t_w)-S(t_w+1).$$

El sistema no tiene solución en fórmula cerrada. Lo resolvemos con RK4:

$$k_1=f(t_i,w_i),\quad k_2=f\!\left(t_i+\tfrac h2,\,w_i+\tfrac h2k_1\right),\quad k_3=f\!\left(t_i+\tfrac h2,\,w_i+\tfrac h2k_2\right),\quad k_4=f(t_i+h,\,w_i+h\,k_3),$$

$$w_{i+1}=w_i+\tfrac h6\,(k_1+2k_2+2k_3+k_4).$$

La primera comprobación es la del libro de Burden: para $y'=y-t^2+1$, $y(0)=0{,}5$, con $h=0{,}2$ y diez pasos, RK4 debe dar $5{,}3053630$.
'''),
("code", r'''
def rk4(f, t0, y0, h, n):
    """Runge-Kutta de orden 4 para y' = f(t, y), y(t0) = y0. Da n pasos de tamaño h."""
    t = t0 + h * np.arange(n + 1)
    w = np.zeros((n + 1, np.size(y0))); w[0] = y0
    for i in range(n):
        k1 = f(t[i], w[i])
        k2 = f(t[i] + h / 2, w[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, w[i] + h / 2 * k2)
        k4 = f(t[i] + h, w[i] + h * k3)
        w[i + 1] = w[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, w

def euler(f, t0, y0, h, n):
    """Euler explícito, para comparar."""
    t = t0 + h * np.arange(n + 1)
    w = np.zeros((n + 1, np.size(y0))); w[0] = y0
    for i in range(n):
        w[i + 1] = w[i] + h * f(t[i], w[i])
    return t, w

burden = rk4(lambda t, u: u - t**2 + 1, 0.0, 0.5, 0.2, 10)[1][-1, 0]
print(f"RK4 en el problema de Burden: {burden:.7f} (el libro dice 5.3053630)")
assert abs(burden - 5.3053630) < 5e-7, "RK4 no reproduce el valor del libro: revisa la función antes de seguir."
'''),
("md", r'''
### ¿Cuántos pasos por semana?

Antes de ajustar nada conviene saber cuánto error mete el integrador. Resuelvo un SIR de prueba hasta la semana 30 con pasos cada vez más pequeños, con Euler y con RK4, y comparo $S(30)$ con una solución de referencia de `solve_ivp` con tolerancias muy finas. Si el método es de orden $p$, partir el paso a la mitad divide el error por $2^p$.
'''),
("code", r'''
def sir(t, u, beta, gamma, N):
    S, I = u[0], u[1]
    contagios = beta * S * I / N
    return np.array([-contagios, contagios - gamma * I])

prueba = dict(beta=1.3 * 7 / 16, gamma=7 / 16, N=10_000.0)
f_prueba = lambda t, u: sir(t, u, **prueba)
T, u0 = 30, np.array([10_000.0 - 10.0, 10.0])
referencia = solve_ivp(f_prueba, (0, T), u0, method="DOP853", rtol=1e-12, atol=1e-9).y[0, -1]

filas = []
for por_semana in [1, 2, 4, 8, 16, 32]:
    h = 1 / por_semana
    filas.append({"pasos por semana": por_semana, "h": h,
                  "error de Euler": abs(euler(f_prueba, 0, u0, h, T * por_semana)[1][-1, 0] - referencia),
                  "error de RK4": abs(rk4(f_prueba, 0, u0, h, T * por_semana)[1][-1, 0] - referencia)})
convergencia = pd.DataFrame(filas).set_index("pasos por semana")
for metodo in ("Euler", "RK4"):
    e = convergencia[f"error de {metodo}"].values
    convergencia[f"orden observado ({metodo})"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
display(convergencia.style.format({"h": "{:.4f}", "error de Euler": "{:.2e}", "error de RK4": "{:.2e}",
                                   "orden observado (Euler)": "{:.2f}", "orden observado (RK4)": "{:.2f}"}))

fig, eje = plt.subplots(figsize=(6.5, 4))
eje.loglog(convergencia["h"], convergencia["error de Euler"], "o-", color=GRIS, label="Euler")
eje.loglog(convergencia["h"], convergencia["error de RK4"], "o-", color=ROJO, label="RK4")
eje.set(xlabel="tamaño de paso h (semanas)", ylabel="error en S(30), personas", title="Error contra tamaño de paso"); eje.legend(frameon=False); plt.show()
print(f"Con {PASOS} pasos por semana, RK4 se equivoca en {convergencia.loc[PASOS, 'error de RK4']:.1e} personas de 10.000. "
      "Es mucho menos que el error de cualquier conteo semanal.")
'''),
("md", r'''
Para estimar los parámetros hay que resolver el sistema decenas de miles de veces. Por eso la celda siguiente escribe el mismo RK4 con dos números sueltos, $S$ e $I$, en lugar de arreglos de numpy, que en Python es unas diez veces más rápido. La celda comprueba que las dos versiones dan lo mismo.
'''),
("code", r'''
def casos_del_modelo(beta, gamma, N, I0, semanas, pasos=PASOS):
    """Casos nuevos por semana que predice el SIR, con RK4 de h = 1/pasos escrito para (S, I)."""
    h = 1.0 / pasos
    S, I = N - I0, I0
    salida = np.empty(semanas); S_antes = S
    for w in range(semanas):
        for _ in range(pasos):
            c = beta * S * I / N;                                a1, b1 = -c, c - gamma * I
            S2, I2 = S + h / 2 * a1, I + h / 2 * b1; c = beta * S2 * I2 / N; a2, b2 = -c, c - gamma * I2
            S3, I3 = S + h / 2 * a2, I + h / 2 * b2; c = beta * S3 * I3 / N; a3, b3 = -c, c - gamma * I3
            S4, I4 = S + h * a3, I + h * b3;         c = beta * S4 * I4 / N; a4, b4 = -c, c - gamma * I4
            S += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); I += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        salida[w] = S_antes - S; S_antes = S
    return salida

_, w = rk4(f_prueba, 0, u0, 1 / PASOS, T * PASOS)
con_arreglos = w[::PASOS, 0][:-1] - w[::PASOS, 0][1:]
print(f"Mayor diferencia entre las dos versiones de RK4: {np.abs(con_arreglos - casos_del_modelo(**prueba, I0=10.0, semanas=T)).max():.1e} casos")
'''),
("md", r'''
## 6. La verosimilitud

Los datos son conteos, y su dispersión crece con su tamaño. Por eso suponemos que el conteo de cada semana sigue una **binomial negativa** con media $\mu_w$, la que dice el modelo, y dispersión $k$:

$$y_w\sim\text{BinNeg}(\mu_w,\,k),\qquad \operatorname{Var}[y_w]=\mu_w+\frac{\mu_w^2}{k}.$$

Con las semanas independientes dado el modelo, la log-verosimilitud es

$$\ell(\theta)=\sum_{w=1}^{n}\left[\ln\Gamma(y_w+k)-\ln\Gamma(k)-\ln\Gamma(y_w+1)+k\ln\frac{k}{k+\mu_w}+y_w\ln\frac{\mu_w}{k+\mu_w}\right].$$

El relevo $1/\gamma$ queda fijo en `RELEVO_DIAS`, porque la curva de casos no lo identifica (lo vemos en las secciones 8 y 10). Se estiman los otros cuatro: $\theta=(R_0,N,I_0,k)$.

La optimización usa Nelder-Mead, que no necesita derivadas, sobre los logaritmos de los parámetros, para que ninguno se vuelva negativo. $N$ se escribe como los casos observados más una cantidad positiva, porque la población efectiva no puede ser menor que ellos. Como Nelder-Mead puede quedarse en un máximo local, arranca desde cuatro puntos y se queda con el mejor.
'''),
("code", r'''
def log_verosimilitud(y, mu, k):
    mu = np.maximum(mu, 1e-9)
    return np.sum(gammaln(y + k) - gammaln(k) - gammaln(y + 1) + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))

def ajustar(y, gamma, R0=None, inicio=None):
    """Máxima verosimilitud del SIR con gamma fija. Si R0 viene dado, también queda fijo y se estiman N, I0 y k.

    Se optimiza sobre p = (ln R0, ln(N − casos), ln I0, ln k)."""
    y = np.asarray(y, dtype=float); n = len(y); total = y.sum()
    libres = slice(0, 4) if R0 is None else slice(1, 4)
    def leer(p):
        p = np.clip(p, -30, 30)
        R = np.exp(p[0]) if R0 is None else R0
        N = total + np.exp(p[1]); I0 = min(np.exp(p[2]), 0.9 * N); k = np.exp(p[3])
        return R * gamma, N, I0, k
    def menos_log_ver(q):
        p = np.r_[np.log(R0) if R0 is not None else [], q]
        beta, N, I0, k = leer(p)
        mu = casos_del_modelo(beta, gamma, N, I0, n)
        return -log_verosimilitud(y, mu, k) if np.all(np.isfinite(mu)) else 1e12
    if inicio is not None:
        arranques = [np.asarray(inicio, dtype=float)]
    else:
        arranques = [np.array([np.log(r0), np.log(total * veces), np.log(max(y[:4].mean(), 1.0)), np.log(10.0)])
                     for r0 in (1.2, 2.0) for veces in (0.5, 5.0)]
    mejor = None
    for p0 in arranques:
        res = minimize(menos_log_ver, p0[libres], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 4000, "maxfev": 4000})
        if mejor is None or res.fun < mejor.fun:
            mejor = res
    p = np.r_[np.log(R0) if R0 is not None else [], mejor.x]
    beta, N, I0, k = leer(p)
    return {"beta": beta, "gamma": gamma, "R0": beta / gamma, "r": beta - gamma, "N": N, "I0": I0, "k": k,
            "logver": -mejor.fun, "p": p, "mu": casos_del_modelo(beta, gamma, N, I0, n)}
'''),
("md", r'''
## 7. La estimación
'''),
("code", r'''
GAMMA = 7 / RELEVO_DIAS                          # el relevo está en días y el modelo en semanas
a = ajustar(y, GAMMA)

print(f"Estimadores de máxima verosimilitud para {DPTO.title()}, con un relevo de {RELEVO_DIAS} días")
print(f"  R0 = {a['R0']:.3f}            cada diez enfermos dejaban unos {10 * a['R0']:.0f} nuevos al comienzo de la ola")
print(f"  r  = {a['r']:.3f} por semana" + (f"    los casos se duplicaban cada {np.log(2) / a['r']:.1f} semanas" if a["r"] > 0 else "    la ola no crecía"))
print(f"  N  = {a['N']:,.0f} personas".replace(",", " ") + "    población efectiva: la que el modelo necesita para explicar la curva")
print(f"  I0 = {a['I0']:.0f}                infectados al comienzo de la ventana")
print(f"  k  = {a['k']:.1f}                dispersión: entre más pequeño, más se alejan los datos de una Poisson")
print(f"  log-verosimilitud máxima = {a['logver']:.2f}")

mu = a["mu"]; desviacion = np.sqrt(mu + mu**2 / a["k"]); residuos = (y - mu) / desviacion
fig, (izq, der) = plt.subplots(1, 2, figsize=(13, 4.2))
izq.fill_between(fechas, np.maximum(mu - 2 * desviacion, 0), mu + 2 * desviacion, color=ROJO, alpha=0.15, label="± 2 desviaciones estándar")
izq.plot(fechas, mu, color=ROJO, lw=2, label="SIR ajustado")
izq.plot(fechas, y, "o", color=TINTA, ms=3.5, label="casos observados")
izq.set(title=f"El SIR ajustado a la ola de {DPTO.title()}", ylabel="casos por semana"); izq.legend(frameon=False)
der.axhline(0, color=GRIS); der.stem(fechas, residuos, linefmt=AZUL, markerfmt="o", basefmt=" ")
der.set(title="Residuos estandarizados", ylabel="(dato − modelo) / desviación"); plt.tight_layout(); plt.show()
cambios = int((np.diff(np.sign(residuos)) != 0).sum())
print(f"Pico observado: {int(y.max())} | pico del modelo: {mu.max():.0f} | semanas fuera de la banda: {int((np.abs(residuos) > 2).sum())} de {len(y)}")
print(f"Los residuos cambian de signo {cambios} veces en {len(y)} semanas. Si fueran puro azar, esperaríamos unas {(len(y) - 1) / 2:.0f}.")
'''),
("md", r'''
Cómo leer la gráfica. La banda roja es lo que el modelo considera variación normal alrededor de su curva. Si los residuos fueran azar, cambiarían de signo a cada rato. Cuando vienen en rachas largas del mismo signo, la curva del SIR tiene una forma distinta a la de la ola. Suele pasar cuando la ola tiene dos crestas, porque el SIR solo sabe dibujar una.

## 8. La superficie de log-verosimilitud

Es la gráfica del paso 7 del laboratorio de EDO, ahora con el dengue. En el internado cada punto de la rejilla $(\beta,\gamma)$ costaba una solución de la EDO. Aquí cada punto fija $\beta$ y $\gamma$ y maximiza la verosimilitud sobre los otros tres parámetros, $N$, $I_0$ y $k$. Eso es la **log-verosimilitud perfilada**,

$$\ell_p(\beta,\gamma)=\max_{N,\,I_0,\,k}\ \ell(\beta,\gamma,N,I_0,k).$$

El contorno blanco marca la región donde $\ell_p$ cae menos de $3{,}0$ unidades por debajo de su máximo, que para dos parámetros es la región de confianza aproximada de 95 %, como en el laboratorio. La rejilla va de relevos de media semana ($\gamma=2$) a cuarenta semanas ($\gamma=0{,}025$).

Hay un cambio frente al laboratorio. Si se dibuja en los ejes $(\beta,\gamma)$, la cima de esta superficie es una diagonal tan angosta que se ve como un hilo. Por eso la dibujamos girada: en el eje horizontal el relevo $1/\gamma$, y en el vertical la tasa de crecimiento $r=\beta-\gamma$. Es la misma superficie con otras coordenadas.

**Esta es la gráfica para mostrar tu caso.** El título lleva el nombre del departamento y los años de la ola.

'''),
("code", r'''
gammas = np.geomspace(1 / 40, 2, 14)                         # relevos de 40 semanas a media semana
ancho = max(0.3 * abs(a["r"]), 0.03)
rs = np.linspace(a["r"] - ancho, a["r"] + ancho, 15)         # la rejilla se arma en (gamma, r) y se dibuja en (beta, gamma)
superficie = np.full((len(rs), len(gammas)), np.nan)
centro = np.argmin(np.abs(rs - a["r"]))
arranque = a["p"]
for j, g_ in enumerate(gammas):
    anterior = arranque
    for i in np.argsort(np.abs(rs - a["r"])):                # empieza cerca de la cresta y se aleja
        R = (g_ + rs[i]) / g_
        if R <= 0:
            continue
        b = ajustar(y, g_, R0=R, inicio=anterior)
        superficie[i, j] = b["logver"]; anterior = b["p"]
        if i == centro:
            arranque = b["p"]                                # la columna siguiente arranca desde aquí

G, Rr = np.meshgrid(gammas, rs); B = G + Rr
cima = np.nanmax(superficie); i_c, j_c = np.unravel_index(np.nanargmax(superficie), superficie.shape)
region = superficie >= cima - 3.0

D = 1 / G                                                     # relevo en semanas
marcas = [0.5, 1, 2, 4, 8, 16, 40]
fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
mapa = izq.contourf(D, Rr, superficie, levels=np.linspace(cima - 30, cima, 21), cmap="viridis", extend="min")
fig.colorbar(mapa, ax=izq, label="log-verosimilitud perfilada")
izq.contour(D, Rr, superficie, levels=[cima - 3.0], colors="w", linewidths=2.2, linestyles="solid")
izq.plot(D[i_c, j_c], Rr[i_c, j_c], "w*", ms=14, mec="k", label="cima de la superficie")
izq.plot(RELEVO_DIAS / 7, a["r"], "*", color=ROJO, ms=17, mec="k", label=f"máxima verosimilitud con relevo de {RELEVO_DIAS} días")
izq.set(xscale="log", xlabel="relevo 1/γ (semanas, escala logarítmica)", ylabel="tasa de crecimiento r = β − γ (por semana)",
        title="Superficie de log-verosimilitud\n(contorno blanco: región de 95 %)")
izq.set_xticks(marcas); izq.set_xticklabels([f"{m:g}" for m in marcas])
izq.legend(loc="lower left", fontsize=9, framealpha=0.9)

der.scatter(D[region], (B / G)[region], s=28, color=ROJO, alpha=0.55, label="puntos de la rejilla dentro de la región")
mejor_r = Rr[np.nanargmax(superficie, axis=0), np.arange(len(gammas))]
der.plot(1 / gammas, 1 + mejor_r / gammas, "--", color=TINTA, lw=1.2, label="R0 en la cresta")
der.plot(RELEVO_DIAS / 7, a["R0"], "*", color=ROJO, ms=17, mec="k", label=f"relevo de {RELEVO_DIAS} días: R0 = {a['R0']:.2f}")
der.axhline(1, color=GRIS, lw=1)
der.set(xscale="log", xlabel="relevo 1/γ (semanas, escala logarítmica)", ylabel="R0 = β / γ = 1 + r / γ",
        title="El R0 que resulta en cada punto de la región")
der.set_xticks(marcas); der.set_xticklabels([f"{m:g}" for m in marcas])
der.legend(loc="upper left", fontsize=9, frameon=False)
fig.suptitle(f"Dengue en {DPTO.title()}, ola de {fechas[0].year}-{fechas[-1].year}: lo que la verosimilitud sabe y lo que no", fontweight="bold")
plt.tight_layout(); plt.show()

'''),
("md", r'''
Cómo leer el mapa. En el internado la cima era una isla: los datos fijaban $\beta$ y $\gamma$ a la vez. Aquí la cima es una **cresta**: la región blanca es angosta en $r$ y larga en el relevo. El panel de la derecha muestra lo que eso le hace a $R_0$. La sección 10 explica por qué pasa.

## 9. El intervalo de confianza para $R_0$

Si se acepta el relevo de `RELEVO_DIAS`, que trae un estudio y no los datos, $\gamma$ queda fija. Entonces se fija $R_0$ en un valor, se maximiza sobre $N$, $I_0$ y $k$, y se repite. La curva que resulta es la verosimilitud perfilada de $R_0$,

$$\ell_p(R_0)=\max_{N,\,I_0,\,k}\ \ell(R_0,N,I_0,k).$$

Con un solo parámetro, los valores de $R_0$ a menos de $1{,}92$ unidades de la cima forman un intervalo de confianza aproximado de 95 %. Los bordes se encuentran con `brentq`, el método de Brent para hallar raíces, sobre la función $\ell_p(R_0)-(\ell_{\max}-1{,}92)$.

'''),
("code", r'''
corte = a["logver"] - 1.92
perfil = lambda R: ajustar(y, GAMMA, R0=R, inicio=a["p"])["logver"]
g = lambda R: perfil(R) - corte

def borde(direccion):
    # Se aleja de la cima con pasos que se duplican hasta salir del intervalo, y luego afina con brentq.
    paso, dentro = 0.005 * a["R0"], a["R0"]
    while True:
        afuera = max(dentro + direccion * paso, 1e-3)
        if g(afuera) < 0:
            return brentq(g, min(dentro, afuera), max(dentro, afuera), xtol=1e-4)
        dentro, paso = afuera, 2 * paso

bajo, alto = borde(-1), borde(+1)
R0s = np.linspace(bajo - 0.4 * (alto - bajo), alto + 0.4 * (alto - bajo), 15)
curva = [perfil(R) for R in R0s]

fig, eje = plt.subplots(figsize=(6.5, 3.8))
eje.plot(R0s, curva, "o-", color=AZUL, ms=3); eje.axhline(corte, color=ROJO, ls=":")
eje.axvspan(bajo, alto, color=ROJO, alpha=0.10)
eje.set(xlabel="R0", ylabel="log-verosimilitud perfilada", title=f"R0 con un relevo de {RELEVO_DIAS} días · {DPTO.title()}"); plt.show()
print(f"R0 = {a['R0']:.3f}, intervalo de 95 %: de {bajo:.3f} a {alto:.3f}")

'''),
("md", r'''
## 10. Lo que el dato no dice

El intervalo de la sección 9 es angosto porque supone que el relevo es exactamente `RELEVO_DIAS`. La superficie de la sección 8 deja ver qué pasa si no se supone nada.

La explicación está en las ecuaciones. Al comienzo de la ola casi todos son susceptibles, y entonces $I'\approx(\beta-\gamma)\,I$. Lo que la curva de casos muestra es $r=\beta-\gamma$, y hay infinitas parejas $(\beta,\gamma)$ con la misma diferencia: son los puntos de la cresta. Como $R_0=\beta/\gamma=1+r/\gamma$, el mismo $r$ da un $R_0$ distinto en cada punto de la cresta. En estadística esto se llama un problema de **identificabilidad**: el dato estima bien $r$ y mal $R_0$, y el $R_0$ que se reporte depende del relevo que se traiga de afuera.

La celda lee la región blanca y lo pone en cifras.

'''),
("code", r'''
relevo_region = 1 / G[region]; R0_region = (B / G)[region]; r_region = Rr[region]
print(f"Dentro de la región de 95 % de {DPTO.title()}:")
print(f"  el relevo va de {relevo_region.min():.1f} a {relevo_region.max():.1f} semanas (la rejilla va de 0,5 a 40)")
print(f"  r va de {r_region.min():.3f} a {r_region.max():.3f} por semana")
print(f"  R0 va de {R0_region.min():.2f} a {R0_region.max():.2f}")
borde_rejilla = " Está en el borde de la rejilla: el dato preferiría un relevo todavía más extremo." if j_c in (0, len(gammas) - 1) else ""
print(f"\nLa cima de la superficie está en un relevo de {1 / G[i_c, j_c]:.1f} semanas.{borde_rejilla}")
print(f"El relevo de {RELEVO_DIAS} días queda {cima - a['logver']:.1f} unidades por debajo de la cima "
      + ("(dentro de la región)." if cima - a["logver"] < 3.0 else "(fuera de la región: este SIR y este dato rechazan ese relevo)."))
print(f"\nTiempo total del cuaderno: {time.time() - reloj:.0f} segundos.")

'''),
("md", r'''
Si la cima cae en un borde, en relevos de pocos días o de muchos meses, no es que el dengue funcione así. Nadie contagia dengue durante meses. El modelo usa el relevo para imitar una ola que no tiene la forma de un SIR, y eso dice algo del modelo, no del dengue.

## 11. Preguntas

1. Corre el cuaderno para Caldas, Tolima y Boyacá sin cambiar el relevo. ¿En cuál crece más rápido la ola, según $r$ y el tiempo de duplicación? ¿Coincide con el departamento que tuvo más casos?
2. Cambia `RELEVO_DIAS` a 12 y luego a 20. ¿Cuánto cambia $R_0$? ¿Y $r$? Ubica los tres puntos en la superficie de la sección 8 y explica la diferencia con la fórmula $R_0=1+r/\gamma$.
3. Cambia `PASOS` a 1. ¿Cambian los estimadores? Relaciónalo con la tabla de convergencia de la sección 5.
4. Mira los residuos de tu departamento. ¿Vienen en rachas? Busca en la gráfica de la sección 4 si la ola tuvo más de una cresta, y prueba con `SEMANAS` a ajustar solo una de ellas.
5. Escribe `"Bogota"` en la celda 1. ¿Por qué se detiene el cuaderno? ¿Qué dice eso de dónde se transmite el dengue?

## Límites

- El modelo no tiene mosquito, clima, serotipos ni inmunidad previa. Todo eso queda resumido en $\beta$ y $\gamma$.
- Un caso existe en el dato solo si la persona consultó y el médico notificó. La población efectiva $N$ absorbe ese subregistro, y por eso no es la población del departamento.
- Un departamento suma municipios con epidemias distintas, y un solo SIR las trata como una.
- El intervalo de 16 días viene de un estudio en Tailandia ([Aldstadt y colaboradores, 2012](https://doi.org/10.1111/j.1365-3156.2012.03040.x)). Con otra temperatura, ese tiempo cambia.
'''),
]

nb = nbf.v4.new_notebook()
for tipo, texto in CELDAS:
    texto = texto.strip("\n")
    nb.cells.append(nbf.v4.new_markdown_cell(texto) if tipo == "md" else nbf.v4.new_code_cell(texto))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nb.metadata["colab"] = {"provenance": []}
salida = RAIZ / CARPETA / f"{NOMBRE}.ipynb"
salida.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, salida)
print("Escrito:", salida)
