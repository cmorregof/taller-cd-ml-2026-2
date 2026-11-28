"""Carrusel: ¿a quién fichar si urge un gol? Se corre desde la raíz del repositorio.

Lee documentos/posts/qatar/jugadores.csv (lo deja herramientas/posts/qatar/ocasiones.py, con el modelo del cuaderno de la clase 4)
y documentos/posts/qatar/fichajes_enero_2023_premier.csv (lista oficial de premierleague.com, transcrita con su fuente por fila).
La portada (01) se arma con: python herramientas/posts/portada.py qatar

    python herramientas/posts/laminas_qatar.py     -> documentos/posts/qatar/02.png … 08.png y el PDF
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from taller import carrusel as c

DATOS = Path("documentos/posts/qatar"); SALIDA = DATOS
c.preparar_fuentes(); num = lambda v, d=0: c._numero(v, d)
ROJO, AZUL, GRIS, MORADO, TINTA = c.ROJO, c.AZUL, c.GRIS, c.MORADO, c.TINTA
PIE = "Fuente: StatsBomb Open Data, Mundial de 2022. Gol esperado calculado con el modelo del cuaderno de clase.\nCarlos Manuel Orrego Franco"
TOTAL = 8
def guardar(fig, n): fig.savefig(SALIDA / f"{n:02d}.png", dpi=100, facecolor=c.FONDO); plt.close(fig)
CORTO = {"Kylian Mbappé Lottin": "Mbappé", "Olivier Giroud": "Giroud", "Lionel Andrés Messi Cuccittini": "Messi", "Lautaro Javier Martínez": "Lautaro Martínez",
         "Julián Álvarez": "Julián Álvarez", "Breel-Donald Embolo": "Embolo", "Youssef En-Nesyri": "En-Nesyri", "Marcus Rashford": "Rashford",
         "Antoine Griezmann": "Griezmann", "Raphael Dias Belloli": "Raphinha", "Serge Gnabry": "Gnabry", "Harry Kane": "Kane", "Ousmane Dembélé": "Dembélé",
         "Theo Bernard François Hernández": "Theo Hernández", "Vinícius José Paixão de Oliveira Júnior": "Vinícius", "Enzo Fernandez": "Enzo Fernández", "João Félix Sequeira": "João Félix"}

j = pd.read_csv(DATOS / "jugadores.csv")
remates, sin_pase, servidos = int(j.remates.sum()), round((j.xg_sin_pase > 0).sum()), None
xg_total, xg_servido = j.xg.sum(), j.xg_servido_a_otros.sum()

# 2. De dónde sale un remate
REMATES, SERVIDOS = 1430, 1039                 # los imprime ocasiones.py
assert remates == REMATES and 72 <= SERVIDOS / REMATES * 100 <= 73.5
fig, ax = c._lienzo("DE DÓNDE SALE UN REMATE", "Casi tres de cada cuatro\nremates nacen de un pase",
                    f"Los {num(REMATES)} remates del Mundial, sin penales. En {num(SERVIDOS)} el balón se lo puso\nun compañero al que remató. Solo en {REMATES - SERVIDOS} no hubo pase previo.", PIE, f"2/{TOTAL}", izquierda=0.36, derecha=0.90)
ax.barh([1, 0], [SERVIDOS, REMATES - SERVIDOS], color=[AZUL, ROJO], height=0.55)
for y, v in ((1, SERVIDOS), (0, REMATES - SERVIDOS)):
    ax.text(v + 18, y, f"{num(v)}  ({v / REMATES * 100:.0f} %)", va="center", fontsize=24, family=c.SERIF, weight="bold", color=TINTA)
ax.set_yticks([1, 0]); ax.set_yticklabels(["Con pase de\nun compañero", "Sin pase previo"], fontsize=21); ax.set_xlim(0, 1400); ax.set_ylim(-0.6, 1.6)
ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False); c._fuente_ejes(ax)
for e in ax.get_yticklabels(): e.set_fontsize(21)
guardar(fig, 2)

# 3. Los que más ocasiones tuvieron, partidas en servidas y sin pase previo
top = j.sort_values("xg", ascending=False).head(8).iloc[::-1]
parte = (top.xg_sin_pase / top.xg).set_axis(top.jugador)
assert list(top.jugador.iloc[::-1][:4]) == ["Kylian Mbappé Lottin", "Olivier Giroud", "Lionel Andrés Messi Cuccittini", "Lautaro Javier Martínez"]
assert all(parte[n] < 0.12 for n in ("Kylian Mbappé Lottin", "Olivier Giroud", "Lautaro Javier Martínez", "Youssef En-Nesyri")) and 0.42 < parte["Lionel Andrés Messi Cuccittini"] < 0.46
fig, ax = c._lienzo("LOS QUE REMATAN", "A los que más ocasiones tuvieron\nse las pusieron casi todas",
                    "Ocasiones de cada jugador, en goles esperados y sin penales. A Mbappé, Giroud,\nLautaro y En-Nesyri les sirvieron nueve de cada diez. Messi es la excepción.", PIE, f"3/{TOTAL}", izquierda=0.30, derecha=0.93)
ax.barh(range(8), top.xg - top.xg_sin_pase, color=AZUL, height=0.62, label="Se la puso un compañero")
ax.barh(range(8), top.xg_sin_pase, left=top.xg - top.xg_sin_pase, color=ROJO, height=0.62, label="Sin pase previo")
ax.set_yticks(range(8)); ax.set_yticklabels([CORTO[n] for n in top.jugador], fontsize=20); ax.set_xlabel("goles esperados en el torneo", fontsize=18, family=c.COND, color="#3A3A3A")
ax.set_xlim(0, 4.6); ax.legend(loc="lower right", frameon=False, prop={"family": c.COND, "size": 18}); ax.grid(axis="y", visible=False); c._fuente_ejes(ax)
for e in ax.get_yticklabels(): e.set_fontsize(20)
import matplotlib.ticker as mt
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
guardar(fig, 3)

# 4. El que remata y el que crea
m = j[j.minutos >= 270].copy()
conteo = m.linea.value_counts(); assert conteo["mediocampista"] == 61 and conteo["defensa"] == 100 and conteo["delantero"] == 40
mb, gr = m.set_index("jugador").loc["Kylian Mbappé Lottin"], m.set_index("jugador").loc["Antoine Griezmann"]
assert mb.xg_90 > 0.42 and mb.crea_90 < 0.17 and gr.crea_90 > 0.5 and gr.xg_90 < 0.1
fig, ax = c._lienzo("DOS OFICIOS", "El que remata y el que crea\ncasi nunca son el mismo",
                    "Cada punto es un jugador con 270 minutos o más. Hacia la derecha remata más.\nHacia arriba crea más, con su pase o rematando sin que nadie le sirva.", PIE, f"4/{TOTAL}")
for linea, color in (("defensa", GRIS), ("mediocampista", MORADO), ("delantero", AZUL)):
    f = m[m.linea == linea]; ax.scatter(f.xg_90, f.crea_90, s=70, color=color, alpha=0.6, lw=0, label=linea.capitalize() + "s")
for nombre, dx, dy, ha in (("Kylian Mbappé Lottin", -10, 10, "right"), ("Antoine Griezmann", 10, 2, "left"), ("Lionel Andrés Messi Cuccittini", 10, 4, "left"),
                           ("Raphael Dias Belloli", 10, 4, "left"), ("Theo Bernard François Hernández", -10, 10, "right"), ("Olivier Giroud", -8, 10, "right")):
    f = m.set_index("jugador").loc[nombre]
    ax.scatter([f.xg_90], [f.crea_90], s=130, color=ROJO, zorder=3)
    ax.annotate(CORTO[nombre], (f.xg_90, f.crea_90), xytext=(dx, dy), textcoords="offset points", fontsize=18, family=c.SERIF, weight="bold", color=TINTA, ha=ha)
ax.set_xlabel("ocasiones que remata, por 90 minutos", fontsize=18, family=c.COND, color="#3A3A3A"); ax.set_ylabel("ocasiones que crea, por 90 minutos", fontsize=18, family=c.COND, color="#3A3A3A")
import matplotlib.ticker as mt
for eje in (ax.xaxis, ax.yaxis): eje.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.legend(loc="upper right", frameon=False, prop={"family": c.COND, "size": 17}); ax.set_xlim(-0.02, None); ax.set_ylim(-0.02, 0.66); c._fuente_ejes(ax); guardar(fig, 4)

# 5. Los que más crearon
crea = m.sort_values("crea", ascending=False).head(8).iloc[::-1]
assert list(crea.jugador.iloc[::-1][:2]) == ["Antoine Griezmann", "Lionel Andrés Messi Cuccittini"] and gr.goles == 0 and 3.2 < gr.crea < 3.4
color_linea = {"defensa": "#5F6B7A", "mediocampista": MORADO, "delantero": AZUL}
fig, ax = c._lienzo("LOS QUE CREAN", "El que más ocasiones creó\nno hizo ningún gol",
                    f"Ocasiones que nacieron de cada jugador, en goles esperados. Griezmann jugó de\nmediocampista y creó {num(gr.crea, 1)}, tanto como Messi. Entre los goleadores no aparece.", PIE, f"5/{TOTAL}", izquierda=0.30, derecha=0.93)
ax.barh(range(8), crea.xg_servido_a_otros, color=[color_linea[l] for l in crea.linea], height=0.62)
ax.barh(range(8), crea.xg_sin_pase, left=crea.xg_servido_a_otros, color=[color_linea[l] for l in crea.linea], height=0.62, alpha=0.45)
nombres = [CORTO.get(n, n) for n in crea.jugador]; print("Lámina 5:", nombres[::-1])
ax.set_yticks(range(8)); ax.set_yticklabels(nombres); ax.set_xlabel("goles esperados creados (pases en tono fuerte, remates propios en tono claro)", fontsize=15, family=c.COND, color="#3A3A3A")
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))); ax.grid(axis="y", visible=False); c._fuente_ejes(ax)
for e in ax.get_yticklabels(): e.set_fontsize(20)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=MORADO, label="Mediocampista"), Patch(color=AZUL, label="Delantero"), Patch(color="#5F6B7A", label="Defensa")], loc="lower right", frameon=False, prop={"family": c.COND, "size": 17})
guardar(fig, 5)

# 6. Enero de 2023: lo que ficharon cinco equipos que creaban poco
f = pd.read_csv(DATOS / "fichajes_enero_2023_premier.csv")
CINCO = ["Wolverhampton Wanderers", "Southampton", "AFC Bournemouth", "Nottingham Forest", "Chelsea"]
cinco = f[f.equipo.isin(CINCO)]; mundialistas = cinco[cinco.jugo_mundial == "si"]
print("Fichajes de los cinco:", len(cinco), "| del Mundial:", len(mundialistas), "|", list(mundialistas.jugador))
con_minutos = j[j.jugador.isin(["Enzo Fernandez", "João Félix Sequeira", "Keylor Navas Gamboa"]) & (j.minutos >= 270)]
otros = j[j.jugador.isin(["Mislav Oršić", "André Ayew Pelé", "Kamaldeen Sulemana", "Antoine Semenyo", "Matías Nicolás Viña Susperreguy", "Pablo Sarabia García"])]
assert len(cinco) == 32 and len(mundialistas) == 9 and len(con_minutos) == 3 and len(otros) == 6 and otros.minutos.max() < 200
enzo, felix = m.set_index("jugador").loc["Enzo Fernandez"], m.set_index("jugador").loc["João Félix Sequeira"]
p_enzo = int((m[m.linea == "mediocampista"].crea_90 > enzo.crea_90).sum()) + 1; p_felix = int((m[m.linea == "delantero"].crea_90 > felix.crea_90).sum()) + 1
print("Enzo:", round(enzo.crea_90, 2), p_enzo, "de 61 | João Félix:", round(felix.crea_90, 2), p_felix, "de 40")
assert p_enzo == 22 and p_felix == 29
fig = c.lamina_texto("ENERO DE 2023", "Lo que ficharon cinco equipos\nque creaban poco", [
    "Wolves, Southampton, Bournemouth, Nottingham Forest y\nChelsea estaban en la mitad baja de la Premier en ocasiones.",
    "En enero ficharon 32 jugadores. Nueve venían del Mundial.",
    "De esos nueve, seis habían jugado menos de 200 minutos en\nQatar. El torneo no podía decir casi nada de ellos.",
    f"De los otros tres, uno era arquero. En creación, Enzo Fernández\nfue {p_enzo}.º de 61 mediocampistas y João Félix {p_felix}.º de 40 delanteros.",
], "Fichajes: lista oficial de premierleague.com. Ocasiones por equipo antes del Mundial: FBref, con datos de Opta.\nCarlos Manuel Orrego Franco", f"6/{TOTAL}"); guardar(fig, 6)

# 7. Lo que el dato no alcanza a decir
fig = c.lamina_texto("SALVEDADES", "Lo que esto no dice", [
    "No dice que esos fichajes fueran malos. Dice que siete\npartidos de un Mundial no daban evidencia para escogerlos.",
    "«Crear» aquí es dar el último pase o rematar sin que nadie\nsirva. No cuenta el pase anterior ni la recuperación arriba.",
    "«Sin pase previo» incluye tiros libres y rebotes.\nNo siempre es una jugada individual.",
    "Los números son pequeños. Sirven para mostrar dos oficios,\ny no alcanzan para ordenar jugadores.",
], PIE, f"7/{TOTAL}"); guardar(fig, 7)

# 8. Cierre
fig = c.lamina_texto("CIERRE", "Lo que me llevo", [
    "El gol se ve en el marcador y la ocasión hay que calcularla.\nPor eso se ficha al que remata antes que al que crea.",
    "Un equipo que crea poco y ficha un goleador le compra\nun rematador a un problema de pases.",
    "El que crea suele estar en el mediocampo o en el lateral,\ny no sale en la tabla de goles.",
    "Con siete partidos nadie debería fichar a nadie. La misma\ncuenta con una liga entera sí empieza a servir.",
], "Código y datos: github.com/cmorregof/taller-cd-ml-2026-2\nCarlos Manuel Orrego Franco", f"8/{TOTAL}"); guardar(fig, 8)

from PIL import Image
paginas = [Image.open(p).convert("RGB") for p in sorted(SALIDA.glob("0[1-8].png"))]
paginas[0].save(Path("documentos/posts") / "carrusel_a_quien_fichar.pdf", save_all=True, append_images=paginas[1:], resolution=100)
print("PDF con", len(paginas), "páginas")
