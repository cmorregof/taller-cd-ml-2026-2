"""Versión en inglés del carrusel «¿A quién fichar si urge un gol?». Se genera desde laminas_qatar.py: no editar a mano las cifras.

Lee documentos/posts/qatar/jugadores.csv (lo deja herramientas/posts/qatar/ocasiones.py, con el modelo del cuaderno de la clase 4)
y documentos/posts/qatar/fichajes_enero_2023_premier.csv (lista oficial de premierleague.com, transcrita con su fuente por fila).
La portada (01) se arma con: python herramientas/posts/portada.py qatar_en

    python herramientas/posts/laminas_qatar_en.py     -> documentos/posts/qatar/en/02.png … 08.png y el PDF
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from taller import carrusel as c

DATOS = Path("documentos/posts/qatar"); SALIDA = DATOS / "en"; SALIDA.mkdir(exist_ok=True)
c.preparar_fuentes(); num = lambda v, d=0: f"{v:,.{d}f}"
ROJO, AZUL, GRIS, MORADO, TINTA = c.ROJO, c.AZUL, c.GRIS, c.MORADO, c.TINTA
PIE = "Source: StatsBomb Open Data, 2022 World Cup. Expected goals from the model built in the course notebook.\nCarlos Manuel Orrego Franco"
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
fig, ax = c._lienzo("WHERE A SHOT COMES FROM", "Almost three in four shots\nstart with a pass",
                    f"All {num(REMATES)} shots of the World Cup, penalties excluded. In {num(SERVIDOS)} of them\na teammate played the ball to the shooter. Only {REMATES - SERVIDOS} had no key pass.", PIE, f"2/{TOTAL}", izquierda=0.36, derecha=0.90)
ax.barh([1, 0], [SERVIDOS, REMATES - SERVIDOS], color=[AZUL, ROJO], height=0.55)
for y, v in ((1, SERVIDOS), (0, REMATES - SERVIDOS)):
    ax.text(v + 18, y, f"{num(v)}  ({v / REMATES * 100:.0f}%)", va="center", fontsize=24, family=c.SERIF, weight="bold", color=TINTA)
ax.set_yticks([1, 0]); ax.set_yticklabels(["After a\nkey pass", "No key pass"], fontsize=21); ax.set_xlim(0, 1400); ax.set_ylim(-0.6, 1.6)
ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False); c._fuente_ejes(ax)
for e in ax.get_yticklabels(): e.set_fontsize(21)
guardar(fig, 2)

# 3. Los que más ocasiones tuvieron, partidas en servidas y sin pase previo
top = j.sort_values("xg", ascending=False).head(8).iloc[::-1]
parte = (top.xg_sin_pase / top.xg).set_axis(top.jugador)
assert list(top.jugador.iloc[::-1][:4]) == ["Kylian Mbappé Lottin", "Olivier Giroud", "Lionel Andrés Messi Cuccittini", "Lautaro Javier Martínez"]
assert all(parte[n] < 0.12 for n in ("Kylian Mbappé Lottin", "Olivier Giroud", "Lautaro Javier Martínez", "Youssef En-Nesyri")) and 0.42 < parte["Lionel Andrés Messi Cuccittini"] < 0.46
fig, ax = c._lienzo("THE FINISHERS", "The players with the most chances\nwere handed nearly all of them",
                    "Each player's chances, in non-penalty expected goals. Mbappé, Giroud, Lautaro\nand En-Nesyri were served nine out of ten. Messi is the exception.", PIE, f"3/{TOTAL}", izquierda=0.30, derecha=0.93)
ax.barh(range(8), top.xg - top.xg_sin_pase, color=AZUL, height=0.62, label="After a key pass")
ax.barh(range(8), top.xg_sin_pase, left=top.xg - top.xg_sin_pase, color=ROJO, height=0.62, label="No key pass")
ax.set_yticks(range(8)); ax.set_yticklabels([CORTO[n] for n in top.jugador], fontsize=20); ax.set_xlabel("expected goals in the tournament", fontsize=18, family=c.COND, color="#3A3A3A")
ax.set_xlim(0, 4.6); ax.legend(loc="lower right", frameon=False, prop={"family": c.COND, "size": 18}); ax.grid(axis="y", visible=False); c._fuente_ejes(ax)
for e in ax.get_yticklabels(): e.set_fontsize(20)
import matplotlib.ticker as mt
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}"))
guardar(fig, 3)

# 4. El que remata y el que crea
m = j[j.minutos >= 270].copy()
conteo = m.linea.value_counts(); assert conteo["mediocampista"] == 61 and conteo["defensa"] == 100 and conteo["delantero"] == 40
mb, gr = m.set_index("jugador").loc["Kylian Mbappé Lottin"], m.set_index("jugador").loc["Antoine Griezmann"]
assert mb.xg_90 > 0.42 and mb.crea_90 < 0.17 and gr.crea_90 > 0.5 and gr.xg_90 < 0.1
fig, ax = c._lienzo("TWO JOBS", "The finisher and the creator\nare rarely the same player",
                    "Each dot is a player with 270 minutes or more. Further right, he shoots more.\nFurther up, he creates more, with a key pass or a shot nobody set up for him.", PIE, f"4/{TOTAL}")
for linea, color in (("defensa", GRIS), ("mediocampista", MORADO), ("delantero", AZUL)):
    f = m[m.linea == linea]; ax.scatter(f.xg_90, f.crea_90, s=70, color=color, alpha=0.6, lw=0, label={"defensa": "Defenders", "mediocampista": "Midfielders", "delantero": "Forwards"}[linea])
for nombre, dx, dy, ha in (("Kylian Mbappé Lottin", -10, 10, "right"), ("Antoine Griezmann", 10, 2, "left"), ("Lionel Andrés Messi Cuccittini", 10, 4, "left"),
                           ("Raphael Dias Belloli", 10, 4, "left"), ("Theo Bernard François Hernández", 2, 12, "center"), ("Olivier Giroud", -8, 10, "right")):
    f = m.set_index("jugador").loc[nombre]
    ax.scatter([f.xg_90], [f.crea_90], s=130, color=ROJO, zorder=3)
    ax.annotate(CORTO[nombre], (f.xg_90, f.crea_90), xytext=(dx, dy), textcoords="offset points", fontsize=18, family=c.SERIF, weight="bold", color=TINTA, ha=ha)
ax.set_xlabel("chances he shoots, per 90 minutes", fontsize=18, family=c.COND, color="#3A3A3A"); ax.set_ylabel("chances he creates, per 90 minutes", fontsize=18, family=c.COND, color="#3A3A3A")
import matplotlib.ticker as mt
for eje in (ax.xaxis, ax.yaxis): eje.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}"))
ax.legend(loc="upper right", frameon=False, prop={"family": c.COND, "size": 17}); ax.set_xlim(-0.02, None); ax.set_ylim(-0.02, 0.66); c._fuente_ejes(ax); guardar(fig, 4)

# 5. Los que más crearon
crea = m.sort_values("crea", ascending=False).head(8).iloc[::-1]
assert list(crea.jugador.iloc[::-1][:2]) == ["Antoine Griezmann", "Lionel Andrés Messi Cuccittini"] and gr.goles == 0 and 3.2 < gr.crea < 3.4
color_linea = {"defensa": "#5F6B7A", "mediocampista": MORADO, "delantero": AZUL}
fig, ax = c._lienzo("THE CREATORS", "The top chance creator\ndid not score a single goal",
                    f"Chances that started with each player, in expected goals. Griezmann played in\nmidfield and created {num(gr.crea, 1)}, as much as Messi. He is not on the scorers' list.", PIE, f"5/{TOTAL}", izquierda=0.30, derecha=0.93)
ax.barh(range(8), crea.xg_servido_a_otros, color=[color_linea[l] for l in crea.linea], height=0.62)
ax.barh(range(8), crea.xg_sin_pase, left=crea.xg_servido_a_otros, color=[color_linea[l] for l in crea.linea], height=0.62, alpha=0.45)
nombres = [CORTO.get(n, n) for n in crea.jugador]; print("Lámina 5:", nombres[::-1])
ax.set_yticks(range(8)); ax.set_yticklabels(nombres); ax.set_xlabel("expected goals created (key passes in solid color, own unassisted shots in light)", fontsize=15, family=c.COND, color="#3A3A3A")
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}")); ax.grid(axis="y", visible=False); c._fuente_ejes(ax)
for e in ax.get_yticklabels(): e.set_fontsize(20)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=MORADO, label="Midfielder"), Patch(color=AZUL, label="Forward"), Patch(color="#5F6B7A", label="Defender")], loc="lower right", frameon=False, prop={"family": c.COND, "size": 17})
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
fig = c.lamina_texto("JANUARY 2023", "What five low-creation\nteams signed", [
    "Wolves, Southampton, Bournemouth, Nottingham Forest and\nChelsea were in the Premier League's bottom half for chances.",
    "They signed 32 players in January. Nine had been at the World Cup.",
    "Six of the nine had played under 200 minutes in Qatar.\nThe tournament could say almost nothing about them.",
    f"Of the other three, one was a goalkeeper. Enzo Fernández ranked\n{p_enzo}nd of 61 midfielders for creation. João Félix, {p_felix}th of 40 forwards.",
], "Signings: official list at premierleague.com. Team chance creation before the World Cup: FBref, Opta data.\nCarlos Manuel Orrego Franco", f"6/{TOTAL}"); guardar(fig, 6)

# 7. Lo que el dato no alcanza a decir
fig = c.lamina_texto("CAVEATS", "What this does not say", [
    "It does not say those signings were bad. It says seven\nWorld Cup matches were not enough evidence to pick them.",
    "“Creating” here means the key pass or an unassisted shot.\nIt leaves out the pass before the pass and high ball recoveries.",
    "“No key pass” includes free kicks and rebounds.\nIt is not always an individual play.",
    "The numbers are small. They are enough to show two jobs,\nand too few to rank players.",
], PIE, f"7/{TOTAL}"); guardar(fig, 7)

# 8. Cierre
fig = c.lamina_texto("WRAP-UP", "What I take from this", [
    "A goal shows on the scoreboard and a chance has to be computed.\nThat is why finishers get signed before creators.",
    "A team that creates little and signs a scorer is buying\na finisher for a passing problem.",
    "The creator usually plays in midfield or at full-back,\nand does not show up in the scoring charts.",
    "Nobody should sign anybody on seven matches. The same\ncount over a full league season starts to be useful.",
], "Code and data: github.com/cmorregof/taller-cd-ml-2026-2\nCarlos Manuel Orrego Franco", f"8/{TOTAL}"); guardar(fig, 8)

from PIL import Image
paginas = [Image.open(p).convert("RGB") for p in sorted(SALIDA.glob("0[1-8].png"))]
paginas[0].save(Path("documentos/posts") / "carousel_who_to_sign.pdf", save_all=True, append_images=paginas[1:], resolution=100)
print("PDF con", len(paginas), "páginas")
