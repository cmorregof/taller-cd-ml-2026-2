"""Mundo 9 del proyecto final: Ajedrez."""
from final_molde import del_enunciado

AJEDREZ = dict(
    **del_enunciado(9),
    archivo="p09_ajedrez",
    titulo="Ajedrez",
    objetivo="Medir cuánto de un resultado está decidido antes de empezar, con una partición que no deje que el modelo reconozca a los jugadores.",
    enfoque="Machine Learning, clasificación con datos de secuencias y de jugadores repetidos.",
    fuente="Las partidas las publica [Lichess](https://database.lichess.org) cada mes, con licencia CC0. Lee la página de la base de datos, en especial lo que dice del formato PGN y de qué meses traen el reloj de cada jugada.",
    carga='''
ajedrez = descargar("ajedrez")
print("Filas:", len(ajedrez), "| columnas:", list(ajedrez.columns))
ajedrez.head(3)
''',
    vistazo_md="Cada fila es una partida. `primeras` trae las diez primeras jugadas (cinco de cada bando) y `jugadas` cuenta cuántas tuvo la partida. Antes de modelar hay que ver cómo se reparten los resultados, los ritmos de juego y la diferencia de Elo, y comprobar con los datos por qué el cambio de Elo está prohibido. Tampoco pueden entrar `jugadas` ni `terminacion`, que se conocen al terminar la partida: las tablas, por ejemplo, duran mucho más que el resto. Y en las partidas de menos de diez jugadas, `primeras` trae la partida entera. Una nota: Lichess llama Elo a la columna, pero su puntuación es Glicko-2, y por eso las cuentas nuevas cambian mucho en pocas partidas.",
    vistazo='''
print("Resultados:")
print(ajedrez["resultado"].value_counts().to_string())
print("\\nRitmo de juego (evento):")
print(ajedrez["evento"].str.replace(r" https://\\S+", "", regex=True).value_counts().head(8).to_string())
print("\\nLos controles de tiempo más comunes (segundos iniciales + incremento):")
print(ajedrez["control"].value_counts().head(8).to_string())
print("\\nCómo terminan:")
print(ajedrez["terminacion"].value_counts().to_string())

# La trampa del cambio de Elo: su signo coincide casi siempre con el resultado.
decisivas = ajedrez[ajedrez["resultado"] != "1/2-1/2"]
coincide = ((decisivas["cambio_elo_blancas"] > 0) == (decisivas["resultado"] == "1-0"))[decisivas["cambio_elo_blancas"].notna()]
print(f"\\nPartidas decisivas en que el signo del cambio de Elo de las blancas delata al ganador: {coincide.mean():.1%}")

jugadores = pd.concat([ajedrez["blancas"], ajedrez["negras"]]).value_counts()
print("Jugadas promedio por resultado (se conocen solo al final):", ajedrez.groupby("resultado")["jugadas"].mean().round(0).to_dict())
print(f"Partidas de menos de 10 jugadas, en las que «primeras» es la partida entera: {(ajedrez['jugadas'] < 10).sum()}")
print(f"Jugadores distintos: {len(jugadores)} | partidas del jugador más activo: {jugadores.iloc[0]}")

ajedrez["dif_elo"] = ajedrez["elo_blancas"] - ajedrez["elo_negras"]
tramos = pd.cut(ajedrez["dif_elo"], bins=[-2000, -400, -200, -100, -50, 0, 50, 100, 200, 400, 2000])
gana_blancas = (ajedrez["resultado"] == "1-0").groupby(tramos, observed=True).mean()
fig, (izq, der) = plt.subplots(1, 2, figsize=(13, 3.8))
izq.hist(pd.concat([ajedrez["elo_blancas"], ajedrez["elo_negras"]]).dropna(), bins=60)
izq.set(title="Elo de los jugadores", xlabel="Elo", ylabel="apariciones")
gana_blancas.plot.bar(ax=der, rot=45)
der.set(title="Fracción de partidas que ganan las blancas", xlabel="Elo de blancas menos Elo de negras", ylim=(0, 1))
plt.tight_layout(); plt.show()
''',
    base_md="La partición sigue al calendario, como se usaría en la plataforma: entrenamiento con las partidas que empezaron hasta el 20 de enero, validación del 21 al 25 y prueba del 26 en adelante. Partir por fechas no separa a los jugadores, y la celda mide cuántas partidas de prueba tienen a alguien que ya jugó en entrenamiento. Como casi todas las partidas de prueba tienen a un jugador visto, la tabla también reporta la subprueba de partidas con los dos jugadores nuevos. Reporta tu modelo en las dos, o cambia la partición y justifícalo. La métrica es la exactitud al decir quién gana. Para la decisión de emparejar importan además probabilidades bien calibradas, así que considera también la pérdida logarítmica. Las tablas se cuentan como error, así que también se reporta la exactitud solo entre las partidas decisivas. Hay dos líneas base: «siempre ganan las blancas» y «gana el de mayor Elo».",
    base='''
fecha = pd.to_datetime(ajedrez["fecha"])
ajedrez["periodo"] = np.where(fecha <= "2013-01-20", "entrenamiento", np.where(fecha <= "2013-01-25", "validación", "prueba"))
partes = {p: ajedrez[ajedrez["periodo"] == p] for p in ["entrenamiento", "validación", "prueba"]}

vistos = set(partes["entrenamiento"]["blancas"]) | set(partes["entrenamiento"]["negras"])
prueba = partes["prueba"]
repetidos = prueba["blancas"].isin(vistos) | prueba["negras"].isin(vistos)
print(f"Partidas de prueba con al menos un jugador que ya aparece en entrenamiento: {repetidos.mean():.1%}")

def exactitud(t, dicho):
    real = t["resultado"]
    decisiva = real != "1/2-1/2"
    return {"todas": round((dicho == real).mean() * 100, 1), "solo decisivas": round((dicho == real)[decisiva].mean() * 100, 1)}

nuevos = ~prueba["blancas"].isin(vistos) & ~prueba["negras"].isin(vistos)
partes["prueba, solo jugadores nuevos"] = prueba[nuevos]

filas = {}
for nombre, t in partes.items():
    mayor_elo = np.where(t["elo_negras"] > t["elo_blancas"], "0-1", "1-0")     # empate de Elo o sin Elo: blancas
    for regla, dicho in [("siempre blancas", np.full(len(t), "1-0")), ("gana el de mayor Elo", mayor_elo)]:
        for alcance, valor in exactitud(t, dicho).items():
            filas.setdefault(nombre, {})[f"{regla}, {alcance}"] = valor
    filas[nombre]["partidas"] = len(t)
display(pd.DataFrame(filas).T.astype({"partidas": int}))
''',
)
