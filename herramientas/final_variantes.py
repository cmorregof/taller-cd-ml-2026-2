"""Mundo 8 del proyecto final: Variantes."""
from final_molde import del_enunciado

VARIANTES = dict(
    **del_enunciado(8),
    archivo="p08_variantes",
    titulo="Variantes",
    objetivo="Pronosticar qué clado dominará el mes siguiente a partir de proporciones que cambian en el tiempo, con conteos que dependen de quién mide, y separar la señal del esfuerzo de medición.",
    enfoque="Series de tiempo de proporciones, vigilancia epidemiológica.",
    fuente="Los conteos los prepara [Nextstrain](https://nextstrain.org) en su proyecto [forecasts-ncov](https://github.com/nextstrain/forecasts-ncov), a partir de las secuencias públicas de GenBank. Lee el [README de la carpeta ingest](https://github.com/nextstrain/forecasts-ncov/blob/main/ingest/README.md) y mira qué es un clado en la página de [clados de Nextstrain](https://nextstrain.org/blog/2022-04-29-SARS-CoV-2-clade-naming-2022).",
    carga='''
variantes = descargar("variantes")
variantes["date"] = pd.to_datetime(variantes["date"])
variantes["mes"] = variantes["date"].dt.to_period("M")
print("Filas:", len(variantes), "| columnas:", list(variantes.columns))
variantes.head(3)
''',
    vistazo_md="Cada fila dice cuántas secuencias de un clado se reportaron en un país en un día. Lo primero es ver cuánto se secuenció cada año, porque el esfuerzo de medición cambió mucho. Después se miran las proporciones de un país, mes a mes. Cambia `PAIS` para mirar otro. Colombia secuenció poco en los datos abiertos y deja de aparecer en 2023: por eso la gráfica deja en blanco los meses con menos de `MINIMO` secuencias. Prueba con USA o United Kingdom para ver una serie larga.",
    vistazo='''
PAIS = "Colombia"
MINIMO = 50          # meses con menos secuencias no dicen nada de las proporciones

print(f"Países: {variantes['location'].nunique()} | clados: {variantes['clade'].nunique()} | "
      f"del {variantes['date'].min():%Y-%m-%d} al {variantes['date'].max():%Y-%m-%d}")
print("\\nSecuencias por año:")
print(variantes.groupby(variantes["date"].dt.year)["sequences"].sum().to_string())
print("\\nLos diez países que más secuenciaron:")
print(variantes.groupby("location")["sequences"].sum().nlargest(10).to_string())

del_pais = variantes[variantes["location"] == PAIS]
mensual = del_pais.pivot_table(index="mes", columns="clade", values="sequences", aggfunc="sum", fill_value=0)
meses = pd.period_range(mensual.index.min(), mensual.index.max(), freq="M")
mensual = mensual.reindex(meses, fill_value=0)                 # los meses sin secuencias quedan en cero
proporcion = mensual.div(mensual.sum(axis=1), axis=0)
proporcion[mensual.sum(axis=1) < MINIMO] = np.nan                 # en blanco: muy pocas secuencias
principales = mensual.sum().nlargest(8).index
fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 4))
izq.bar(range(len(meses)), mensual.sum(axis=1), width=0.9)
izq.set_xticks(range(0, len(meses), 6), [str(m) for m in meses[::6]], rotation=45)
izq.set(title=f"{PAIS}: secuencias por mes", ylabel="secuencias")
apiladas = proporcion[principales].assign(otros=proporcion.drop(columns=principales).sum(axis=1))
abajo = np.zeros(len(meses))
for color, (clado, valores) in zip(plt.cm.tab10.colors, apiladas.items()):
    der.bar(range(len(meses)), valores.fillna(0), bottom=abajo, width=1, color=color, label=clado)
    abajo += valores.fillna(0).to_numpy()
der.set_xticks(range(0, len(meses), 6), [str(m) for m in meses[::6]], rotation=45)
der.set(title=f"{PAIS}: proporción de cada clado (en blanco: menos de {MINIMO} secuencias)", ylim=(0, 1))
der.legend(fontsize=7, ncol=3, loc="upper left")
plt.tight_layout(); plt.show()
''',
    base_md="La unidad de la línea base es un país en un mes. Se suman las secuencias del mes y el clado dominante es el que más secuencias tiene. Solo entran los meses con al menos `MINIMO` secuencias, porque con tres secuencias la proporción no dice nada. La partición sigue al calendario y cada pronóstico va al periodo del mes que pronostica: entrenamiento hasta 2021, validación en 2022 y prueba de 2023 en adelante. Los dos últimos meses del archivo se descartan, porque las secuencias llegan con retraso y esos meses están incompletos. Aun así, la línea base supone que al cierre de cada mes ya se conoce su conteo completo, y eso es optimista. La métrica es la exactitud: en qué fracción de los países y meses se acierta el clado dominante. Hay dos líneas base: «el dominante del mes siguiente es el de este mes» en cada país, y «el dominante del mes siguiente es el clado que este mes domina en más países», igual para todos. Se cuenta por países y no por secuencias sumadas, porque si se suman, Estados Unidos decide casi solo cuál es el dominante mundial. La prueba la dominan pocos países, y la tabla final muestra cuántos pares aporta cada uno.",
    base='''
MINIMO = 50         # el mismo umbral del vistazo
RETRASO = 2         # meses finales que se descartan por incompletos
ultimo_mes = variantes["mes"].max()
completos = variantes[variantes["mes"] <= ultimo_mes - RETRASO]

por_mes = completos.groupby(["location", "mes", "clade"])["sequences"].sum().reset_index()
total = por_mes.groupby(["location", "mes"])["sequences"].sum().rename("total")
# Empates: gana el clado de nombre menor, para que el resultado no dependa del orden.
dominante = (por_mes.sort_values(["sequences", "clade"], ascending=[False, True], kind="stable")
             .drop_duplicates(["location", "mes"])
             .set_index(["location", "mes"])["clade"].rename("dominante"))
paises = pd.concat([dominante, total], axis=1).reset_index().sort_values(["location", "mes"])
paises = paises[paises["total"] >= MINIMO]

# El dominante «mundial»: el clado que domina en más países ese mes (empates: el de nombre menor).
votos = paises.groupby(["mes", "dominante"]).size().rename("paises").reset_index()
dominante_mundial = (votos.sort_values(["paises", "dominante"], ascending=[False, True], kind="stable")
                     .drop_duplicates("mes").set_index("mes")["dominante"])

# Cada fila queda emparejada con el mes siguiente del mismo país, si ese mes también tiene datos suficientes.
siguiente = paises.assign(mes=paises["mes"] - 1)[["location", "mes", "dominante"]].rename(columns={"dominante": "real"})
pares = paises.merge(siguiente, on=["location", "mes"])
pares["mes_objetivo"] = pares["mes"] + 1
pares["mundial"] = pares["mes"].map(dominante_mundial)

def periodo(mes):
    return "entrenamiento" if mes.year <= 2021 else ("validación" if mes.year == 2022 else "prueba")

pares["periodo"] = pares["mes_objetivo"].map(periodo)
resumen = pares.groupby("periodo").apply(lambda t: pd.Series({
    "pares país-mes": len(t), "países": t["location"].nunique(),
    "exactitud, igual que este mes": round((t["dominante"] == t["real"]).mean() * 100, 1),
    "exactitud, el dominante mundial": round((t["mundial"] == t["real"]).mean() * 100, 1)}), include_groups=False)
display(resumen.loc[["entrenamiento", "validación", "prueba"]].astype({"pares país-mes": int, "países": int}))
print("Pares de prueba por país:")
print(pares[pares["periodo"] == "prueba"]["location"].value_counts().to_string())
''',
)
