"""Mundo 8 del proyecto final: Variantes."""
from final_molde import del_enunciado

VARIANTES = dict(
    **del_enunciado(8),
    archivo="p08_variantes",
    titulo="Variantes",
    objetivo="Pronosticar una proporción que cambia en el tiempo con conteos que dependen de quién mide, y separar la señal del esfuerzo de medición.",
    enfoque="Series de tiempo de proporciones, vigilancia epidemiológica.",
    fuente="Los conteos los prepara [Nextstrain](https://nextstrain.org) en su proyecto [forecasts-ncov](https://github.com/nextstrain/forecasts-ncov), a partir de las secuencias públicas de GenBank. Lee el [README de la carpeta ingest](https://github.com/nextstrain/forecasts-ncov/blob/main/ingest/README.md) y mira qué es un clado en la página de [clados de Nextstrain](https://nextstrain.org/blog/2022-04-29-SARS-CoV-2-clade-naming-2022).",
    carga='''
variantes = descargar("variantes")
variantes["date"] = pd.to_datetime(variantes["date"])
print("Filas:", len(variantes), "| columnas:", list(variantes.columns))
variantes.head(3)
''',
    vistazo_md="Cada fila dice cuántas secuencias de un clado se reportaron en un país en un día. Lo primero es ver cuánto se secuenció cada año, porque el esfuerzo de medición cambió mucho. Después se miran las proporciones de un país, mes a mes. Cambia `PAIS` para mirar otro.",
    vistazo='''
PAIS = "Colombia"

print(f"Países: {variantes['location'].nunique()} | clados: {variantes['clade'].nunique()} | "
      f"del {variantes['date'].min():%Y-%m-%d} al {variantes['date'].max():%Y-%m-%d}")
print("\\nSecuencias por año:")
print(variantes.groupby(variantes["date"].dt.year)["sequences"].sum().to_string())
print("\\nLos diez países que más secuenciaron:")
print(variantes.groupby("location")["sequences"].sum().nlargest(10).to_string())

variantes["mes"] = variantes["date"].dt.to_period("M")
del_pais = variantes[variantes["location"] == PAIS]
mensual = del_pais.pivot_table(index="mes", columns="clade", values="sequences", aggfunc="sum", fill_value=0)
meses = pd.period_range(mensual.index.min(), mensual.index.max(), freq="M")
mensual = mensual.reindex(meses, fill_value=0)                 # los meses sin secuencias quedan en cero
proporcion = mensual.div(mensual.sum(axis=1), axis=0).fillna(0)
principales = proporcion.max().nlargest(8).index
fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 4))
izq.bar(range(len(meses)), mensual.sum(axis=1), width=0.9)
izq.set_xticks(range(0, len(meses), 6), [str(m) for m in meses[::6]], rotation=45)
izq.set(title=f"{PAIS}: secuencias por mes", ylabel="secuencias")
apiladas = proporcion[principales].assign(otros=proporcion.drop(columns=principales).sum(axis=1))
der.stackplot(range(len(meses)), apiladas.T.to_numpy(), labels=apiladas.columns, colors=plt.cm.tab10.colors)
der.set_xticks(range(0, len(meses), 6), [str(m) for m in meses[::6]], rotation=45)
der.set(title=f"{PAIS}: proporción de cada clado (cero: mes sin secuencias)", ylim=(0, 1))
der.legend(fontsize=7, ncol=3, loc="upper left")
plt.tight_layout(); plt.show()
''',
    base_md="La unidad de la línea base es un país en un mes. Se suman las secuencias del mes y el clado dominante es el que más secuencias tiene. Solo entran los meses con al menos `MINIMO` secuencias, porque con tres secuencias la proporción no dice nada. La partición sigue al calendario y cada pronóstico va al periodo del mes que pronostica: entrenamiento hasta 2021, validación en 2022 y prueba de 2023 en adelante. La métrica es la exactitud: en qué fracción de los países y meses se acierta el clado dominante. Hay dos líneas base: «el dominante del mes siguiente es el de este mes» en cada país, y «el dominante del mes siguiente es el que este mes domina en el mundo», igual para todos los países.",
    base='''
MINIMO = 50

por_mes = variantes.groupby(["location", "mes", "clade"])["sequences"].sum().reset_index()
total = por_mes.groupby(["location", "mes"])["sequences"].sum().rename("total")
dominante = (por_mes.sort_values("sequences", ascending=False).drop_duplicates(["location", "mes"])
             .set_index(["location", "mes"])["clade"].rename("dominante"))
paises = pd.concat([dominante, total], axis=1).reset_index().sort_values(["location", "mes"])
paises = paises[paises["total"] >= MINIMO]

mundo = variantes.groupby(["mes", "clade"])["sequences"].sum().reset_index()
dominante_mundial = mundo.sort_values("sequences", ascending=False).drop_duplicates("mes").set_index("mes")["clade"]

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
''',
)
