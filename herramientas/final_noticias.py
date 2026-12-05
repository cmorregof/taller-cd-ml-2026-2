"""Mundo 6 del proyecto final: Noticias falsas."""

NOTICIAS = dict(
    archivo="p06_noticias_falsas",
    titulo="Noticias falsas",
    objetivo="Clasificar texto con una partición que no deje pasar la respuesta por una columna vecina, y convertir una probabilidad en una regla de tres salidas.",
    enfoque="Machine Learning, clasificación de texto.",
    fuente="El corpus lo publican Posadas-Durán y colaboradores en [GitHub](https://github.com/jpposadas/FakeNewsCorpusSpanish). Lee el README del repositorio y abre uno de los archivos de Excel.",
    encargo="Un medio regional recibe cada día decenas de noticias que circulan en redes. La jefa de verificación tiene dos personas y quiere una regla para decidir qué se bloquea, qué se etiqueta y qué se le manda a un verificador.",
    predecir="¿Verdadera o falsa?",
    explicar="¿El modelo aprende el estilo o aprende el tema?",
    decidir="¿Bloqueas, etiquetas o mandas a un verificador?",
    trampas=[
        "El medio y el enlace delatan la respuesta, porque casi todos los medios publican noticias de una sola clase. Las columnas `source` y `link` no pueden entrar al modelo.",
        "El archivo de prueba escribe la etiqueta y los temas de otra manera que los otros dos. La celda 2.2 lo muestra y lo corrige.",
        "El archivo de prueba es de otra época y trae temas que no están en el de entrenamiento, como el covid-19. Mide el acierto por tema antes de creerle al promedio.",
        "El corpus ya reemplazó los números por `*NUMBER*` y las direcciones por `*URL*`. No es un error de descarga.",
    ],
    carga='''
noticias = descargar("noticias_falsas")
print("Filas:", len(noticias), "| columnas:", list(noticias.columns))
noticias.head(3)
''',
    vistazo_md="La tabla junta los tres archivos del corpus y la columna `particion` dice de cuál salió cada noticia. Antes de contar nada hay que mirar cómo viene escrita la etiqueta.",
    vistazo='''
print("La etiqueta, tal como viene en cada archivo:")
display(noticias.groupby(["particion", "category"]).size().unstack(fill_value=0))

# Decisión de limpieza: «Fake» y «False» son la misma clase. Queda una columna 0/1.
noticias["falsa"] = noticias["category"].isin(["Fake", "False"]).astype(int)

print("Temas de cada archivo:")
for particion, temas in noticias.groupby("particion")["topic"].unique().items():
    print(f"  {particion}: {sorted(temas)}")

# La trampa del medio: ¿cuántos medios publican noticias de una sola clase?
clases_por_medio = noticias.groupby("source")["falsa"].nunique()
print(f"\\nMedios distintos: {len(clases_por_medio)} | con noticias de una sola clase: {(clases_por_medio == 1).sum()}")

noticias["caracteres"] = noticias["text"].str.len()
fig, (izq, der) = plt.subplots(1, 2, figsize=(13, 3.6))
for clase, nombre in [(0, "verdaderas"), (1, "falsas")]:
    izq.hist(np.log10(noticias.loc[noticias["falsa"] == clase, "caracteres"]), bins=40, alpha=0.6, label=nombre)
izq.set(title="Largo del texto", xlabel="log10 de los caracteres", ylabel="noticias"); izq.legend()
noticias.groupby(["particion", "falsa"]).size().unstack().rename(columns={0: "verdaderas", 1: "falsas"}).plot.bar(ax=der, rot=0)
der.set(title="Noticias por archivo y clase", xlabel="")
plt.tight_layout(); plt.show()
''',
    base_md="La partición es la del corpus: se entrena con `entrenamiento`, se escoge con `desarrollo` y `prueba` se mira una sola vez. La métrica de arranque es la exactitud, porque las clases están equilibradas. La línea base no lee el contenido: decide solo con el largo del texto, con el umbral que mejor separa en entrenamiento.",
    base='''
entrenamiento = noticias[noticias["particion"] == "entrenamiento"]
desarrollo = noticias[noticias["particion"] == "desarrollo"]
prueba = noticias[noticias["particion"] == "prueba"]

def exactitud(real, dicho):
    return float((np.asarray(real) == np.asarray(dicho)).mean() * 100)

# Línea base 1: decir siempre la clase más frecuente del entrenamiento.
mayoritaria = int(entrenamiento["falsa"].mean() >= 0.5)

# Línea base 2: una regla con el largo del texto. El umbral se escoge en entrenamiento.
umbrales = np.quantile(entrenamiento["caracteres"], np.linspace(0.05, 0.95, 19))
aciertos = [exactitud(entrenamiento["falsa"], entrenamiento["caracteres"] < u) for u in umbrales]
umbral = umbrales[int(np.argmax(aciertos))]

base = pd.DataFrame({
    "siempre la clase mayoritaria": {n: exactitud(t["falsa"], np.full(len(t), mayoritaria)) for n, t in
                                     [("entrenamiento", entrenamiento), ("desarrollo", desarrollo), ("prueba", prueba)]},
    "falsa si el texto es corto": {n: exactitud(t["falsa"], t["caracteres"] < umbral) for n, t in
                                   [("entrenamiento", entrenamiento), ("desarrollo", desarrollo), ("prueba", prueba)]},
}).round(1)
print(f"Umbral del largo: {umbral:.0f} caracteres")
display(base)
''',
)
