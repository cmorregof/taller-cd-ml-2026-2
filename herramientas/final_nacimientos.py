"""Mundo 3 del proyecto final: Nacer en Colombia."""
from final_molde import del_enunciado

NACIMIENTOS = dict(
    **del_enunciado(3),
    archivo="p03_nacer_en_colombia",
    trae="Trae la lectura del dato, un primer vistazo, la partición y la línea base. El archivo lo bajas tú a mano de la página del DANE, como explica la celda de la descarga.",
    titulo="Nacer en Colombia",
    objetivo="Clasificar con registros administrativos grandes, excluir las variables que solo se conocen después del desenlace y llevar un modelo individual a una decisión por municipio.",
    enfoque="Machine Learning, clasificación con microdatos y priorización territorial.",
    fuente="Los microdatos los publica el DANE en su [catálogo de microdatos](https://microdatos.dane.gov.co/index.php/catalog/876) (catálogo 876 para 2023 y 878 para 2024). Lee el diccionario de datos del archivo de nacimientos y mira cómo vienen codificados el peso, la edad de la madre y el tiempo de gestación.",
    carga='''
# El DANE pide un reCAPTCHA antes de cada descarga, así que el ZIP no se puede bajar con un programa.
# Baja el ZIP con el navegador desde la página del catálogo y déjalo en la carpeta datos/dane/ del repositorio
# (en Colab, súbelo a taller-cd-ml-2026-2/datos/dane/). Esa carpeta no se sube a GitHub: está en .gitignore.
ANIO = 2023
nacimientos = descargar("nacimientos", anio=ANIO)
print("Filas:", len(nacimientos), "| columnas:", list(nacimientos.columns))
nacimientos.head(3)
''',
    vistazo_md="Cada fila es un nacimiento. El peso viene en rangos: los códigos 1 a 4 son menos de 2.500 gramos, que es bajo peso, y el 9 es sin información. La celda arma la respuesta, mira cómo cambia el bajo peso con algunas variables del embarazo y lo cuenta por departamento y por municipio de residencia de la madre. Se usa la residencia y no el lugar del parto, porque los partos de riesgo se remiten a los hospitales de las capitales, y el control prenatal se hace donde vive la madre. También comprueba con los datos por qué el tiempo de gestación no puede entrar al modelo. La curva de las consultas prenatales se dibuja solo para los nacimientos a término, porque un embarazo más corto tiene menos consultas, y entonces la curva completa mezclaría el control prenatal con la prematuridad.",
    vistazo='''
DEPARTAMENTOS = {5: "Antioquia", 8: "Atlántico", 11: "Bogotá", 13: "Bolívar", 15: "Boyacá", 17: "Caldas", 18: "Caquetá",
                 19: "Cauca", 20: "Cesar", 23: "Córdoba", 25: "Cundinamarca", 27: "Chocó", 41: "Huila", 44: "La Guajira",
                 47: "Magdalena", 50: "Meta", 52: "Nariño", 54: "Norte de Santander", 63: "Quindío", 66: "Risaralda",
                 68: "Santander", 70: "Sucre", 73: "Tolima", 76: "Valle del Cauca", 81: "Arauca", 85: "Casanare",
                 86: "Putumayo", 88: "San Andrés", 91: "Amazonas", 94: "Guainía", 95: "Guaviare", 97: "Vaupés", 99: "Vichada"}

print("Peso al nacer (código del DANE):")
print(nacimientos["PESO_NAC"].value_counts().sort_index().to_string())
nacimientos = nacimientos[nacimientos["PESO_NAC"] != 9].copy()       # decisión: sin información de peso, fuera
nacimientos["bajo_peso"] = nacimientos["PESO_NAC"].between(1, 4).astype(int)
print(f"\\nNacimientos con peso conocido: {len(nacimientos):,} | con bajo peso: {nacimientos['bajo_peso'].mean():.1%}".replace(",", "."))

# La trampa del tiempo de gestación: casi todo el bajo peso está en los prematuros.
print("\\nProporción de bajo peso según el tiempo de gestación (T_GES, código del DANE):")
print(nacimientos.groupby("T_GES")["bajo_peso"].agg(["size", "mean"]).round(3).to_string())

# Residencia de la madre. Las madres que viven en el exterior traen el código vacío y quedan fuera de este conteo.
residentes = nacimientos[nacimientos["CODPTORE"].isin(list(DEPARTAMENTOS))].copy()
print(f"\\nNacimientos con residencia de la madre en Colombia: {len(residentes)} de {len(nacimientos)}")
residentes["departamento"] = residentes["CODPTORE"].map(DEPARTAMENTOS)
residentes["municipio"] = (residentes["CODPTORE"] * 1000 + residentes["CODMUNRE"]).astype(int)
por_municipio = residentes.groupby("municipio").agg(nacimientos=("bajo_peso", "size"), bajo_peso=("bajo_peso", "mean"))
grandes = por_municipio[por_municipio["nacimientos"] >= 500]
print(f"Municipios de residencia: {len(por_municipio)} | con 500 nacimientos o más: {len(grandes)}")
print("Los diez de mayor proporción de bajo peso, entre los de 500 nacimientos o más:")
print(grandes.sort_values("bajo_peso", ascending=False).head(10).round(3).to_string())

fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 5))
residentes.groupby("departamento")["bajo_peso"].mean().sort_values().plot.barh(ax=izq)
izq.set(title="Bajo peso por departamento de residencia de la madre", xlabel="proporción", ylabel="")
a_termino = nacimientos[(nacimientos["T_GES"] == 4) & (nacimientos["NUMCONSUL"] <= 15)]    # T_GES 4: de 38 a 41 semanas
a_termino.groupby("NUMCONSUL")["bajo_peso"].mean().plot(ax=der, marker="o")
der.set(title="Bajo peso según las consultas prenatales (solo a término)", xlabel="consultas (NUMCONSUL)", ylabel="proporción")
plt.tight_layout(); plt.show()
''',
    base_md="Los nacimientos son muchos y no hay un orden en el tiempo que importe dentro de un año, así que la partición es al azar, 60, 20 y 20 por ciento, y conserva la proporción de bajo peso en cada parte. Las variables que se conocen al nacer, como el tiempo de gestación, la talla, el APGAR, el tipo de parto, el sitio del parto y quién lo atendió, quedan en la lista de prohibidas. Revisa el resto del diccionario con el mismo criterio: ¿se conoce antes del parto? Hay dos salvedades. Los gemelos son filas distintas de la misma madre y el registro no trae un identificador de la madre, así que pueden quedar en partes distintas. Y la decisión se aplicaría al año siguiente, así que una prueba más exigente es entrenar con 2023 y probar con 2024. Como el bajo peso es poco frecuente, la exactitud engaña: se reportan la sensibilidad, la especificidad y su promedio, la exactitud balanceada. Hay dos líneas base: «ningún nacimiento es de bajo peso» y «es de bajo peso si el parto es múltiple».",
    base='''
from sklearn.model_selection import train_test_split

PROHIBIDAS = ["PESO_NAC", "TALLA_NAC", "T_GES", "T_GES_AGRU_CIE", "APGAR1", "APGAR2", "TIPO_PARTO", "SIT_PARTO",
              "ATEN_PAR", "bajo_peso"]

entrenamiento, resto = train_test_split(nacimientos, test_size=0.4, stratify=nacimientos["bajo_peso"], random_state=2026)
validacion, prueba = train_test_split(resto, test_size=0.5, stratify=resto["bajo_peso"], random_state=2026)
partes = {"entrenamiento": entrenamiento, "validación": validacion, "prueba": prueba}
print({n: len(t) for n, t in partes.items()})

def medidas(real, dicho):
    real, dicho = np.asarray(real), np.asarray(dicho).astype(int)
    sens, espe = dicho[real == 1].mean() * 100, (1 - dicho[real == 0]).mean() * 100
    return {"sensibilidad": round(sens, 1), "especificidad": round(espe, 1), "exactitud balanceada": round((sens + espe) / 2, 1)}

filas = {}
for nombre, t in partes.items():
    filas[(nombre, "ninguno es de bajo peso")] = medidas(t["bajo_peso"], np.zeros(len(t)))
    filas[(nombre, "bajo peso si el parto es múltiple")] = medidas(t["bajo_peso"], t["MUL_PARTO"].between(2, 4))
display(pd.DataFrame(filas).T)
''',
)
