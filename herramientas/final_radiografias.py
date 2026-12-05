"""Mundo 5 del proyecto final: Radiografías."""
from final_molde import del_enunciado

RADIOGRAFIAS = dict(
    **del_enunciado(5),
    archivo="p05_radiografias",
    titulo="Radiografías",
    objetivo="Clasificar imágenes médicas con variables de una red preentrenada, con una partición por paciente y una pregunta franca sobre si el modelo sirve fuera del hospital de origen.",
    enfoque="Machine Learning, clasificación de imágenes con una red como extractor de variables.",
    fuente="Las placas las publican Kermany y colaboradores en [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2), junto con el [artículo de Cell](https://doi.org/10.1016/j.cell.2018.02.010) que las acompaña. Lee la descripción del conjunto y la sección del artículo que cuenta de dónde salieron las placas y quién las etiquetó.",
    carga='''
radiografias = descargar("radiografias")
print("Filas:", len(radiografias), "| columnas:", list(radiografias.columns))
radiografias.head(3)
''',
    vistazo_md="Cada fila es una placa y las imágenes quedaron en `datos/cache/radiografias/`, reducidas a 256 píxeles en su lado corto. Primero se cuentan las placas por clase y por paciente, y se revisa si algún paciente aparece en las dos particiones de los autores. Ahí hay una ambigüedad. En neumonía, el nombre `person<n>` se repite entre las placas de bacteria y las de virus, y el nombre no dice si es el mismo niño. Si lo fuera, la mitad de los niños con neumonía tendría las dos. Si cada tipo numera aparte, los autores no repitieron pacientes entre `train` y `test`. El cuaderno usa la lectura prudente, que trata a `person<n>` como un solo niño. Decide tú cuál usar y justifícalo. Después se miran unas placas. Al final, la función `rasgos_radiografias` convierte cada placa en 512 números con la red ResNet18 preentrenada. Esos números ya vienen calculados en `datos/rasgos/`, así que la celda tarda segundos. Si el archivo no está, la función los calcula, y eso toma varios minutos sin GPU.",
    vistazo='''
from PIL import Image
from taller.clase05_imagenes import imagenes
from taller.final_rasgos import rasgos_radiografias

print("Placas por partición de los autores y tipo:")
display(radiografias.groupby(["particion_original", "tipo"]).size().unstack(fill_value=0))

placas = radiografias.groupby("paciente").size()
print(f"Pacientes: {len(placas)} | con más de una placa: {(placas > 1).sum()} | máximo de placas de un paciente: {placas.max()}")
def en_ambas(llave):
    return set(llave[radiografias["particion_original"] == "train"]) & set(llave[radiografias["particion_original"] == "test"])

# El nombre del archivo no dice si person1 con bacteria y person1 con virus son el mismo niño.
neumonia = radiografias[radiografias["clase"] == "PNEUMONIA"]
mezcla = neumonia[neumonia["particion_original"] == "train"].groupby("paciente")["tipo"].nunique()
print(f"En train, identificadores person<n> con placas de bacteria y de virus: {(mezcla > 1).sum()} de {len(mezcla)}")
print(f"Pacientes en train y en test, si person<n> es un niño: {len(en_ambas(radiografias['paciente']))}")
print(f"Pacientes en train y en test, si cada tipo numera aparte: {len(en_ambas(radiografias['paciente'] + '_' + radiografias['tipo']))}")

carpeta = imagenes("radiografias", radiografias["archivo"])
muestra = pd.concat([radiografias[radiografias["tipo"] == t].sample(2, random_state=1) for t in ["normal", "bacteria", "virus"]])
fig, ejes = plt.subplots(1, 6, figsize=(16, 3))
for eje, (_, fila) in zip(ejes, muestra.iterrows()):
    eje.imshow(Image.open(carpeta / fila["archivo"]), cmap="gray")
    eje.set_title(f"{fila['tipo']}\\n{fila['paciente']}", fontsize=8); eje.axis("off")
plt.tight_layout(); plt.show()

X = rasgos_radiografias(radiografias)
print("Matriz de variables:", X.shape)
''',
    base_md="La prueba es la partición `test` de los autores, que se mira una sola vez al final. La validación sale del `train` de los autores: el 20 por ciento de los pacientes, con todas sus placas. Si un paciente aparece en las dos particiones de los autores, la celda lo avisa y lo saca del entrenamiento. La respuesta es neumonía (1) o normal (0). Se reportan la exactitud, la sensibilidad, la especificidad y su promedio, la exactitud balanceada, porque las clases no están equilibradas y la proporción cambia entre `train` y `test`. Hay dos líneas base que no usan la red: decir siempre la clase más frecuente y una regla con el brillo medio de la placa, con el umbral de mejor exactitud balanceada en entrenamiento.",
    base='''
from sklearn.model_selection import GroupShuffleSplit

radiografias["neumonia"] = (radiografias["clase"] == "PNEUMONIA").astype(int)
radiografias["brillo"] = [np.asarray(Image.open(carpeta / a).convert("L"), dtype=np.float32).mean() for a in radiografias["archivo"]]

prueba = radiografias[radiografias["particion_original"] == "test"]
autores_train = radiografias[(radiografias["particion_original"] == "train") & ~radiografias["paciente"].isin(prueba["paciente"])]
print("Placas de train sacadas por tener al paciente también en test:",
      ((radiografias["particion_original"] == "train") & radiografias["paciente"].isin(prueba["paciente"])).sum())
i_ent, i_val = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
                    .split(autores_train, groups=autores_train["paciente"]))
partes = {"entrenamiento": autores_train.iloc[i_ent], "validación": autores_train.iloc[i_val], "prueba": prueba}
assert not set(partes["entrenamiento"]["paciente"]) & set(partes["validación"]["paciente"]), "un paciente quedó en dos partes"
print({n: len(t) for n, t in partes.items()})
indices = {n: t.index.to_numpy() for n, t in partes.items()}     # filas de X que van a cada parte

def medidas(real, dicho):
    real, dicho = np.asarray(real), np.asarray(dicho).astype(int)
    sens, espe = dicho[real == 1].mean() * 100, (1 - dicho[real == 0]).mean() * 100
    return {"exactitud": round((real == dicho).mean() * 100, 1), "sensibilidad": round(sens, 1),
            "especificidad": round(espe, 1), "exactitud balanceada": round((sens + espe) / 2, 1)}

ent = partes["entrenamiento"]
mayoritaria = int(ent["neumonia"].mean() >= 0.5)
umbrales = np.quantile(ent["brillo"], np.linspace(0.05, 0.95, 37))
opciones = [(medidas(ent["neumonia"], s * ent["brillo"] > s * u)["exactitud balanceada"], u, s) for u in umbrales for s in (1, -1)]
_, umbral, signo = max(opciones)
print(f"Regla del brillo: neumonía si el brillo medio es {'mayor' if signo == 1 else 'menor'} que {umbral:.1f} (de 0 a 255)")

filas = {}
for nombre, t in partes.items():
    filas[(nombre, "siempre la mayoritaria")] = medidas(t["neumonia"], np.full(len(t), mayoritaria))
    filas[(nombre, "regla del brillo")] = medidas(t["neumonia"], signo * t["brillo"] > signo * umbral)
display(pd.DataFrame(filas).T)
''',
)
