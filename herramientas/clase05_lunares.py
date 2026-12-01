"""Celdas de la demostración de la clase 5: Lunares (HAM10000)."""
from molde import ARRANQUE

LUNARES = [
("md", r'''
# Clase 5 · Lunares

**Taller en Ciencia de Datos y Aprendizaje Automático** · Especialización en Estadística · UNAL Manizales · 2026-II
Profesor: Carlos Manuel Orrego Franco

Este cuaderno lo resuelvo yo en vivo durante la primera mitad de la clase. Ustedes lo siguen, lo corren y me interrumpen. En la segunda mitad cada uno resuelve el gemelo, *La roya*, con la misma técnica y otras fotos.

| Ficha | |
|---|---|
| **Objetivo pedagógico** | Clasificar imágenes con una red preentrenada usada como extractor fijo de características, comparar un catálogo de clasificadores contra una línea base seria y medir con números dos maneras de inflar el resultado: dejar fotos de la misma lesión a lados distintos de la partición, y dejar que el modelo reconozca la clínica de origen en vez de la lesión. |
| **Enfoque** | Machine Learning. |
| **Resultados de aprendizaje** | 1 (formular el problema y la métrica), 2 (seleccionar y preparar datos), 4 (implementar y evaluar un modelo), 5 (comunicar a quien no es técnico) y 6 (reflexión ética, técnica y operativa). |
| **Uso de IA** | Pueden pedirle a Claude que explique una celda, que escriba una gráfica o que proponga otro clasificador. Deben poder explicar sin ayuda qué es una característica extraída por una red preentrenada, por qué se parte por lesión y no por imagen, cuánto cambió el resultado al partir mal, qué es un atajo y qué significan la sensibilidad y la especificidad que reportan. |
| **Entregable** | Este cuaderno corrido de principio a fin en su portafolio, con las predicciones escritas, la decisión en tres frases y la tabla de la variante llenas. |
'''),
("md", r'''
> **Antes de empezar: conozcan la fuente.** La tabla y las fotos de hoy salen de [HAM10000 en Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). Los autores describen cómo las reunieron en [su artículo de *Scientific Data*](https://doi.org/10.1038/sdata.2018.161). Abran los dos enlaces y explórenlos cinco minutos antes de correr nada. Respondan mirando la fuente:
>
> - ¿Quién publica el conjunto y en qué año lo depositó?
> - ¿Qué es una fila del archivo de metadatos: una persona, una lesión o una imagen?
> - ¿Qué licencia tiene y qué uso prohíbe?
'''),
("code", ARRANQUE),
("md", r'''
La celda siguiente tiene el único parámetro del cuaderno. Déjenlo como está. Al final de la clase lo cambian y comparan.
'''),
("code", r'''
SENSIBILIDAD = 0.90     # de cada 100 melanomas, cuántos exigimos que el filtro remita al dermatólogo
SEMILLA = 0             # fija los sorteos para que todos veamos los mismos números

import time
from taller.clase05_imagenes import imagenes, rasgos_guardados, guardar_rasgos
'''),
("md", r'''
## 1. Formulación

Imagínense un programa de teledermatología. En los puestos de salud alguien le toma una foto a un lunar con un dermatoscopio, que es una lupa con luz polarizada, y la foto viaja a la ciudad. Allá hay pocos dermatólogos y la fila es larga. El programa quiere un filtro que ordene la fila, de modo que los lunares sospechosos de melanoma se vean primero.

El programa necesita tres respuestas:

1. **Predecir.** Dada la foto de una lesión, ¿qué tan probable es que sea un melanoma?
2. **Explicar.** ¿En qué se apoya el modelo: en la lesión, o en algo que acompaña a la foto, como la cámara o el consultorio donde se tomó?
3. **Decidir.** ¿A partir de qué puntaje se remite la lesión al dermatólogo, si exigimos que el filtro deje pasar como máximo 10 de cada 100 melanomas?

**El dato.** HAM10000 reúne 10.015 imágenes dermatoscópicas de lesiones pigmentadas, recogidas durante veinte años en la Universidad Médica de Viena y en un consultorio de Queensland, Australia. Lo publicaron Tschandl, Rosendahl y Kittler en 2018 con licencia CC BY-NC 4.0. Cada imagen trae un diagnóstico y, lo que hoy nos importa más, el identificador de la lesión fotografiada.

**La métrica.** Llamo positivo al melanoma. El modelo le da a cada foto un puntaje $s(x)$ y se remite cuando $s(x)\ge\tau$. Con un umbral $\tau$ fijo se cuentan los verdaderos positivos (VP), los falsos negativos (FN), los verdaderos negativos (VN) y los falsos positivos (FP), y se definen

$$\text{sensibilidad}=\frac{VP}{VP+FN},\qquad \text{especificidad}=\frac{VN}{VN+FP}.$$

La sensibilidad cuenta los melanomas que el filtro atrapa. La especificidad cuenta los lunares benignos que deja tranquilos. Para comparar modelos sin casarnos todavía con un umbral usamos el área bajo la curva ROC, que tiene una lectura directa: es la probabilidad de que un melanoma tomado al azar reciba un puntaje mayor que una lesión que no es melanoma, tomada también al azar,

$$\text{AUC}=P\bigl(s(X^+)>s(X^-)\bigr).$$

Un AUC de 0,5 es tirar una moneda y un AUC de 1 es ordenar perfecto.

### Predicción escrita

Escriban su apuesta antes de ver un solo dato. Después la comparamos con lo que salga.

- Si a un modelo solo le digo la **edad** del paciente, sin foto, ¿qué AUC alcanza? **Mi apuesta:**
- ¿Qué AUC alcanza un modelo que sí ve la foto, a través de una red que nunca vio un lunar? **Mi apuesta:**
- Hay lesiones con dos o tres fotos. Si parto al azar por imagen, sin fijarme en eso, ¿el AUC sube, baja o queda igual? ¿Cuánto? **Mi apuesta:**
- Si a un modelo solo le digo de **qué clínica** viene la foto, sin foto y sin paciente, ¿qué AUC alcanza? **Mi apuesta:**
'''),
("md", r'''
## 2. Datos

Una línea trae el dato completo: la tabla, con una fila por imagen, y las 10.015 fotos. Las fotos viajan reducidas a 256 píxeles de lado, así que ocupan unos 200 MB. La primera vez la celda tarda entre cinco y diez minutos. Después queda guardada.
'''),
("code", r'''
tabla = descargar("ham10000")
print(len(tabla), "imágenes |", tabla["lesion_id"].nunique(), "lesiones")
tabla.head()
'''),
("md", r'''
### 2.1 Qué dice cada columna

Los nombres son los del archivo original. El significado de los códigos sale del artículo de los autores (Tschandl, Rosendahl y Kittler, *Scientific Data* 5, 180161, 2018).

| Columna | Qué es |
|---|---|
| `lesion_id` | Identificador de la lesión. Varias imágenes pueden compartirlo |
| `image_id` | Identificador de la imagen |
| `dx` | Diagnóstico: `nv` nevus melanocítico (el lunar común), `mel` melanoma, `bkl` queratosis benignas, `bcc` carcinoma basocelular, `akiec` queratosis actínica y carcinoma intraepitelial, `vasc` lesiones vasculares, `df` dermatofibroma |
| `dx_type` | Cómo se confirmó el diagnóstico: `histo` histopatología (se extirpó y se miró al microscopio), `follow_up` seguimiento en el tiempo, `consensus` acuerdo de expertos, `confocal` microscopía confocal |
| `age`, `sex`, `localization` | Edad, sexo y sitio del cuerpo |
| `dataset` | De dónde viene la imagen: `rosendahl` es el consultorio de Queensland; `vidir_modern`, `vidir_molemax` y `vienna_dias` son tres épocas y equipos del grupo de Viena |
| `archivo` | La agregué yo: el nombre del archivo de cada foto |
'''),
("code", r'''
print("Imágenes por diagnóstico:")
print(tabla["dx"].value_counts().to_string())
print("\nDiagnóstico según cómo se confirmó:")
display(pd.crosstab(tabla["dx_type"], tabla["dx"]))
print("Diagnóstico según el origen de la imagen:")
display(pd.crosstab(tabla["dataset"], tabla["dx"]))
'''),
("md", r'''
Estas dos tablas cruzadas traen una trampa que conviene ver antes de entrenar nada.

Miren la fila `vidir_molemax`. Tiene 3.720 nevus y 24 melanomas. Casi todos esos nevus se confirmaron por seguimiento: son lunares que alguien vigiló en el tiempo y que nunca dieron motivo para extirparlos. Un modelo que reconozca el aspecto de las fotos de ese equipo puede responder «no es melanoma» sin mirar la lesión, y acertar casi siempre. Eso se llama un **atajo**.

Miren también la columna `mel`. Todos los melanomas tienen histopatología, porque un melanoma solo se confirma al microscopio. En cambio, cerca de dos de cada tres nevus nunca se extirparon. Distinguir melanomas extirpados de lunares que nadie consideró sospechosos es más fácil que lo que hace el dermatólogo, que tiene que decidir cuáles de las lesiones sospechosas son melanoma.

**Decisión de modelación.** Trabajo con las 10.015 imágenes y con una pregunta de dos salidas: melanoma contra todo lo demás. No escondo el atajo quitando datos. Lo dejo adentro y lo mido en la sección 3.6, donde examino al modelo también con las lesiones que se biopsiaron, que son las de la pregunta difícil. La tabla siguiente muestra cómo se confirmó el diagnóstico en cada clínica.
'''),
("code", r'''
muestra = tabla
muestra["melanoma"] = (muestra["dx"] == "mel").astype(int)
y = muestra["melanoma"].to_numpy()
lesion = muestra["lesion_id"].to_numpy()

print(len(muestra), "imágenes de", muestra["lesion_id"].nunique(), "lesiones")
print(f"Melanomas: {y.sum()} imágenes ({y.mean() * 100:.1f} %)")
display(pd.crosstab(muestra["dataset"], muestra["dx_type"], margins=True, margins_name="total"))
'''),
("md", r'''
### 2.2 La estructura que no se ve en la tabla: varias fotos por lesión

Una fila de la tabla es una imagen. El paciente, en cambio, llega con una lesión, y a muchas lesiones les tomaron dos o tres fotos, con otro encuadre o con otro aumento.
'''),
("code", r'''
fotos_por_lesion = muestra.groupby("lesion_id").size()
conteo = fotos_por_lesion.value_counts().sort_index()
print("Lesiones según cuántas fotos tienen:")
print(conteo.to_string())
print(f"\nLesiones con más de una foto: {(fotos_por_lesion > 1).mean() * 100:.0f} %")
print(f"Imágenes que tienen al menos una hermana de la misma lesión: {(fotos_por_lesion[muestra['lesion_id']] > 1).mean() * 100:.0f} %")
print("¿Alguna lesión cambia de diagnóstico entre fotos?", bool((muestra.groupby("lesion_id")["dx"].nunique() > 1).any()))
'''),
("code", r'''
from PIL import Image

carpeta = imagenes("ham10000", muestra["archivo"])
rutas = [carpeta / a for a in muestra["archivo"]]

def abrir(ruta):
    return Image.open(ruta).convert("RGB")

# Tres lesiones con tres fotos cada una: las de cada columna son la misma lesión
ejemplos = fotos_por_lesion[fotos_por_lesion == 3].index[:4]
fig, ejes = plt.subplots(3, 4, figsize=(11, 6.5))
for columna, identificador in enumerate(ejemplos):
    filas = muestra[muestra["lesion_id"] == identificador]
    for fila, (_, foto) in enumerate(filas.iterrows()):
        ejes[fila, columna].imshow(abrir(carpeta / foto["archivo"])); ejes[fila, columna].axis("off")
    ejes[0, columna].set_title(f"{identificador} ({filas['dx'].iloc[0]})", fontsize=9)
plt.suptitle("Cada columna es una sola lesión fotografiada tres veces"); plt.tight_layout(); plt.show()
'''),
("md", r'''
Guarden esta imagen para la sección 3. Las fotos de una columna no son observaciones independientes: comparten la lesión, la piel, el paciente y el diagnóstico. Si una cae en entrenamiento y otra en prueba, el modelo presenta un examen del que ya vio la respuesta.

### 2.3 Quiénes son los pacientes

Antes de mirar píxeles miro lo que la tabla dice de las personas. Si la edad o el sitio del cuerpo ya separan los dos grupos, un modelo de imágenes tiene que ganarle a eso para justificar su costo.
'''),
("code", r'''
print("Faltantes por columna:")
print(muestra[["age", "sex", "localization"]].isna().sum().to_string(), "| sexo 'unknown':", (muestra["sex"] == "unknown").sum(), "| sitio 'unknown':", (muestra["localization"] == "unknown").sum())

fig, (izq, centro, der) = plt.subplots(1, 3, figsize=(14, 4))
for valor, nombre, color in [(0, "otras lesiones", "#1D4E89"), (1, "melanoma", "#D7263D")]:
    muestra.loc[muestra["melanoma"] == valor, "age"].plot.hist(ax=izq, bins=range(0, 91, 5), alpha=0.6, color=color, density=True, label=nombre)
izq.set(title="Edad según el diagnóstico", xlabel="años", ylabel="densidad"); izq.legend()

por_sexo = muestra[muestra["sex"] != "unknown"].groupby("sex")["melanoma"].mean() * 100
por_sexo.plot.bar(ax=centro, color="#1B998B", rot=0); centro.set(title="Melanomas por sexo", xlabel="", ylabel="% de las imágenes")

por_sitio = muestra.groupby("localization")["melanoma"].agg(["mean", "size"]).query("size >= 40").sort_values("mean")
(por_sitio["mean"] * 100).plot.barh(ax=der, color="#1D4E89"); der.axvline(y.mean() * 100, color="gray", ls=":")
der.set(title="Melanomas por sitio del cuerpo (40 imágenes o más)", xlabel="% de las imágenes", ylabel="")
plt.tight_layout(); plt.show()

print(muestra.groupby("dx")["age"].describe()[["count", "mean", "25%", "50%", "75%"]].round(1))
'''),
("md", r'''
La edad separa, aunque menos de lo que parece. Los melanomas son de pacientes mayores que los nevus, con medianas de 60 y 45 años. Las queratosis y los carcinomas, en cambio, son de pacientes todavía mayores, así que la edad sola confunde un melanoma con ellos. El sexo y el sitio también se asocian con el diagnóstico. Dos advertencias. La primera es que estas proporciones describen a los pacientes de dos clínicas, una de Austria y una de Australia, y no a la población de ningún país. La segunda es que el conjunto no trae el tono de piel, así que no podemos medir si el modelo funciona igual en pieles distintas. Esa ausencia vuelve en la sección de riesgos.

### 2.4 Las fotos
'''),
("code", r'''
rng = np.random.default_rng(SEMILLA)
fig, ejes = plt.subplots(2, 7, figsize=(14, 4.4))
for fila, (valor, nombre) in enumerate([(1, "melanoma"), (0, "otras")]):
    elegidas = rng.choice(np.flatnonzero(y == valor), 7, replace=False)
    for eje, i in zip(ejes[fila], elegidas):
        eje.imshow(abrir(rutas[i])); eje.axis("off"); eje.set_title(f"{muestra['dx'][i]} · {muestra['dataset'][i]}", fontsize=7)
    ejes[fila, 0].text(-0.1, 0.5, nombre, transform=ejes[fila, 0].transAxes, rotation=90, va="center", ha="right", fontsize=11)
plt.suptitle("Arriba, melanomas. Abajo, otras lesiones. El título dice el diagnóstico y el origen"); plt.tight_layout(); plt.show()
print("Tamaño de una foto guardada:", abrir(rutas[0]).size, "píxeles")
'''),
("md", r'''
Intenten separarlos a ojo. A un dermatólogo le toma años de entrenamiento, y aun así manda a biopsia cuando duda. Fíjense además en que el fondo, el color y el encuadre cambian con el origen de la foto.

### 2.5 De píxeles a características: aprendizaje por transferencia

Una foto de $224\times224$ píxeles en tres colores son 150.528 números. Con diez mil fotos no alcanza para entrenar desde cero una red que los entienda. La salida es pedir prestado. ResNet18 es una red convolucional que ya fue entrenada con 1,28 millones de fotos de ImageNet para distinguir mil clases de objetos. Nunca vio un lunar, pero para distinguir perros de teteras tuvo que aprender bordes, texturas, manchas y formas. Esas piezas sirven para otras fotos.

La red es una composición de capas, $f=g\circ\phi$. La parte $\phi$ convierte la imagen en un vector de 512 números y la última capa $g$ convierte ese vector en mil puntajes. Le quitamos $g$ y nos quedamos con

$$\phi:\ \mathbb{R}^{224\times224\times3}\longrightarrow\mathbb{R}^{512},\qquad z_i=\phi(x_i).$$

Los pesos de $\phi$ quedan congelados: no se entrena nada de la red. Cada foto pasa una sola vez y sale convertida en una fila de 512 columnas. Sobre esa tabla trabajan los modelos de siempre, y por eso todo corre sin GPU. A esto se le llama usar la red como **extractor fijo de características**. La alternativa, reentrenar también los pesos de $\phi$ con nuestras fotos, se llama ajuste fino. Suele rendir más y pide GPU y más cuidado.

Pasar las diez mil fotos por la red tarda cerca de un cuarto de hora en un computador sin GPU. Por eso dejé las características ya calculadas en el repositorio, en `datos/rasgos/`, y la celda las lee en un segundo. La función `extraer` queda escrita para que vean cómo se calcularon, y es la que corre si el archivo no está.
'''),
("code", r'''
import torch, torchvision

pesos = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
red = torchvision.models.resnet18(weights=pesos, progress=False)
red.fc = torch.nn.Identity()        # se quita la última capa: la red deja de clasificar y solo describe
red.eval()                          # modo de evaluación: los pesos no cambian
preparar = pesos.transforms()       # recorte central de 224 px y la normalización de colores de ImageNet

def extraer(rutas, lote=64):
    """Pasa cada foto por la red y devuelve una matriz con una fila de 512 números por foto."""
    partes = []
    with torch.no_grad():
        for i in range(0, len(rutas), lote):
            fotos = torch.stack([preparar(abrir(r)) for r in rutas[i:i + lote]])
            partes.append(red(fotos).numpy())
            if (i // lote) % 10 == 0:
                print(f"   {i} de {len(rutas)} fotos", flush=True)
    return np.concatenate(partes)

inicio = time.time()
X = rasgos_guardados("ham10000_resnet18", len(rutas), ids=muestra["image_id"])
if X is None:
    X = extraer(rutas)
    guardar_rasgos("ham10000_resnet18", X)
print(f"Matriz de características: {X.shape} | Tiempo: {time.time() - inicio:.0f} s")
'''),
("md", r'''
### 2.6 PCA: ¿qué organiza el espacio de características?

Las 512 columnas no tienen nombre, así que no se pueden explorar una por una. Las miro con componentes principales. Estandarizo cada columna y descompongo la matriz de covarianzas,

$$\Sigma=\frac{1}{n-1}Z^\top Z=V\Lambda V^\top,$$

y proyecto cada foto sobre las dos primeras columnas de $V$. La pregunta es qué separa a las fotos en ese plano: el diagnóstico o el origen de la imagen.

**Predicción escrita:** ¿qué se verá más separado, melanoma contra lo demás o un origen contra otro? **Mi apuesta:**
'''),
("code", r'''
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=50, random_state=SEMILLA).fit(Z)
plano = pca.transform(Z)[:, :2]
acumulada = pca.explained_variance_ratio_.cumsum() * 100

fig, (izq, centro, der) = plt.subplots(1, 3, figsize=(15, 4.3))
izq.plot(range(1, 51), acumulada, color="#1D4E89"); izq.set(title="Varianza acumulada", xlabel="componentes", ylabel="%")
for valor, nombre, color in [(0, "otras lesiones", "#1D4E89"), (1, "melanoma", "#D7263D")]:
    cuales = y == valor
    centro.scatter(plano[cuales, 0], plano[cuales, 1], s=4, alpha=0.3, color=color, label=nombre)
centro.set(title="Coloreado por diagnóstico", xlabel="CP1", ylabel="CP2"); centro.legend(markerscale=3)
for origen, color in zip(sorted(muestra["dataset"].unique()), ["#D7263D", "#1D4E89", "#1B998B", "#5B7DB1"]):
    cuales = (muestra["dataset"] == origen).to_numpy()
    der.scatter(plano[cuales, 0], plano[cuales, 1], s=5, alpha=0.4, color=color, label=origen)
der.set(title="Coloreado por origen de la imagen", xlabel="CP1", ylabel="CP2"); der.legend(markerscale=3, fontsize=8)
plt.tight_layout(); plt.show()
print(f"Los dos primeros componentes explican {acumulada[1]:.1f} % de la varianza; los 50 primeros, {acumulada[49]:.1f} %.")
'''),
("md", r'''
**Pregunta.** Comparen los dos paneles de colores con su apuesta. ¿Qué se ve más separado? **Mi respuesta:**

Ninguna de las dos variables se separa limpia en dos dimensiones, que apenas recogen una quinta parte de la varianza. Aun así hay estructura. Los melanomas se concentran a la izquierda, y la cola de la derecha, donde casi no hay melanomas, es casi toda de `vidir_molemax`. La red describe lo que hay en la foto, y en la foto están la lesión, la cámara, la iluminación y el encuadre. En las secciones 3.6 y 3.8 medimos con un número cuánto del origen quedó guardado en las características.

Ahora la pregunta que prepara la trampa de hoy. Para cada foto busco su vecina más cercana en el espacio de características, con la distancia euclidiana $d(z_i,z_j)=\lVert z_i-z_j\rVert_2$, y pregunto si es otra foto de la misma lesión.
'''),
("code", r'''
from sklearn.neighbors import NearestNeighbors

_, vecinos = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
vecina = vecinos[:, 1]                                   # la columna 0 es la propia foto
tiene_hermana = (fotos_por_lesion[muestra["lesion_id"]] > 1).to_numpy()
misma_lesion = lesion[vecina] == lesion

print(f"Fotos con hermanas cuya vecina más cercana es de su misma lesión: {misma_lesion[tiene_hermana].mean() * 100:.0f} %")
hermanas = int(fotos_por_lesion.max()) - 1
print(f"Si la vecina se escogiera al azar, eso pasaría en menos de {100 * hermanas / len(muestra):.2f} % de los casos (cada foto tiene a lo sumo {hermanas} hermanas entre {len(muestra)}).")
print(f"Fotos cuya vecina más cercana tiene su mismo diagnóstico: {(y[vecina] == y).mean() * 100:.0f} %")
'''),
("md", r'''
Entre diez mil fotos, la red encuentra a la hermana en cerca de la mitad de los casos. Para un modelo que decide por parecido, tener a la hermana en el entrenamiento es tener la respuesta.
'''),
("md", r'''
## 3. Modelado

### 3.1 La partición: por lesión

La unidad que llega a consulta es la lesión. Por eso la partición sortea **lesiones**, y todas las fotos de una lesión van al mismo tramo. Uso tres tramos: 60 % de las lesiones para entrenar, 20 % para validar (ahí se escoge el modelo y el umbral) y 20 % para la prueba (ahí se reporta, una sola vez).
'''),
("code", r'''
from sklearn.model_selection import GroupShuffleSplit, train_test_split

def partir_por_grupo(indices, grupos, fraccion, semilla):
    """Separa `indices` en dos partes sin que un mismo grupo quede en ambas."""
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=fraccion, random_state=semilla).split(indices, groups=grupos[indices]))
    return indices[a], indices[b]

todas = np.arange(len(muestra))
resto, P = partir_por_grupo(todas, lesion, 0.20, SEMILLA)          # prueba
E, V = partir_por_grupo(resto, lesion, 0.25, SEMILLA)              # entrenamiento y validación

for nombre, tramo in [("Entrenamiento", E), ("Validación", V), ("Prueba", P)]:
    print(f"{nombre:14s} {len(tramo):5d} imágenes | {len(set(lesion[tramo])):4d} lesiones | {y[tramo].mean() * 100:.1f} % melanoma")
assert not set(lesion[E]) & set(lesion[V]) and not set(lesion[E]) & set(lesion[P]) and not set(lesion[V]) & set(lesion[P])
print("Ninguna lesión aparece en dos tramos.")
'''),
("md", r'''
### 3.2 La línea base: un modelo que no ve la foto

La línea base de hoy es exigente a propósito. Es una regresión logística con lo que la tabla ya sabe del paciente: edad, sexo y sitio del cuerpo. El modelo es

$$P(Y=1\mid x)=\sigma(\beta_0+x^\top\beta),\qquad \sigma(t)=\frac{1}{1+e^{-t}}.$$

También mido la edad sola, usada directamente como puntaje. Si el modelo de imágenes no les gana, la red no está aportando nada que una planilla no tenga.
'''),
("code", r'''
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

planilla = muestra[["age", "sex", "localization"]]
base = make_pipeline(
    make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age"]),   # las edades que faltan se llenan con la mediana del entrenamiento
        (OneHotEncoder(handle_unknown="ignore"), ["sex", "localization"])),
    LogisticRegression(max_iter=1000))
base.fit(planilla.iloc[E], y[E])

edad = muestra["age"].fillna(muestra["age"].iloc[E].median()).to_numpy()
clinica = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=1000))
clinica.fit(muestra[["dataset"]].iloc[E], y[E])                  # solo sabe de qué clínica viene la foto

resultados = {
    "solo edad": {"validación": roc_auc_score(y[V], edad[V]), "prueba": roc_auc_score(y[P], edad[P])},
    "solo la clínica": {"validación": roc_auc_score(y[V], clinica.predict_proba(muestra[["dataset"]].iloc[V])[:, 1]),
                        "prueba": roc_auc_score(y[P], clinica.predict_proba(muestra[["dataset"]].iloc[P])[:, 1])},
    "planilla (edad, sexo, sitio)": {"validación": roc_auc_score(y[V], base.predict_proba(planilla.iloc[V])[:, 1]),
                                     "prueba": roc_auc_score(y[P], base.predict_proba(planilla.iloc[P])[:, 1])},
}
display(pd.DataFrame(resultados).T.round(3))
'''),
("md", r'''
**Pregunta.** ¿Qué tan lejos quedaron su primera y su cuarta apuesta? **Mi respuesta:**

En la prueba, la edad sola llega a un AUC de 0,69 y la planilla a 0,74. Saber de qué clínica viene la foto da lo mismo que la planilla sin mirar una sola lesión, porque casi todos los lunares de `vidir_molemax` son benignos. Esas son las cifras que la foto tiene que vencer.

### 3.3 El catálogo de modelos

La celda siguiente es el catálogo de candidatos. Es un diccionario, `MODELOS`, con una línea por modelo.

- El texto entre comillas es el **nombre** con el que el modelo aparece en las tablas y en las gráficas.
- `make_pipeline(...)` encadena la **preparación** (por ejemplo `StandardScaler()`, que estandariza cada columna) con el **clasificador**, que va al final. Así la preparación se ajusta solo con las fotos de entrenamiento.
- Para **agregar un modelo** escriban una línea nueva con otro nombre, importen su clase de scikit-learn al comienzo de la celda y corran el cuaderno desde ahí. Las celdas que siguen recorren lo que haya en el diccionario y no hay que tocarlas.

Todos los candidatos reciben la misma tabla de 512 columnas. Cambia la manera de trazar la frontera.

| Modelo | Idea en una línea |
|---|---|
| Regresión logística | Frontera lineal, $P(Y=1\mid z)=\sigma(\beta_0+z^\top\beta)$, con castigo $\lVert\beta\rVert_2^2$ fuerte porque hay 512 columnas y pocas fotos |
| Regresión logística con castigo débil | La misma frontera lineal con cien veces menos castigo, para ver cuánto pesa la regularización |
| $k$ vecinos, con $k=5$ y con $k=15$ | El puntaje es la fracción de melanomas entre las $k$ fotos de entrenamiento más parecidas |
| Árbol de decisión | Parte el espacio con preguntas sucesivas sobre una columna a la vez |
| Bosque aleatorio | Promedia 200 árboles entrenados sobre remuestreos del dato |
| *ExtraTrees* | Otro promedio de 200 árboles, con los cortes de cada pregunta escogidos al azar |
| *Gradient boosting* | Suma árboles pequeños, cada uno corrigiendo al anterior. Lo alimento con los 50 primeros componentes principales para que sea rápido |
| Bayes ingenuo | Supone que las columnas son independientes y normales dentro de cada clase. Recibe los 50 primeros componentes principales |
| Análisis discriminante lineal | Supone una normal por clase con la misma covarianza, estimada con encogimiento |
| Máquina de soporte vectorial | Frontera curva con núcleo gaussiano, $K(z,z')=\exp(-\gamma\lVert z-z'\rVert^2)$ |
| Red neuronal pequeña | Una capa oculta de 64 neuronas entrenada sobre las características |

Los hiperparámetros quedan fijos y a la vista. Afinarlos es legítimo si se hace mirando solo la validación.

**Ejercicio.** Agreguen al menos tres modelos más de scikit-learn y vuelvan a correr. Pueden cambiar hiperparámetros de un modelo que ya esté o traer una clase nueva. No le cambien el nombre a `"logística"`, porque más abajo la uso por ese nombre.
'''),
("code", r'''
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODELOS = {
    "logística": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
    "logística, castigo débil": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "5 vecinos": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "15 vecinos": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "árbol": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEMILLA),
    "bosque": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEMILLA),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=SEMILLA),
    "boosting": make_pipeline(StandardScaler(), PCA(n_components=50, random_state=SEMILLA), HistGradientBoostingClassifier(random_state=SEMILLA)),
    "Bayes ingenuo": make_pipeline(StandardScaler(), PCA(n_components=50, random_state=SEMILLA), GaussianNB()),
    "discriminante lineal": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "SVM": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf")),
    "red pequeña": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=500, random_state=SEMILLA)),
}
print(len(MODELOS), "modelos en el catálogo:", ", ".join(MODELOS))
'''),
("md", r'''
La celda siguiente entrena cada modelo del catálogo con el tramo de entrenamiento y lo mide en validación y en prueba. No nombra a ningún modelo. Si agregaron candidatos, aparecen solos en la tabla y en las gráficas.
'''),
("code", r'''
from sklearn.base import clone

def puntaje(modelo, entradas):
    """Puntaje continuo de cada foto: mientras más alto, más sospecha de melanoma."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(entradas)[:, 1]
    return modelo.decision_function(entradas)

inicio = time.time()
entrenados, curvas = {}, {}
for nombre, receta in MODELOS.items():
    modelo = clone(receta).fit(X[E], y[E])              # clone saca una copia sin entrenar y deja intacto el catálogo
    entrenados[nombre] = modelo
    resultados[nombre] = {"validación": roc_auc_score(y[V], puntaje(modelo, X[V])),
                          "prueba": roc_auc_score(y[P], puntaje(modelo, X[P]))}
    curvas[nombre] = roc_curve(y[V], puntaje(modelo, X[V]))
comparacion = pd.DataFrame(resultados).T
print(f"Tiempo: {time.time() - inicio:.0f} s")

fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 5.5))
comparacion.sort_values("validación").plot.barh(ax=izq, color=["#1D4E89", "#1B998B"])
izq.axvline(0.5, color="gray", ls=":"); izq.set(title="AUC: validación para escoger, prueba para reportar", xlabel="AUC", xlim=(0.45, 1))
for i, (nombre, (fp, vp, _)) in enumerate(curvas.items()):
    der.plot(fp, vp, ls="-" if i < len(PALETA) else "--", label=f"{nombre} ({comparacion.loc[nombre, 'validación']:.3f})")
fp, vp, _ = roc_curve(y[V], base.predict_proba(planilla.iloc[V])[:, 1])
der.plot(fp, vp, color="black", ls="--", label=f"planilla ({comparacion.loc['planilla (edad, sexo, sitio)', 'validación']:.3f})")
der.plot([0, 1], [0, 1], color="gray", ls=":")
der.set(title="Curvas ROC en validación", xlabel="1 − especificidad", ylabel="sensibilidad"); der.legend(fontsize=7)
plt.tight_layout(); plt.show()
display(comparacion.sort_values("validación", ascending=False).round(3))
'''),
("md", r'''
Lean la tabla con dos preguntas. La primera es cuánto le ganan las fotos a la planilla. Le ganan con holgura: el mejor queda cerca de 0,86 en la prueba y la planilla en 0,74. Antes de celebrar, recuerden que la clínica sola ya llega a 0,74 y que la foto lleva la marca de la clínica. En la sección 3.6 separamos las dos cosas. La segunda pregunta es cuánto se diferencian entre sí los modelos del catálogo. Cuenten cuántos no le ganan a la clínica sola. Miren también qué tan cerca quedan los primeros entre sí, y comparen esa distancia con la que hay entre la validación y la prueba de un mismo modelo.

### 3.4 La trampa de hoy: partir al azar por imagen

Ahora hago lo que hace `train_test_split` si uno no le dice nada: sortear **imágenes**. El tamaño de la prueba es el mismo y los modelos son los mismos. Lo único que cambia es que las hermanas de una lesión pueden quedar a lados distintos.

**Predicción escrita:** ¿cuál de los modelos del catálogo se infla más, y por qué? **Mi apuesta:**
'''),
("code", r'''
def al_azar(semilla, cuantas):
    """Partición por imagen, del mismo tamaño que la partición por lesión."""
    return train_test_split(todas, test_size=cuantas, random_state=semilla, stratify=y)

def por_lesion(semilla):
    return partir_por_grupo(todas, lesion, 0.20, semilla)

inicio = time.time()
entren_l, prueba_l = por_lesion(SEMILLA)
entren_a, prueba_a = al_azar(SEMILLA, len(prueba_l))
filtradas = np.isin(lesion[prueba_a], lesion[entren_a])
print(f"Al partir al azar, {filtradas.mean() * 100:.0f} % de las fotos de prueba tienen una hermana en el entrenamiento.")

trampa = {}
for nombre, receta in MODELOS.items():
    limpio = roc_auc_score(y[prueba_l], puntaje(clone(receta).fit(X[entren_l], y[entren_l]), X[prueba_l]))
    con_fuga = roc_auc_score(y[prueba_a], puntaje(clone(receta).fit(X[entren_a], y[entren_a]), X[prueba_a]))
    trampa[nombre] = {"por lesión": limpio, "al azar por imagen": con_fuga, "inflado": con_fuga - limpio}
trampa = pd.DataFrame(trampa).T
print(f"Tiempo: {time.time() - inicio:.0f} s")

trampa[["por lesión", "al azar por imagen"]].plot.bar(color=["#1D4E89", "#D7263D"], rot=30, figsize=(12, 4))
plt.ylim(0.5, 1); plt.ylabel("AUC"); plt.title("El mismo modelo, dos exámenes"); plt.show()
display(trampa.round(3))
'''),
("md", r'''
**Pregunta.** Miren la columna `inflado`. ¿Cuál modelo se infló más? ¿Coincide con su apuesta? **Mi respuesta:**

Los modelos que suben no aprendieron nada nuevo sobre melanomas. Un solo sorteo puede tener suerte, así que repito el experimento 30 veces con los dos modelos más rápidos. Agrego el caso extremo, el vecino más cercano con $k=1$, que clasifica cada foto con la etiqueta de la foto de entrenamiento que más se le parece. Para ese modelo mido la exactitud, que es la fracción de fotos bien clasificadas, y la comparo en las lesiones que tienen varias fotos: cuando una hermana quedó en el entrenamiento y cuando no.
'''),
("code", r'''
inicio = time.time()
repeticiones = []
for semilla in range(30):
    entren_l, prueba_l = por_lesion(semilla)
    entren_a, prueba_a = al_azar(semilla, len(prueba_l))
    fila = {}
    logistica = clone(MODELOS["logística"])
    fila["logística, por lesión"] = roc_auc_score(y[prueba_l], puntaje(logistica.fit(X[entren_l], y[entren_l]), X[prueba_l]))
    fila["logística, al azar"] = roc_auc_score(y[prueba_a], puntaje(logistica.fit(X[entren_a], y[entren_a]), X[prueba_a]))
    un_vecino = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    acierta_l = un_vecino.fit(X[entren_l], y[entren_l]).predict(X[prueba_l]) == y[prueba_l]
    varias_l = (fotos_por_lesion[lesion[prueba_l]] > 1).to_numpy()            # lesiones con varias fotos, todas en la prueba
    acierta = un_vecino.fit(X[entren_a], y[entren_a]).predict(X[prueba_a]) == y[prueba_a]
    con_hermana = np.isin(lesion[prueba_a], lesion[entren_a])                 # alguna hermana quedó en el entrenamiento
    fila["1 vecino, por lesión"] = acierta_l.mean()
    fila["1 vecino, al azar"] = acierta.mean()
    fila["1 vecino, varias fotos, sin hermana en entrenamiento"] = acierta_l[varias_l].mean()
    fila["1 vecino, varias fotos, con hermana en entrenamiento"] = acierta[con_hermana].mean()
    repeticiones.append(fila)
repeticiones = pd.DataFrame(repeticiones)
print(f"Tiempo: {time.time() - inicio:.0f} s")

fig, (izq, der) = plt.subplots(1, 2, figsize=(13, 4))
repeticiones[["logística, por lesión", "logística, al azar"]].plot.box(ax=izq, color="#1D4E89")
izq.set(title="Regresión logística: AUC en 30 sorteos", ylabel="AUC")
repeticiones[["1 vecino, por lesión", "1 vecino, al azar"]].plot.box(ax=der, color="#D7263D")
der.set(title="Un vecino: exactitud en 30 sorteos", ylabel="exactitud")
plt.tight_layout(); plt.show()

resumen_fuga = repeticiones.agg(["mean", "std"]).T.round(3)
display(resumen_fuga)
print(f"Exactitud de responder siempre 'no es melanoma': {1 - y.mean():.3f}")
'''),
("md", r'''
Lean las dos últimas filas de la tabla. Las dos hablan de lesiones con varias fotos, y lo único que cambia es si una hermana quedó en el entrenamiento. Cuando quedó, el vecino más cercano acierta doce puntos más, de cerca de 75 a cerca de 87 fotos de cada cien. Ahí está el mecanismo de la fuga: el modelo reconoce la lesión y repite su etiqueta.

La comparación se hace solo con lesiones de varias fotos por una razón. Las fotos sueltas son en su mayoría lunares de `vidir_molemax`, y casi ninguna es melanoma, así que se aciertan con facilidad. Ponerlas al lado de las que tienen hermana mezclaría la fuga con el atajo de la clínica, que medimos en la sección 3.6.

Esto tiene nombre. La validación supone que las observaciones de prueba son independientes de las de entrenamiento. Aquí las observaciones vienen en grupos, y dentro de un grupo están correlacionadas. Si $g(i)$ es la lesión de la foto $i$, la partición correcta exige

$$\{g(i): i\in\text{entrenamiento}\}\ \cap\ \{g(j): j\in\text{prueba}\}=\varnothing .$$

La regla general es partir por la unidad sobre la que se va a decidir. Aquí es la lesión. En el gemelo será la planta. En una historia clínica es el paciente.

El número inflado es el que uno querría publicar, y por eso esta fuga aparece tanto en artículos de imágenes médicas. De aquí en adelante solo vale la partición por lesión.

### 3.5 El veredicto

La regla quedó fijada antes de mirar: gana el mayor AUC en **validación** y se reporta su AUC en **prueba**.
'''),
("code", r'''
solo_imagen = comparacion.loc[list(MODELOS)]
mejor = solo_imagen["validación"].idxmax()
ganador = entrenados[mejor]
print(f"Ganador en validación: {mejor}")
print(f"AUC en prueba: {comparacion.loc[mejor, 'prueba']:.3f} | planilla: {comparacion.loc['planilla (edad, sexo, sitio)', 'prueba']:.3f} | solo edad: {comparacion.loc['solo edad', 'prueba']:.3f} | solo la clínica: {comparacion.loc['solo la clínica', 'prueba']:.3f}")
'''),
("md", r'''
El ganador salió de una lista larga, y eso tiene un costo que conviene mirar. La gráfica siguiente pone cada modelo del catálogo según su puesto en validación y su puesto en prueba. Si el orden de validación fuera una propiedad firme de los modelos, los puntos caerían sobre la diagonal.
'''),
("code", r'''
puestos = solo_imagen.rank(ascending=False, method="first").astype(int)          # el puesto 1 es el mejor AUC

fig, eje = plt.subplots(figsize=(5, 5), facecolor="#FBFAF7")
eje.set_facecolor("#FBFAF7")
eje.plot([1, len(puestos)], [1, len(puestos)], color="#9AA5B1", ls=":")
eje.scatter(puestos["validación"], puestos["prueba"], s=45, zorder=3, color=["#D7263D" if nombre == mejor else "#1D4E89" for nombre in puestos.index])
for nombre, fila in puestos.iterrows():
    eje.annotate(nombre, (fila["validación"], fila["prueba"]), xytext=(6, 4), textcoords="offset points", fontsize=7)
eje.set(title="¿El orden de validación se repite en la prueba?", xlabel="puesto en validación (1 es el mejor)", ylabel="puesto en prueba",
        xticks=range(1, len(puestos) + 1), yticks=range(1, len(puestos) + 1))
plt.show()
print(f"AUC en validación del primero y del segundo: {solo_imagen['validación'].nlargest(2).round(3).tolist()}")
'''),
("md", r'''
El punto rojo es el ganador. Miren cuánto se alejan los puntos de la diagonal y cuánta ventaja le sacó el primero al segundo en validación. Cuando varios candidatos quedan a pocas milésimas, el orden entre ellos depende de cuáles lesiones cayeron en la validación. Ese efecto crece con el catálogo, porque entre más candidatos compiten, más fácil es que alguno salga favorecido por el sorteo.

**Pregunta.** Con tantos candidatos, ¿cuánto del ganador es azar? Respondan con los puestos de la gráfica y con la ventaja del primero sobre el segundo. **Mi respuesta:**

### 3.6 La segunda trampa: la clínica de origen

En la sección 2 dejé adentro los lunares vigilados de `vidir_molemax` y quedé de medir el atajo. Lo mido examinando al mismo ganador, ya entrenado, con tres exámenes sacados de la misma prueba. El primero es la prueba entera. El segundo deja solo las lesiones que se biopsiaron, que es la pregunta difícil del dermatólogo. El tercero quita las fotos de `vidir_molemax`.

Agrego una comparación más, la que justifica usar todo el dato. Entreno una copia del ganador solo con las lesiones biopsiadas del entrenamiento y la examino con las biopsiadas de la prueba. Si el ganador entrenado con todo le gana, los lunares vigilados le enseñaron algo útil para la pregunta difícil. Si pierde, lo único que le enseñaron fue el atajo.

**Predicción escrita:** ¿en cuál de los tres exámenes cae más el AUC del ganador? **Mi apuesta:**
'''),
("code", r'''
histo = (muestra["dx_type"] == "histo").to_numpy()            # lesiones confirmadas al microscopio
fuera_molemax = (muestra["dataset"] != "vidir_molemax").to_numpy()
E_histo, P_histo = E[histo[E]], P[histo[P]]
solo_biopsias = clone(MODELOS[mejor]).fit(X[E_histo], y[E_histo])  # el mismo modelo, entrenado solo con biopsiadas

examenes = {"toda la prueba": P, "solo lesiones biopsiadas": P_histo, "sin vidir_molemax": P[fuera_molemax[P]]}
filas = {}
for nombre, tramo in examenes.items():
    filas[nombre] = {"imágenes": len(tramo), "melanomas (%)": 100 * y[tramo].mean(),
                     "solo la clínica": roc_auc_score(y[tramo], clinica.predict_proba(muestra[["dataset"]].iloc[tramo])[:, 1]),
                     "planilla": roc_auc_score(y[tramo], base.predict_proba(planilla.iloc[tramo])[:, 1]),
                     "ganador, entrenado con todo": roc_auc_score(y[tramo], puntaje(ganador, X[tramo]))}
filas["solo lesiones biopsiadas"]["ganador, entrenado solo con biopsiadas"] = roc_auc_score(y[P_histo], puntaje(solo_biopsias, X[P_histo]))
segunda_trampa = pd.DataFrame(filas).T
print(f"Ganador: {mejor}. Lesiones biopsiadas en el entrenamiento: {len(set(lesion[E_histo]))} de {len(set(lesion[E]))}")

aucs = segunda_trampa.drop(columns=["imágenes", "melanomas (%)"])
aucs.plot.barh(figsize=(10, 4), color=["#9AA5B1", "#1B998B", "#1D4E89", "#D7263D"])
plt.axvline(0.5, color="gray", ls=":"); plt.xlim(0.45, 1); plt.xlabel("AUC en la prueba")
plt.title("El mismo ganador, tres exámenes"); plt.gca().invert_yaxis(); plt.legend(fontsize=8, loc="lower right"); plt.show()
display(segunda_trampa.round(3))
'''),
("md", r'''
El ganador baja de un AUC cercano a 0,86 en la prueba entera a 0,76 cuando solo lo examinan con lesiones biopsiadas, y a 0,77 cuando se quitan las fotos de `vidir_molemax`. Unas diez centésimas del AUC venían de reconocer lunares vigilados, que casi nunca son melanoma. La clínica sola se desploma en los dos exámenes, a 0,58 y 0,55, cerca de tirar una moneda, porque su ventaja estaba entera en ese atajo. La planilla también baja, aunque menos.

La última columna responde la pregunta de fondo. Con las lesiones biopsiadas, el ganador entrenado con todo saca 0,76 y la copia entrenada solo con biopsiadas saca 0,77. Los lunares vigilados no mejoraron la respuesta a la pregunta difícil. Es un solo sorteo y la diferencia es de una centésima, así que lo que se puede afirmar es que no se ve mejora, y no que el dato extra estorbe.

**Pregunta.** El programa va a recibir lesiones de todo tipo, no solo las que un médico ya quiso biopsiar. ¿Qué AUC le reportarían, 0,86 o 0,76, y por qué? **Mi respuesta:**

### 3.7 La foto y la planilla juntas

La foto y la planilla quedaron cerca, y eso deja una pregunta abierta: ¿saben lo mismo o saben cosas distintas? Si saben cosas distintas, juntarlas debe mejorar. Entreno una regresión logística con las 512 características y con la edad, el sexo y el sitio.
'''),
("code", r'''
columnas_z = [f"z{j}" for j in range(X.shape[1])]
todo = pd.concat([planilla, pd.DataFrame(X, columns=columnas_z)], axis=1)
combinado = make_pipeline(
    make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age"]),
        (OneHotEncoder(handle_unknown="ignore"), ["sex", "localization"]),
        (StandardScaler(), columnas_z)),
    LogisticRegression(C=0.01, max_iter=3000)).fit(todo.iloc[E], y[E])
comparacion.loc["foto + planilla"] = {"validación": roc_auc_score(y[V], combinado.predict_proba(todo.iloc[V])[:, 1]),
                                      "prueba": roc_auc_score(y[P], combinado.predict_proba(todo.iloc[P])[:, 1])}
display(comparacion.loc[["planilla (edad, sexo, sitio)", mejor, "foto + planilla"]].round(3))
'''),
("md", r'''
**Pregunta.** Comparen las tres filas. ¿La combinación supera a las dos por separado? **Mi respuesta:**

Si la combinación supera a las dos por separado, la foto aporta información que la planilla no tiene, y al revés. Para lo que sigue trabajo con el modelo que solo ve la foto, porque así podemos preguntarle en qué parte de la imagen se apoya. Repetir la decisión de la sección 4 con el modelo combinado queda como ejercicio.

### 3.8 Explicar: ¿en qué se apoya el modelo?

Las 512 características no tienen nombre, así que los coeficientes no se pueden leer como en una regresión sobre edad y sexo. Uso tres caminos que sí dan evidencia.

**Primero, una prueba directa del atajo.** Si las características permiten adivinar de qué clínica viene la foto, el modelo tiene a la mano una señal que no es la lesión. Entreno una regresión logística para predecir el origen.
'''),
("code", r'''
origen = muestra["dataset"].to_numpy()
detector = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(X[E], origen[E])
acierto_origen = (detector.predict(X[V]) == origen[V]).mean()
print(f"Adivinar el origen de la foto con las características: {acierto_origen * 100:.0f} % de acierto en validación")
print(f"Responder siempre el origen más común: {pd.Series(origen[E]).value_counts(normalize=True).iloc[0] * 100:.0f} %")
print("\nProporción de melanomas según el origen (entrenamiento):")
print((muestra.iloc[E].groupby("dataset")["melanoma"].agg(["mean", "size"]).rename(columns={"mean": "melanoma", "size": "imágenes"})).round(2).to_string())
'''),
("md", r'''
Las características delatan el origen con facilidad, y la proporción de melanomas cambia de un origen a otro. El modelo puede usar esa señal. No sabemos cuánto la usa, pero sabemos que la tiene disponible.

**Segundo, mirar dónde falla.** Uso el umbral que más adelante le vamos a recomendar al cliente y cuento aciertos por subgrupo en la validación. Con pocos casos por grupo, las diferencias pequeñas son ruido.
'''),
("code", r'''
puntaje_V, puntaje_P = puntaje(ganador, X[V]), puntaje(ganador, X[P])

def umbral_para(puntajes, etiquetas, sensibilidad):
    """El umbral más alto que todavía remite al menos esa fracción de los melanomas."""
    positivos = np.sort(puntajes[etiquetas == 1])
    return positivos[int(np.floor((1 - sensibilidad) * len(positivos)))]

umbral = umbral_para(puntaje_V, y[V], SENSIBILIDAD)
remite_V = puntaje_V >= umbral

def por_subgrupo(columna):
    grupo = muestra[columna].iloc[V].to_numpy()
    filas = {}
    for valor in pd.unique(grupo):
        cuales = grupo == valor
        positivos, negativos = cuales & (y[V] == 1), cuales & (y[V] == 0)
        if positivos.sum() >= 15 and negativos.sum() >= 15:
            filas[valor] = {"melanomas": positivos.sum(), "sensibilidad": remite_V[positivos].mean(),
                            "otras lesiones": negativos.sum(), "especificidad": (~remite_V[negativos]).mean()}
    return pd.DataFrame(filas).T

muestra["grupo_edad"] = pd.cut(muestra["age"], [0, 40, 60, 100], labels=["hasta 40", "41 a 60", "más de 60"], include_lowest=True).astype(str)
for columna in ["dataset", "sex", "grupo_edad"]:
    print(f"\nPor {columna} (grupos con al menos 15 melanomas y 15 lesiones de otro tipo en validación):")
    print(por_subgrupo(columna).round(2).to_string())
'''),
("md", r'''
**Pregunta.** ¿En qué subgrupo se cae la especificidad, o queda la sensibilidad lejos de la que pedimos? **Mi respuesta:**

Un filtro que trabaja distinto según la clínica de origen o según la edad del paciente no falla al azar, y eso hay que decírselo al cliente.

**Tercero, tapar pedazos de la foto.** Deslizo un parche gris sobre la imagen y mido cuánto cambia el puntaje. Si $x^{(k)}$ es la foto con la región $k$ tapada, la importancia de esa región es

$$I_k=s(x)-s\bigl(x^{(k)}\bigr).$$

Una región con $I_k$ grande y positivo es una que empujaba el puntaje hacia melanoma. El método solo necesita volver a pasar fotos por la red, así que sirve para cualquier modelo.
'''),
("code", r'''
def mapa_de_oclusion(ruta, lado=32):
    """Tapa la foto por parches de `lado` píxeles y devuelve el cambio de puntaje de cada parche."""
    original = preparar(abrir(ruta))                       # tensor de 3 x 224 x 224, ya normalizado
    variantes = [original]
    for fila in range(0, 224, lado):
        for columna in range(0, 224, lado):
            tapada = original.clone()
            tapada[:, fila:fila + lado, columna:columna + lado] = 0   # cero es el gris medio tras normalizar
            variantes.append(tapada)
    with torch.no_grad():
        rasgos = red(torch.stack(variantes)).numpy()
    s = puntaje(ganador, rasgos)
    return (s[0] - s[1:]).reshape(224 // lado, 224 // lado), s[0]

def recorte(ruta):
    """La misma región de 224 x 224 que ve la red, sin normalizar, para dibujarla."""
    foto = abrir(ruta); ancho, alto = foto.size; escala = 256 / min(ancho, alto)
    foto = foto.resize((round(ancho * escala), round(alto * escala)))
    izquierda, arriba = (foto.width - 224) // 2, (foto.height - 224) // 2
    return foto.crop((izquierda, arriba, izquierda + 224, arriba + 224))

# Dos melanomas con puntaje alto y dos lesiones de otro tipo con puntaje alto (falsas alarmas), todos de validación
orden = np.argsort(-puntaje_V)
elegidas = [V[i] for i in orden if y[V][i] == 1][:2] + [V[i] for i in orden if y[V][i] == 0][:2]

fig, ejes = plt.subplots(2, 4, figsize=(13, 6.4))
for columna, i in enumerate(elegidas):
    mapa, s0 = mapa_de_oclusion(rutas[i])
    ejes[0, columna].imshow(recorte(rutas[i])); ejes[0, columna].axis("off")
    ejes[0, columna].set_title(f"{muestra['dx'][i]} · {muestra['dataset'][i]} · puntaje {s0:.2f}", fontsize=9)
    tope = np.abs(mapa).max()
    ejes[1, columna].imshow(recorte(rutas[i]))
    ejes[1, columna].imshow(mapa, cmap="RdBu_r", vmin=-tope, vmax=tope, alpha=0.6, extent=(0, 224, 224, 0), interpolation="nearest")
    ejes[1, columna].axis("off")
plt.suptitle("Rojo: al tapar esa región el puntaje de melanoma baja. Azul: al taparla, sube"); plt.tight_layout(); plt.show()
'''),
("md", r'''
**Pregunta.** ¿El rojo cae sobre la lesión o sobre los bordes de la foto? **Mi respuesta:**

 Cuando una esquina, una regla o el viñeteado del lente mueven el puntaje, el modelo está leyendo el equipo. Cuatro fotos no prueban nada por sí solas. Sirven para generar sospechas que después se miden, como hicimos con el origen.

Ninguno de los tres caminos dice por qué una lesión es melanoma. Dicen en qué se apoya el modelo, que es lo que el cliente necesita saber antes de confiar en él.
'''),
("md", r'''
## 4. Comunicación

### 4.1 Decidir: el umbral

El cliente necesita una regla, y un AUC todavía no lo es. La exigencia quedó escrita arriba en `SENSIBILIDAD`: de cada 100 melanomas, el filtro debe remitir al menos esa cantidad. Escojo en **validación** el umbral más alto que cumple,

$$\hat\tau=\max\bigl\{\tau:\ \widehat{\text{sens}}_V(\tau)\ge S\bigr\},$$

y lo aplico tal cual en la **prueba**. La sensibilidad de la prueba puede quedar por debajo de la pedida, porque el umbral se afinó con otras lesiones. Esa diferencia también es resultado.

Para la incertidumbre uso *bootstrap* por lesión: remuestreo lesiones de la prueba con reemplazo, $B=1000$ veces, recalculo cada cifra y tomo los percentiles 2,5 y 97,5,

$$\text{IC}_{95\%}=\bigl[\hat\theta^{*}_{(0{,}025)},\ \hat\theta^{*}_{(0{,}975)}\bigr].$$

Se remuestrean lesiones y no imágenes por la misma razón por la que se partió por lesión.
'''),
("code", r'''
remite_P = puntaje_P >= umbral

def cifras(etiquetas, remite, puntajes):
    vp, fn = (remite & (etiquetas == 1)).sum(), (~remite & (etiquetas == 1)).sum()
    vn, fp = (~remite & (etiquetas == 0)).sum(), (remite & (etiquetas == 0)).sum()
    return {"sensibilidad": vp / (vp + fn), "especificidad": vn / (vn + fp),
            "remitidas por cada 100": 100 * remite.mean(), "melanomas entre las remitidas (%)": 100 * vp / max(vp + fp, 1),
            "AUC": roc_auc_score(etiquetas, puntajes)}

en_prueba = cifras(y[P], remite_P, puntaje_P)

rng = np.random.default_rng(SEMILLA)
lesiones_P = pd.unique(lesion[P])
filas_de = {l: np.flatnonzero(lesion[P] == l) for l in lesiones_P}
replicas = []
for _ in range(1000):
    filas = np.concatenate([filas_de[l] for l in rng.choice(lesiones_P, len(lesiones_P))])
    replicas.append(cifras(y[P][filas], remite_P[filas], puntaje_P[filas]))
replicas = pd.DataFrame(replicas)

informe = pd.DataFrame({"validación": cifras(y[V], remite_V, puntaje_V), "prueba": en_prueba,
                        "IC 95 % inferior": replicas.quantile(0.025), "IC 95 % superior": replicas.quantile(0.975)})
print(f"Modelo: {mejor} | Sensibilidad exigida: {SENSIBILIDAD:.2f} | Umbral escogido en validación: {umbral:.3f}")
display(informe.round(3))

matriz = pd.crosstab(pd.Series(np.where(y[P] == 1, "melanoma", "otra lesión"), name="diagnóstico"),
                     pd.Series(np.where(remite_P, "se remite", "no se remite"), name="filtro"))
display(matriz)
escapan = int(matriz.loc["melanoma", "no se remite"]) if "no se remite" in matriz.columns else 0
print(f"En la prueba, el filtro dejó sin remitir {escapan} imágenes de melanoma de {int((y[P] == 1).sum())}, y le ahorró al dermatólogo {int((~remite_P & (y[P] == 0)).sum())} de {int((y[P] == 0).sum())} lesiones que no eran melanoma.")
'''),
("md", r'''
Lean la tabla como la leería el coordinador del programa. La sensibilidad dice cuántos melanomas atrapa el filtro. La especificidad dice cuánta fila le quita al dermatólogo, y con una sensibilidad alta esa cifra es modesta. Miren el ancho de los intervalos antes de prometer nada.

**Una advertencia sobre la prevalencia.** En este conjunto cerca de una de cada nueve imágenes es un melanoma. La cifra sale de dos centros especializados y no de una fila general de teledermatología, donde el melanoma es mucho más raro. La sensibilidad y la especificidad no dependen de la prevalencia $\pi$, pero la fracción de melanomas entre las lesiones remitidas sí:

$$\text{VPP}=\frac{S\,\pi}{S\,\pi+(1-E)(1-\pi)}.$$

La celda siguiente evalúa la fórmula con la sensibilidad y la especificidad de la prueba para varias prevalencias. Las prevalencias de 1 % y 5 % son **supuestos** para ver cómo se mueve la cifra. No salen de ningún dato de este cuaderno.
'''),
("code", r'''
S, Esp = en_prueba["sensibilidad"], en_prueba["especificidad"]
for prevalencia, origen_dato in [(y[P].mean(), "la de este conjunto"), (0.05, "supuesto"), (0.01, "supuesto")]:
    vpp = S * prevalencia / (S * prevalencia + (1 - Esp) * (1 - prevalencia))
    print(f"Prevalencia {prevalencia * 100:4.1f} % ({origen_dato}): de cada 100 lesiones remitidas, {vpp * 100:.0f} serían melanoma")
'''),
("md", r'''
### La decisión en tres frases

Escríbanla para el coordinador del programa, que no sabe qué es una curva ROC. Una frase para lo que recomiendan, una para la evidencia y una para lo que puede salir mal.

1. **Recomendación:**
2. **Evidencia:**
3. **Riesgo:**

### 4.2 Bitácora de decisiones

| Decisión | Alternativa descartada | Por qué |
|---|---|---|
| Melanoma contra todo lo demás | Las siete clases | Es el diagnóstico que no se puede perder y da una decisión de dos salidas |
| Las 10.015 imágenes, con el atajo medido | Solo melanomas y nevus con histopatología (3.611 imágenes) | Se usa todo el dato; el atajo de `vidir_molemax` se mide en la sección 3.6 en vez de esconderlo |
| Fotos reducidas a 256 píxeles y recorte central de 224 | Resolución original (600 × 450) | Es la entrada que espera ResNet18 y cabe en un computador sin GPU |
| Red preentrenada como extractor fijo | Ajuste fino de la red | Corre en CPU en minutos; el costo es un AUC menor |
| Partición por lesión en tres tramos | Partición al azar por imagen | Las fotos de una lesión no son independientes; al azar el resultado se infla |
| Hiperparámetros fijos | Búsqueda en validación | Alcanza el tiempo de clase; queda como mejora |
| Decidir con el modelo que solo ve la foto | Modelo de foto y planilla | Permite preguntar en qué región de la imagen se apoya; el combinado queda como ejercicio |
| Línea base con edad, sexo y sitio | Línea base de azar | Obliga a la foto a aportar algo que la planilla no tenga |
| Umbral por sensibilidad exigida, escogido en validación | Umbral de 0,5 | El costo de un melanoma perdido no es el de una remisión de más |
| *Bootstrap* por lesión | *Bootstrap* por imagen | La unidad independiente es la lesión |

### 4.3 Riesgos y mantenimiento

El dato es de personas. **Preguntas.** Respondan en dos o tres líneas cada una.

- El conjunto viene de una clínica de Viena y un consultorio de Queensland y no registra el tono de piel. ¿Qué habría que medir antes de usar este filtro en un puesto de salud de Caldas? **Mi respuesta:**
- Las características delatan la cámara. ¿Qué harían el día que el programa cambie de dermatoscopio? **Mi respuesta:**
- Un filtro con sensibilidad de 0,90 deja pasar uno de cada diez melanomas. ¿Quién responde por ese paciente, y cómo se le explica a quien usa el filtro que un «no se remite» no es un diagnóstico? **Mi respuesta:**
- La licencia del dato es CC BY-NC 4.0. ¿Qué les permite y qué les prohíbe? **Mi respuesta:**

### 4.4 Cambien una línea

Vuelvan a la celda del comienzo donde dice `SENSIBILIDAD = 0.90`, pongan `SENSIBILIDAD = 0.95` y corran todo de nuevo con *Entorno de ejecución*, *Ejecutar todo*. Las características ya están guardadas, así que la segunda corrida es rápida. Llenen la tabla con sus dos corridas.

| En la prueba | $S=0{,}90$ | $S=0{,}95$ |
|---|---|---|
| Umbral escogido en validación | | |
| Sensibilidad | | |
| Especificidad | | |
| Lesiones remitidas por cada 100 | | |
| Imágenes de melanoma sin remitir | | |

Con la tabla llena, respondan en tres líneas: ¿cuántas remisiones adicionales cuesta cada melanoma adicional que se atrapa? ¿Se lo recomendarían al programa? **Mi respuesta:**
'''),
]
