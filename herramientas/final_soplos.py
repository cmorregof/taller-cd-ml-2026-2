"""Mundo 7 del proyecto final: Soplos."""
from final_molde import del_enunciado

SOPLOS = dict(
    **del_enunciado(7),
    archivo="p07_soplos",
    titulo="Soplos",
    objetivo="Clasificar pacientes a partir de varias grabaciones de audio cada uno, con una partición por persona y una regla de remisión que pese los dos errores.",
    enfoque="Machine Learning, clasificación de señales de audio.",
    fuente="El conjunto lo publican Oliveira y colaboradores en [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/). Lee la página del conjunto, en especial la descripción de las columnas de `training_data.csv` y lo que dice de las dos campañas de tamizaje.",
    carga='''
soplos = descargar("soplos")
print("Pacientes:", len(soplos), "| columnas:", list(soplos.columns))
soplos[["Patient ID", "Recording locations:", "Age", "Sex", "Murmur", "Outcome", "Campaign", "grabaciones"]].head(3)
''',
    vistazo_md="La tabla tiene un paciente por fila y los audios quedaron en `datos/cache/soplos/`. Primero se mira la respuesta y se comprueba con los datos por qué las columnas del soplo están prohibidas. Después se revisa la columna `Additional ID`. Las filas que la tienen forman parejas que se señalan entre sí, con un identificador en cada campaña, y aquí se tratan como un mismo niño. En una de cada cinco parejas la anotación del soplo cambia de una campaña a otra, y por eso las dos filas van siempre a la misma parte de la partición. Al final, la función `rasgos_soplos` convierte cada grabación en 79 números. Tarda un par de minutos la primera vez.",
    vistazo='''
from taller.final_rasgos import rasgos_soplos
import soundfile as sf

print("Soplo (Murmur):")
print(soplos["Murmur"].value_counts().to_string())
print("\\nLas columnas que describen el soplo solo se llenan cuando hay soplo:")
display(pd.crosstab(soplos["Murmur"], soplos["Murmur locations"].notna().rename("tiene ubicación del soplo")))

dobles = soplos[soplos["Additional ID"].notna()]
pareja = soplos.set_index("Patient ID").loc[dobles["Additional ID"].astype(int)]
print(f"Filas con un segundo identificador (Additional ID): {len(dobles)}")
print(f"  el otro identificador también señala a esta fila: {(pareja['Additional ID'].to_numpy() == dobles['Patient ID'].to_numpy()).mean():.0%}")
print(f"  las dos filas son de campañas distintas: {(pareja['Campaign'].to_numpy() != dobles['Campaign'].to_numpy()).mean():.0%}")
print(f"  las dos filas tienen la misma respuesta de soplo: {(pareja['Murmur'].to_numpy() == dobles['Murmur'].to_numpy()).mean():.0%}")

audio = rasgos_soplos(soplos)
print(f"\\nVariables del audio: {audio.shape[0]} grabaciones y {audio.shape[1] - 4} variables por grabación")
print("Grabaciones por punto del pecho:", audio["ubicacion"].value_counts().to_dict())

fig, ejes = plt.subplots(1, 3, figsize=(15, 3.6))
for eje, clase in zip(ejes[:2], ["Absent", "Present"]):
    paciente = soplos.loc[soplos["Murmur"] == clase, "Patient ID"].iloc[0]
    grabacion = audio.loc[audio["paciente"] == paciente, "grabacion"].iloc[0]
    onda, fs = sf.read(raiz / "datos" / "cache" / "soplos" / f"{grabacion}.wav")
    eje.plot(np.arange(4 * fs) / fs, onda[:4 * fs], lw=0.4)
    eje.set(title=f"{grabacion}: soplo {'ausente' if clase == 'Absent' else 'presente'}", xlabel="segundos")
ejes[2].hist(audio["segundos"], bins=40)
ejes[2].set(title="Duración de las grabaciones", xlabel="segundos", ylabel="grabaciones")
plt.tight_layout(); plt.show()
''',
    base_md="La respuesta es por paciente: soplo presente o ausente. Los pacientes con soplo `Unknown` quedan aparte, porque no tienen respuesta. La lista `PROHIBIDAS` reúne lo que no puede entrar al modelo: las columnas del soplo, que solo se llenan cuando hay soplo, y `Outcome`, que es el diagnóstico del cardiólogo y sale de la misma valoración clínica. La partición es 60, 20 y 20 por ciento por persona: los dos identificadores de un mismo niño cuentan como una sola persona y caen en la misma parte. Como en un tamizaje importan los dos errores, se reportan la sensibilidad (de los niños con soplo, cuántos se remiten) y la especificidad (de los niños sin soplo, cuántos no se remiten). Hay dos líneas base. «No remitir a nadie» tiene sensibilidad cero. La otra es una regla con una sola variable del audio, promediada sobre las grabaciones del paciente, con la variable y el umbral que mejor separan en entrenamiento.",
    base='''
from sklearn.model_selection import GroupShuffleSplit

PROHIBIDAS = ["Murmur", "Murmur locations", "Most audible location", "Outcome",
              *[c for c in soplos.columns if c.startswith(("Systolic murmur", "Diastolic murmur"))]]

pacientes = soplos[soplos["Murmur"] != "Unknown"].copy()
pacientes["soplo"] = (pacientes["Murmur"] == "Present").astype(int)
pacientes["persona"] = np.minimum(pacientes["Patient ID"], pacientes["Additional ID"].fillna(np.inf)).astype(int)

primera = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=2026)
i_ent, i_resto = next(primera.split(pacientes, groups=pacientes["persona"]))
resto = pacientes.iloc[i_resto]
i_val, i_pru = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=2026).split(resto, groups=resto["persona"]))
partes = {"entrenamiento": pacientes.iloc[i_ent], "validación": resto.iloc[i_val], "prueba": resto.iloc[i_pru]}
assert not set(partes["entrenamiento"]["persona"]) & set(partes["prueba"]["persona"]), "una persona quedó en dos partes"
print({n: len(t) for n, t in partes.items()}, "| con soplo Unknown, aparte:", (soplos["Murmur"] == "Unknown").sum())

# Línea base 2: una variable del audio promediada por paciente, con la variable y el umbral escogidos en entrenamiento.
variables = [c for c in audio.columns if c not in ("paciente", "grabacion", "ubicacion", "segundos")]
por_paciente = audio.groupby("paciente")[variables].mean()

def medidas(real, remitir):
    real, remitir = np.asarray(real), np.asarray(remitir)
    sens, espe = remitir[real == 1].mean() * 100, (1 - remitir[real == 0]).mean() * 100
    return {"sensibilidad": round(sens, 1), "especificidad": round(espe, 1), "exactitud balanceada": round((sens + espe) / 2, 1)}

ent = partes["entrenamiento"]
mejor = (0, None, None, None)
for v in variables:
    x = por_paciente.loc[ent["Patient ID"], v].to_numpy()
    for u in np.quantile(x, np.linspace(0.05, 0.95, 19)):
        for signo in (1, -1):
            puntaje = medidas(ent["soplo"], signo * x > signo * u)["exactitud balanceada"]
            if puntaje > mejor[0]:
                mejor = (puntaje, v, u, signo)
_, variable, umbral, signo = mejor
print(f"Regla escogida en entrenamiento: remitir si {variable} {'>' if signo == 1 else '<'} {umbral:.3f}")

filas = {}
for nombre, t in partes.items():
    x = por_paciente.loc[t["Patient ID"], variable].to_numpy()
    filas[(nombre, "no remitir a nadie")] = medidas(t["soplo"], np.zeros(len(t), dtype=bool))
    filas[(nombre, "regla de una variable")] = medidas(t["soplo"], signo * x > signo * umbral)
display(pd.DataFrame(filas).T)
''',
)
