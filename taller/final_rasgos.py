"""Extracción de variables ya hecha para dos mundos del proyecto final: Radiografías y Soplos.

En esos dos mundos el dato crudo es una imagen o un audio. Estas funciones los convierten
en una tabla de números, para que el proyecto se vaya en el problema y no en la plomería.

    from taller.final_rasgos import rasgos_radiografias, rasgos_soplos
    X = rasgos_radiografias(radiografias)      # matriz (placas, 512)
    audio = rasgos_soplos(soplos)              # tabla con una fila por grabación

Las dos guardan su resultado en `datos/cache/` y lo reutilizan. Las de las radiografías
vienen además calculadas en `datos/rasgos/`, porque pasar las 5.856 placas por la red
tarda varios minutos sin GPU.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .clase05_imagenes import CACHE, guardar_rasgos, imagenes, rasgos_guardados


# --------------------------------------------------------------- Radiografías
def rasgos_radiografias(tabla: pd.DataFrame, lote: int = 64) -> np.ndarray:
    """Pasa cada placa por ResNet18 preentrenada en ImageNet y devuelve 512 números por placa.

    Las filas salen en el orden de `tabla`. La red se usa como extractor fijo: se le quita
    la última capa y no se entrena nada. Cada placa se lleva entera a 224 por 224 píxeles,
    sin recortar los bordes, y se normaliza con los promedios de ImageNet.
    """
    archivos = tabla["archivo"].astype(str).tolist()
    X = rasgos_guardados("radiografias_resnet18", len(archivos), ids=archivos)
    if X is not None:
        return X.astype("float32")

    import torch
    import torchvision
    from PIL import Image

    carpeta = imagenes("radiografias", archivos)
    pesos = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    red = torchvision.models.resnet18(weights=pesos, progress=False)
    red.fc = torch.nn.Identity()
    red.eval()
    preparar = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    inicio, partes = time.time(), []
    with torch.no_grad():
        for i in range(0, len(archivos), lote):
            fotos = torch.stack([preparar(Image.open(carpeta / a).convert("RGB")) for a in archivos[i:i + lote]])
            partes.append(red(fotos).numpy())
            if (i // lote) % 20 == 0:
                print(f"   {i} de {len(archivos)} placas ({time.time() - inicio:.0f} s)", flush=True)
    X = np.concatenate(partes).astype("float32")
    guardar_rasgos("radiografias_resnet18", X)
    return X


# ---------------------------------------------------------------------- Soplos
def _resumen_audio(onda: np.ndarray, fs: int) -> dict:
    """Variables de una grabación: MFCC resumidos, energía por banda y medidas generales."""
    import librosa

    S = librosa.feature.melspectrogram(y=onda, sr=fs, n_fft=512, hop_length=128, n_mels=40, fmin=20, fmax=fs / 2)
    L = librosa.power_to_db(S + 1e-10)
    M = librosa.feature.mfcc(S=L, n_mfcc=20)
    fila = {}
    for k in range(20):
        fila[f"mfcc_media_{k}"] = float(M[k].mean())
        fila[f"mfcc_desv_{k}"] = float(M[k].std())
        fila[f"mfcc_cambio_{k}"] = float(np.diff(M[k]).std())
    bandas = L.reshape(8, 5, -1).mean(axis=1)            # 40 bandas mel agrupadas en 8
    for k in range(8):
        fila[f"banda_media_{k}"] = float(bandas[k].mean())
        fila[f"banda_desv_{k}"] = float(bandas[k].std())
    fila["rms_media"] = float(librosa.feature.rms(y=onda, frame_length=512, hop_length=128).mean())
    fila["centroide_media"] = float(librosa.feature.spectral_centroid(y=onda, sr=fs, n_fft=512, hop_length=128).mean())
    fila["cruces_cero"] = float(librosa.feature.zero_crossing_rate(onda, frame_length=512, hop_length=128).mean())
    return fila


def rasgos_soplos(tabla: pd.DataFrame) -> pd.DataFrame:
    """Una fila por grabación, con el paciente, el punto del pecho y 79 variables del audio.

    `tabla` es la de `descargar("soplos")`: un paciente por fila, con la columna
    `grabaciones`. Cada .wav se lee a su frecuencia original (4.000 muestras por segundo),
    sin remuestrear. Las variables son la media, la desviación y la desviación del
    cambio de 20 coeficientes MFCC, el promedio y la desviación de la energía en 8 bandas,
    y tres medidas generales: energía, centroide espectral y cruces por cero.
    """
    import soundfile as sf

    archivo = CACHE / "soplos_rasgos.csv.gz"
    grabaciones = [(int(p), g) for p, gs in zip(tabla["Patient ID"], tabla["grabaciones"]) for g in str(gs).split("+")]
    if archivo.exists():
        guardado = pd.read_csv(archivo)
        if guardado["grabacion"].tolist() == [g for _, g in grabaciones]:
            print(f"[soplos] Variables del audio ya calculadas en esta sesión: {guardado.shape}.")
            return guardado
    carpeta = CACHE / "soplos"
    faltan = [g for _, g in grabaciones if not (carpeta / f"{g}.wav").exists()]
    if faltan:
        raise RuntimeError(f"Faltan {len(faltan)} grabaciones en {carpeta}, por ejemplo {faltan[:3]}. "
                           f"Corre descargar(\"soplos\", forzar=True) con buena conexión.")
    inicio, filas = time.time(), []
    for i, (paciente, grabacion) in enumerate(grabaciones):
        onda, fs = sf.read(carpeta / f"{grabacion}.wav", dtype="float32")
        filas.append({"paciente": paciente, "grabacion": grabacion, "ubicacion": grabacion.split("_")[1],
                      "segundos": round(len(onda) / fs, 2), **_resumen_audio(onda, fs)})
        if i % 500 == 0:
            print(f"   {i} de {len(grabaciones)} grabaciones ({time.time() - inicio:.0f} s)", flush=True)
    resultado = pd.DataFrame(filas)
    resultado.to_csv(archivo, index=False)
    return resultado
