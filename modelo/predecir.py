import json
import time
from pathlib import Path

import cv2
import numpy as np
from keras.models import load_model

from modelo.generar_caracteristicas import procesar_imagen_para_modelo


RUTA_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_MODELO = RUTA_PROYECTO / "modelo_pokemon_nuevo.keras"
RUTA_CLASES = RUTA_PROYECTO / "clases_pokemon_nuevo.json"

EXTENSIONES = {".jpg", ".jpeg", ".png"}
TIPOS = ["Normal", "Shiny"]
PAUSA_SEGUNDOS = 3


def predecir(ruta_carpeta):
    
    ruta = ruta_carpeta.strip().strip('"')
    if not ruta or not Path(ruta).is_dir():
        print(f"Carpeta no válida: {ruta}")
        return

    imagenes = sorted(
        (
            archivo for archivo in Path(ruta).iterdir()
            if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES
        ),
        key=lambda archivo: archivo.name.casefold(),
    )

    if not imagenes:
        print("La carpeta no contiene imágenes JPG, JPEG o PNG.")
        return

    print("Cargando modelo...")
    modelo = load_model(RUTA_MODELO, compile=False)

    with RUTA_CLASES.open(encoding="utf-8") as archivo:
        clases_pokemon = json.load(archivo)

    print(f"Imágenes encontradas: {len(imagenes)}")

    try:
        for numero, ruta_imagen in enumerate(imagenes, start=1):
            original = cv2.imread(str(ruta_imagen))
            if original is None:
                print(f"No se pudo leer {ruta_imagen.name}. Se omite.")
                continue

            imagen, contorno, color = procesar_imagen_para_modelo(ruta_imagen)

            entradas = {
                "imagen_input": np.expand_dims(imagen, axis=0),
                "contorno_input": np.expand_dims(contorno, axis=0),
                "color_input": np.expand_dims(color, axis=0),
            }

            salidas = modelo.predict(entradas, verbose=0)
            if not isinstance(salidas, dict):
                salidas = dict(zip(modelo.output_names, salidas))

            indice_pokemon = np.argmax(salidas["pokemon_output"][0])
            indice_tipo = np.argmax(salidas["tipo_output"][0])

            print(f"[{numero}/{len(imagenes)}] {ruta_imagen.name} → "f"{clases_pokemon[indice_pokemon]} ({TIPOS[indice_tipo]})"
            )

            cv2.imshow("Imagen a analizar", original)

            # Mantiene la ventana activa durante los 3 segundos de pausa.
            fin_pausa = time.monotonic() + PAUSA_SEGUNDOS
            while time.monotonic() < fin_pausa:
                cv2.waitKey(50)
    finally:
        cv2.destroyAllWindows()