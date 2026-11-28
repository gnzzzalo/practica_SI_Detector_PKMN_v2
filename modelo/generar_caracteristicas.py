import cv2
import os
import numpy as np
import pandas as pd

def generar_caracteristicas(base_path):
    data = []

    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(root, file)
                try:
                    print(f"Procesando {img_path}")
                    imagen, contorno_hist, color_hist = procesar_imagen_para_modelo(img_path)
                    # Etiquetas
                    pokemon = os.path.basename(os.path.dirname(os.path.dirname(img_path)))
                    tipo = os.path.basename(os.path.dirname(img_path))
                    if tipo not in ["Normal", "Shiny"]:
                        tipo = np.nan

                    data.append({
                        "imagen": imagen,
                        "contorno": contorno_hist,
                        "color": color_hist,
                        "pokemon": pokemon,
                        "tipo": tipo
                    })
                except Exception as e:
                    print(f"Error procesando {img_path}: {e}")

    caracteristicas = pd.DataFrame(data)

    caracteristicas.dropna(inplace=True)

    return caracteristicas
