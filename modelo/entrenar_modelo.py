import json
import math
from pathlib import Path

import numpy as np
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from keras.utils import Sequence

from modelo.construir_modelo import construir_modelo
from modelo.generar_caracteristicas import procesar_imagen_para_modelo


RUTA_DATASET = Path("PokemonData")
RUTA_ENTRENAMIENTO = RUTA_DATASET / "Entrenamiento"
RUTA_VALIDACION = RUTA_DATASET / "Validacion"

RUTA_MODELO = Path("modelo_pokemon_nuevo.keras")
RUTA_CLASES = Path("clases_pokemon_nuevo.json")

TAMANO_LOTE = 16
EPOCAS = 20

EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png"}
TIPOS = {"Normal": 0, "Shiny": 1}


def obtener_clases(ruta_entrenamiento):
    """
    Obtiene los nombres de los Pokémon en orden alfabético.
    """
    clases = sorted(
        carpeta.name
        for carpeta in ruta_entrenamiento.iterdir()
        if carpeta.is_dir()
    )

    if len(clases) != 151:
        raise ValueError(
            f"Se esperaban 151 carpetas de Pokémon en {ruta_entrenamiento}, "
            f"pero se encontraron {len(clases)}."
        )

    return clases


def obtener_imagenes(ruta_conjunto, clases):
    """
    Obtiene las rutas y etiquetas de las imágenes de un conjunto.
    """
    pokemon_a_indice = {
        nombre: indice
        for indice, nombre in enumerate(clases)
    }

    carpetas_existentes = {
        carpeta.name
        for carpeta in ruta_conjunto.iterdir()
        if carpeta.is_dir()
    }

    clases_desconocidas = carpetas_existentes - set(clases)

    if clases_desconocidas:
        raise ValueError(
            f"Hay carpetas sin correspondencia en entrenamiento: "
            f"{sorted(clases_desconocidas)}"
        )

    ejemplos = []

    for pokemon in clases:
        for tipo, indice_tipo in TIPOS.items():
            carpeta = ruta_conjunto / pokemon / tipo

            if not carpeta.is_dir():
                raise FileNotFoundError(
                    f"No existe la carpeta: {carpeta}"
                )

            imagenes = sorted(
                archivo
                for archivo in carpeta.iterdir()
                if archivo.is_file()
                and archivo.suffix.lower() in EXTENSIONES_IMAGEN
            )

            if not imagenes:
                raise ValueError(
                    f"No hay imágenes en: {carpeta}"
                )

            for imagen in imagenes:
                ejemplos.append(
                    (
                        imagen,
                        pokemon_a_indice[pokemon],
                        indice_tipo,
                    )
                )

    return ejemplos


class GeneradorPokemon(Sequence):
    """
    Carga y procesa imágenes por lotes para reducir el uso de memoria.
    """

    def __init__(
        self,
        ejemplos,
        numero_clases,
        tamano_lote=16,
        mezclar=False,
    ):
        super().__init__()

        self.ejemplos = ejemplos
        self.numero_clases = numero_clases
        self.tamano_lote = tamano_lote
        self.mezclar = mezclar

        self.indices = np.arange(len(self.ejemplos))

        if self.mezclar:
            np.random.shuffle(self.indices)

    def __len__(self):
        return math.ceil(len(self.ejemplos) / self.tamano_lote)

    def __getitem__(self, indice_lote):
        inicio = indice_lote * self.tamano_lote
        fin = inicio + self.tamano_lote
        indices_lote = self.indices[inicio:fin]

        imagenes = []
        contornos = []
        colores = []
        etiquetas_pokemon = []
        etiquetas_tipo = []

        for indice in indices_lote:
            ruta_imagen, indice_pokemon, indice_tipo = self.ejemplos[indice]

            imagen, contorno, color = procesar_imagen_para_modelo(
                ruta_imagen
            )

            imagenes.append(imagen)
            contornos.append(contorno)
            colores.append(color)
            etiquetas_pokemon.append(indice_pokemon)
            etiquetas_tipo.append(indice_tipo)

        imagenes = np.asarray(imagenes, dtype=np.float32)
        contornos = np.asarray(contornos, dtype=np.float32)
        colores = np.asarray(colores, dtype=np.float32)

        pokemon_one_hot = np.eye(
            self.numero_clases,
            dtype=np.float32,
        )[etiquetas_pokemon]

        tipo_one_hot = np.eye(
            len(TIPOS),
            dtype=np.float32,
        )[etiquetas_tipo]

        entradas = {
            "imagen_input": imagenes,
            "contorno_input": contornos,
            "color_input": colores,
        }

        salidas = {
            "pokemon_output": pokemon_one_hot,
            "tipo_output": tipo_one_hot,
        }

        return entradas, salidas

    def on_epoch_end(self):
        if self.mezclar:
            np.random.shuffle(self.indices)


def entrenar_modelo():
    if not RUTA_ENTRENAMIENTO.is_dir():
        raise FileNotFoundError(
            f"No existe la carpeta: {RUTA_ENTRENAMIENTO}"
        )

    if not RUTA_VALIDACION.is_dir():
        raise FileNotFoundError(
            f"No existe la carpeta: {RUTA_VALIDACION}"
        )

    print("Comprobando clases e imágenes...")

    clases = obtener_clases(RUTA_ENTRENAMIENTO)

    ejemplos_entrenamiento = obtener_imagenes(
        RUTA_ENTRENAMIENTO,
        clases,
    )

    ejemplos_validacion = obtener_imagenes(
        RUTA_VALIDACION,
        clases,
    )

    print(f"Pokémon: {len(clases)}")
    print(f"Imágenes de entrenamiento: {len(ejemplos_entrenamiento)}")
    print(f"Imágenes de validación: {len(ejemplos_validacion)}")

    generador_entrenamiento = GeneradorPokemon(
        ejemplos_entrenamiento,
        numero_clases=len(clases),
        tamano_lote=TAMANO_LOTE,
        mezclar=True,
    )

    generador_validacion = GeneradorPokemon(
        ejemplos_validacion,
        numero_clases=len(clases),
        tamano_lote=TAMANO_LOTE,
        mezclar=False,
    )

    print("Construyendo el modelo...")

    modelo = construir_modelo()

    modelo.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss={
            "pokemon_output": "categorical_crossentropy",
            "tipo_output": "categorical_crossentropy",
        },
        metrics={
            "pokemon_output": "accuracy",
            "tipo_output": "accuracy",
        },
    )

    parada_temprana = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    print("Iniciando entrenamiento...")

    modelo.fit(
        generador_entrenamiento,
        validation_data=generador_validacion,
        epochs=EPOCAS,
        callbacks=[parada_temprana],
    )

    modelo.save(RUTA_MODELO)

    with RUTA_CLASES.open("w", encoding="utf-8") as archivo:
        json.dump(
            clases,
            archivo,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Modelo guardado en: {RUTA_MODELO}")
    print(f"Clases guardadas en: {RUTA_CLASES}")