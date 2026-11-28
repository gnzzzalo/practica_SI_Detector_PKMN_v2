import json
import numpy as np

from keras.models import load_model
from modelo.generar_caracteristicas import generar_caracteristicas
from keras.utils import to_categorical

def evaluar_modelo():
    
    print("Cargando modelo...")
    model = load_model("modelo_pokemon_nuevo.keras")
    
    test_path = "./PokemonData/Pruebas"

    print("Generando características de pruebas...")
    caracteristicas = generar_caracteristicas(test_path)

    with open("clases_pokemon_nuevo.json", encoding="utf-8") as archivo:
        unique_pokemon = json.load(archivo)
    pokemon_to_index = {name: idx for idx, name in enumerate(unique_pokemon)}
    caracteristicas["pokemon_idx"] = caracteristicas["pokemon"].map(pokemon_to_index)

    print("Convirtiendo etiquetas...")
    y_pokemon = to_categorical(caracteristicas["pokemon_idx"], num_classes=len(unique_pokemon))
    y_tipo = to_categorical(caracteristicas["tipo"].map({"Normal": 0, "Shiny": 1}), num_classes=2)

    print("Preparando datos...")
    X_imagenes = np.array(caracteristicas["imagen"].tolist())
    X_forma = np.array(caracteristicas["contorno"].tolist())
    X_color = np.array(caracteristicas["color"].tolist())

    print("Evaluando modelo...")
    resultados = model.evaluate(
        [X_imagenes, X_forma, X_color],
        {"pokemon_output": y_pokemon, "tipo_output": y_tipo},
        batch_size=32
    )

    print(f"Pérdida total: {resultados[0]}")
    print(f"Precisión en pruebas (Pokémon): {resultados[3] * 100:.2f}%")
    print(f"Precisión en pruebas (Tipo): {resultados[4] * 100:.2f}%")
