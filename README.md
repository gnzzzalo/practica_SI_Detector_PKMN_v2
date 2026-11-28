# Detector de Pokémon · Normal o Shiny

Clasificador de imágenes en Python que identifica a los **151 Pokémon de la primera generación** y predice si el ejemplar es **Normal** o **Shiny** (variocolor). El programa se maneja desde un menú en la terminal. Para probarlo, basta con indicar una carpeta de imágenes y disponer del modelo entrenado y su archivo de clases.

## Instalación en Windows

Abre PowerShell en la carpeta que contiene `main.py`. Crea un entorno virtual e instala las dependencias:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tensorflow keras opencv-python numpy pandas scikit-learn
```

Inicia el menú desde esa misma carpeta:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Predecir una carpeta de imágenes

1. Coloca `modelo_pokemon_nuevo.keras` y `clases_pokemon_nuevo.json` junto a `main.py`. Ambos se generan al completar el entrenamiento con la opción **3**.
2. Elige la opción **5** e introduce la ruta de una carpeta que contenga directamente las imágenes. Por ejemplo, `.\imagenes_demo`. Se admiten archivos JPG, JPEG y PNG.
3. El programa recorre los archivos en orden alfabético. OpenCV muestra cada imagen durante **3 segundos** y la terminal indica la especie y la variante predichas.

Ejemplo de salida:

```text
[1/2] imagen_01.png → Pikachu (Shiny)
[2/2] imagen_02.jpg → Squirtle (Normal)
```

## Entrenar con un dataset propio

Organiza los originales siguiendo el patrón `PokemonData/Entrenamiento/<Pokémon>/<variante>/`. El entrenador espera **151 carpetas de especies**, cada una con sus subcarpetas `Normal` y `Shiny`. Estos son dos ejemplos de rutas:

```text
PokemonData/Entrenamiento/Pikachu/Normal/pikachu_01.png
PokemonData/Entrenamiento/Pikachu/Shiny/pikachu_02.png
```

| Opción | Acción |
| --- | --- |
| **1 · Dividir** | Mueve aproximadamente el 15 % de las imágenes de cada especie y variante a `Validacion`, otro 15 % a `Pruebas` y deja el 70 % en `Entrenamiento`. |
| **2 · Restaurar** | Devuelve las imágenes de validación y pruebas a entrenamiento y **elimina los archivos cuyo nombre empieza por `aumentada_`**. |
| **3 · Entrenar** | Ajusta el modelo con `Entrenamiento`, comprueba la pérdida en `Validacion` al final de cada época y guarda el modelo y la lista ordenada de clases. |
| **4 · Evaluar** | Evalúa el modelo guardado con `Pruebas` e informa del porcentaje de aciertos para la especie y para la variante por separado. |
| **5 · Predecir** | Clasifica las imágenes de la carpeta indicada. Para esta opción sirven imágenes sin etiquetar. |

Para un primer entrenamiento, sigue el orden **1 → 3 → 4**. Ejecuta la opción **1** una sola vez por reparto: mueve archivos en disco y, si la repites, vuelve a repartir las imágenes restantes. Si el dataset ya está dividido, puedes empezar directamente por la opción **3**.

## Cómo se obtiene una predicción

El modelo combina tres entradas para cada imagen:

| Entrada | Cómo se obtiene |
| --- | --- |
| Imagen de 128 × 128 píxeles y 3 canales | MobileNetV2, con pesos de ImageNet congelados, extrae las características visuales. |
| Histograma de contornos de 7 valores | Se aplica Canny a la imagen en escala de grises y se calcula un histograma del mapa de bordes. |
| Histograma de color de 512 valores | Se agrupan los colores en 8 intervalos por canal, lo que da 8 × 8 × 8 combinaciones. |

Las tres entradas se combinan para producir dos salidas: `pokemon_output` elige entre 151 especies y `tipo_output` entre Normal y Shiny. El archivo JSON conserva la correspondencia entre cada índice de la primera salida y el nombre del Pokémon.

El entrenamiento usa lotes de **16 imágenes** y un máximo de **20 épocas**. Si la pérdida de validación deja de mejorar durante **3 épocas**, se detiene y recupera los pesos de la mejor época según esa medida.
