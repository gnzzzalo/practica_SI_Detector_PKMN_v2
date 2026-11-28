from dataset.preparar_dataset import procesar_imagenes
from dataset.dividir_dataset import distribuir_imagenes
from dataset.Mover_a_entrenamiento import mover_a_entrenamiento
from modelo.entrenar_modelo import entrenar_modelo
from modelo.evaluar_modelo import evaluar_modelo
from modelo.predecir import predecir
import time

def main():
    

    print("Selecciona una acción:")
    print("1. Dividir dataset en Entrenamiento, Validación y Pruebas")
    print("2. Restaurar dataset (mover a Entrenamiento y eliminar aumentadas)")
    print("3. Entrenar el modelo")
    print("4. Evaluar el modelo")
    print("5. Predecir una imagen")

    opcion = input("Ingrese el número de la acción: ")

    if opcion == "1":
        print("Dividiendo imágenes en Entrenamiento, Validación y Pruebas...")
        distribuir_imagenes()
    elif opcion == "2":
        print("Restaurando dataset...")
        mover_a_entrenamiento()
    elif opcion == "3":
        print("Entrenando modelo...")
        entrenar_modelo()
    elif opcion == "4":
        print("Evaluando modelo...")
        evaluar_modelo()
    elif opcion == "5":
        ruta_imagen = input("Ingrese la ruta de la imagen para predecir: ")
        predecir(ruta_imagen)
    else:
        print("Opción no válida.")

if __name__ == "__main__":
    while True:
        main()
        continuar = input("¿Desea realizar otra acción? (s/n): ")
        if continuar.lower() == "n":
            break