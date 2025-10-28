# Práctica 1: Sistema de Representación Mixto (ML3)

Este proyecto implementa un sistema híbrido que combina autoencoders y algoritmos de variedades (Manifold Learning) para la reducción de dimensionalidad.

## Resultados

Los resultados finales, incluyendo todas las gráficas y el análisis , se pueden consultar directamente en el PDF de la memoria: **`ML3_P1.pdf`**.

## Instalación

1.  Clonar el repositorio:
    ```bash
    git clone [https://github.com/JorgeCM2004/Machine_Learning_III_Practica1.git](https://github.com/JorgeCM2004/Machine_Learning_III_Practica1.git)
    cd Machine_Learning_III_Practica1
    ```
2.  Crear y activar un entorno virtual:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```
3.  Instalar las dependencias (Nota: PyTorch puede requerir una instalación manual primero si falla):
    ```bash
    pip install -r requirements.txt
    ```

## Uso

**⚠️ ¡Importante: Configurar Kaggle!**

El script `Dataset_Downloader` descarga los datasets desde KaggleHub. Para que esto funcione, es **imprescindible** tener los tokens de la API de Kaggle (el archivo `kaggle.json`) configurados en tu ordenador.

1.  **Ejecutar los Experimentos:**
    Los experimentos se ejecutan usando `pytest`. Esto generará las gráficas en la carpeta `output/`.
    ```bash
    pytest
    ```
