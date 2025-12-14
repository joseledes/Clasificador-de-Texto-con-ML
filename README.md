
## Clasificador de Texto con ML
## Trabajo Final de Programación I - Carrera de Ciencia de Datos

Este proyecto implementa un sistema básico de "Clasificación de Texto" utilizando técnicas de Machine Learning (ML) y Procesamiento de Lenguaje Natural (NLP). El objetivo es clasificar reseñas de productos como **Positivas** o **Negativas** mediante una interfaz de consola interactiva.

## Características

* Preprocesamiento de texto: Tokenización, eliminación de puntuación, conversión a minúsculas, eliminación de *stopwords* y *stemming* (SnowballStemmer) para español.
* Modelo: Regresión Logística entrenada con un dataset balanceado generado por Gemini.
* Interfaz: Consola interactiva para probar frases en tiempo real.

## 🛠️ Tecnologías

* NLTK (Natural Language)
* Scikit-learn
* Pandas

## Instalación

1.  Clona este repositorio o descarga los archivos.
2.  Instala las dependencias:
    ```bash
    pip install -r requirements.txt
    ```

## 📂 Estructura del Proyecto

* `main.py`: Punto de entrada. Carga el modelo y permite al usuario ingresar reseñas.
* `model_trainer.py`: Genera el dataset, entrena el modelo y muestra métricas de precisión.
* `text_preprocessor.py`: Módulo auxiliar para la limpieza y normalización del texto.

## ▶Ejecución

Ejecuta el archivo principal:


python main.py
