INTEGRANTE:
JUAN DAVID PEÑA DE LA TORRE


###Clasificación de Flores Iris – Proyecto Final Minería de Datos###

Este proyecto implementa un modelo de clasificación para predecir la especie de una flor Iris utilizando cuatro características:

Longitud del sépalo

Ancho del sépalo

Longitud del pétalo

Ancho del pétalo

El objetivo es aplicar un pipeline de minería de datos completo y presentar los resultados en un dashboard interactivo con Streamlit.

-----Tecnologías utilizadas-------

Python

Streamlit

Scikit-Learn

Pandas

Plotly

----- Archivos incluidos-----

proyecto_final.py – Aplicación principal en Streamlit

requirements.txt – Dependencias del proyecto

README.md – Explicación general e instrucciones

----¿Cómo ejecutar el proyecto?----
1. (Opcional) Crear entorno virtual
python -m venv .venv

2. Activarlo

Windows:

.\.venv\Scripts\activate

3. Instalar dependencias
pip install -r requirements.txt

4. Ejecutar la app
streamlit run proyecto_final.py

-----Funcionalidades del Dashboard-----

Visualización del dataset original

Entrenamiento del modelo KNN

Métricas del modelo: Accuracy, Precision, Recall y F1

Panel para ingresar medidas y obtener una predicción

Gráfico 3D mostrando la posición de la flor predicha

Histogramas adicionales
