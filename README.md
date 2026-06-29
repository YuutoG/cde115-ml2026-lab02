# Sistema de Predicción y Alerta Temprana de Factores de Riesgo en Adolescentes Salvadoreños

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-yellow.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Optimized-green.svg)
![Universidad de El Salvador](https://img.shields.io/badge/UES-Ingenier%C3%ADa_de_Sistemas-red.svg)

## Resumen del Proyecto

[![Leer Reporte IEEE](https://img.shields.io/badge/📄_Leer_Documento_IEEE-PDF-blueviolet?style=for-the-badge)](Paper_IEEE.pdf)

[![Abrir Notebook](https://img.shields.io/badge/💻_Explorar_Jupyter_Notebook-ipynb-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](notebook.ipynb)

Este proyecto implementa un *pipeline* de Machine Learning de extremo a extremo diseñado para extraer inteligencia clínica y sociológica de la **Encuesta Global de Salud Escolar (GSHS) 2013 - El Salvador**. El objetivo principal es dotar al Ministerio de Salud (MINSAL) y al sistema educativo nacional de herramientas analíticas para abordar dos problemáticas críticas en la adolescencia:

* **Tarea A (Salud Física):** Estimación del Índice de Masa Corporal (IMC) basada en factores conductuales.
* **Tarea B (Salud Mental):** Detección temprana de riesgo de ideación suicida mediante un sistema de alerta temprana, mitigando el desbalance de clases severo con SMOTE y optimizando hiperparámetros.

## Autores e Institución
* **Carlos David Ascencio Abarca** (AA15009)
* **Eduardo David Rodríguez Ventura** (RV15001)
* **Institución:** Escuela de Ingeniería de Sistemas, Universidad de El Salvador (UES).

---

## Arquitectura del Pipeline y Metodología

El proyecto fue construido bajo estándares estrictos de Data Science para garantizar la validez clínica de los resultados:

1.  **Prevención de *Data Leakage*:** Se eliminaron variables obvias (peso/altura para el IMC `Q4`, `Q5`, e intentos previos de suicidio para la ideación suicida `Q24`, `Q25`, `Q26`) para obligar a los algoritmos a funcionar como verdaderos sistemas de *alerta temprana* basados en el entorno, no en el diagnóstico en sí.
2.  **Selección de Características por Dominio (Feature Engineering):** Separación matemática de variables. Se aislaron variables demográficas y de salud física para la Tarea A, y variables psicosociales para la Tarea B. Se utilizó Imputación por Moda, One-Hot Encoding y Escalado Robusto (`RobustScaler`).
3.  **Manejo de Desbalance Severo:** Implementación de **SMOTE** (Synthetic Minority Over-sampling Technique) para el balanceo del set de entrenamiento en la detección de riesgo suicida.
4.  **Optimización Exhaustiva:** Uso de `GridSearchCV` para optimizar hiperparámetros de los modelos de clasificación evaluados.

---

## Resultados y Hallazgos Principales

### Tarea A: Salud Física (Regresión de IMC)
Se entrenaron modelos de Regresión Lineal y Random Forest Regressor para predecir el IMC utilizando validación cruzada (K-Fold). El análisis de *Feature Importance* confirmó que el sedentarismo (Q52), el consumo de bebidas carbonatadas (Q9) y la falta de actividad física (Q49) son los principales predictores.
* **Resultado Métrico:** El R² de los modelos fue cercano a 0 y negativo (-0.0539 para Random Forest).
* **Conclusión Científica:** Se demostró matemáticamente que los datos conductuales autoreportados mediante encuestas carecen de la señal necesaria para estimar el Índice de Masa Corporal clínico. 

### Tarea B: Salud Mental (Riesgo de Ideación Suicida)
El sistema se evaluó asumiendo el asimétrico *costo humano del error* en psiquiatría (minimizando falsos negativos). Compitieron Random Forest, XGBoost y Regresión Logística, todos optimizados con `GridSearchCV`.

| Modelo (GridSearchCV) | Exactitud (Accuracy) | Precisión (Riesgo) | **Sensibilidad (Recall)** |
| :--- | :---: | :---: | :---: |
| XGBoost | 84% | 43% | **36%** |
| Random Forest | 84% | 37% | **19%** |
| **Regresión Logística (L2, C=0.01)** | 72% | 30% | **75%** |

* **Veredicto:** Mientras los algoritmos de ensamble (Random Forest, XGBoost) priorizaron la exactitud global (~84%) a costa de una sensibilidad peligrosamente baja, la **Regresión Logística lineal fuertemente regularizada (C=0.01)** logró una sensibilidad (Recall) del 75% en la detección de la clase de riesgo.
* **Inteligencia de Variables (Direccionalidad):** 
    * **🔴 Máximo Riesgo:** El aislamiento social constante (Q22, Coeficiente: +0.82) y la ansiedad incapacitante (Q23, Coeficiente: +0.63) demostraron ser factores de riesgo supremos.
    * **🟢 Máximo Protector:** La validación emocional y comprensión parental ("Mis padres entienden mis problemas", Q56, Coeficiente: -0.35) actúa como el escudo protector primario contra la ideación suicida.

---

## Requisitos y Reproducibilidad

El proyecto está contenido en un *Jupyter Notebook* estructurado secuencialmente.

### Dependencias Principales
```text
pandas
numpy
scikit-learn
imbalanced-learn
xgboost
matplotlib
seaborn
```

Si se instala en Google Colab usar:
```bash
pip install jupyter pandas scikit-learn xgboost numpy imbalanced-learn
```

Si se instala localmente, usar:
```bash
pip install -r requirements.txt
```



### Instrucciones de Ejecución

1. Clonar el repositorio.
2. Instalar las dependencias en tu entorno virtual: `pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn`
3. Asegurarse de que el dataset (`SLV2013_Public_Use.csv`) esté en la ruta correcta en el directorio de trabajo.


4. Ejecutar el archivo `notebook.ipynb` celda por celda. Todo el flujo (Limpieza, EDA, Feature Engineering, SMOTE, GridSearchCV y Visualizaciones) se ejecutará automáticamente.



---

## Licencia y Uso Académico

Este proyecto ha sido desarrollado con fines académicos y de investigación en el área de ingeniería de sistemas aplicada a la salud pública, utilizando los datos de libre uso de la Encuesta Global de Salud Escolar (GSHS).
