# Desafío - Evaluando la preparación de datos para aprendizaje de máquina supervisado
# de Claudio Concha O.

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

#1. Dataset simulado

datos = {
'edad': [23, 45, 36, 52, 27, 30, 40, 60],
'ingreso_mensual': [400000, 800000, 600000, 1200000, 500000, 550000,
700000, 1000000],
'deuda_actual': [100000, 200000, 150000, 300000, 120000, 180000,
220000, 260000],
'region': ['Norte', 'Centro', 'Centro', 'Sur', 'Norte', 'Centro',
'Sur', 'Norte'],
'genero': ['F', 'M', 'F', 'M', 'M', 'F', 'F', 'M'],
'aprobado': [1, 0, 1, 0, 1, 1, 0, 0]
}
df = pd.DataFrame(datos)
print(df)


# 2. Separación de variables (X, y)

X = df.drop(columns='aprobado')
y = df['aprobado']

# 3. Definición de columnas por tipo

num_cols = ['edad', 'ingreso_mensual', 'deuda_actual']
cat_cols = ['region', 'genero']


# 4.Preprocesador

preprocessor = ColumnTransformer(transformers=[
('num', StandardScaler(), num_cols),
('cat', OneHotEncoder(), cat_cols)
])

# Justificación: Usamos StandardScaler porque centra los datos en 0 y escala a varianza unitaria,
# lo cual es óptimo para la Regresión Logística.

# 5. Pipeline

pipe = Pipeline([
('preprocessor', preprocessor),
('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

# 6. Validación cruzada

# Nota: cv=4 dado que el dataset es muy pequeño (8 muestras). cv=3 o cv=5 podría fallar en algunas clases.
resultados = cross_validate(pipe, X, y, cv=4, scoring=['accuracy', 'f1_macro'], return_train_score=True)

# 7. Resultados

print(" ")
print(f"--- Resultados de Validación Cruzada (Promedios) ---")
print(f"Accuracy promedio: {resultados['test_accuracy'].mean():.4f}")
print(f"F1-score (macro) promedio: {resultados['test_f1_macro'].mean():.4f}")

print(" ")
'''
2. Respuestas y Justificaciones Técnicas

A. Identificación del problema
  ¿Por qué es Aprendizaje Supervisado? Es supervisado porque contamos con una "etiqueta" o variable objetivo conocida (aprobado). 
El modelo aprende a mapear las entradas () a una salida () basándose en ejemplos previos donde ya sabemos el resultado.
  ¿Clasificación o Regresión? Se trata de una tarea de Clasificación Binaria.
  Justificación: La variable objetivo aprobado es discreta y categórica (representada por 1 y 0). 
No buscamos predecir un valor numérico continuo (como el monto de un crédito), sino la pertenencia a una categoría específica: Aprobado o Rechazado.

B. Elección de Técnicas de Preprocesamiento
  Escalamiento (StandardScaler): Se eligió el escalamiento estándar porque la Regresión Logística es sensible a la magnitud de las variables. 
  Si los ingresos están en el orden de millones y la edad en decenas, el modelo podría dar importancia injustificada a la variable con números más grandes.
  Codificación (OneHotEncoder): Para region y genero, se usa OneHotEncoding porque estas variables son nominales (no tienen un orden inherente). 
  Usar números correlativos (0, 1, 2) podría engañar al modelo haciéndole creer que "Sur" es mayor que "Norte".

C. Análisis de Métricas
  ¿Cuál es más representativa? En este contexto (fintech), el F1-macro suele ser más representativo que el Accuracy.
  ¿Por qué? El Accuracy puede ser engañoso si las clases están desbalanceadas (por ejemplo, si el 90% de los créditos son rechazados). 
El F1-Score busca un equilibrio entre la precisión y la exhaustividad (recall). 
Al ser "macro", trata a ambas clases por igual, asegurando que el modelo sea bueno tanto aprobando como rechazando, 
lo cual es crítico para la gestión de riesgo.

3. Interpretación de resultados
Podemos ver que las metricas de Accuracy promedio y el F1-score promedio son valores muy parecidos y altas en ambas metricas, 
lo que desde la teoria nos indica que este es un modelo robusto, pero debemos 
considerar que al ejecutar el código con un dataset tan pequeño (8 registros), podria ser posible 
que la Validación Cruzada puede arrojar resultados muy variables.
  Significa que el modelo podria tener dificultades para identificar correctamente una de las dos clases 
(probablemente los "No aprobados" debido a la falta de patrones claros en tan pocos datos).
'''
