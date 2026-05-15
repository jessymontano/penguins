# Dashboard de Pingüinos de Palmer 🐧

Un proyecto de análisis de datos interactivo sobre los pingüinos de Palmer utilizando Streamlit y Machine Learning.

## Descripción

Este proyecto contiene:
- **app.py**: Aplicación web interactiva con Streamlit para explorar datos de pingüinos
- **penguins.py**: Script de análisis con modelos de clasificación (Naive Bayes, Árbol de Decisión) y clustering (K-Means)

## Requisitos Previos

- Python 3.13 o superior
- pip (gestor de paquetes de Python)

## Instalación

1. **Descargar el proyecto** en tu máquina

2. **Instalar las dependencias** ejecutando:
```bash
pip install -r requirements.txt
```

Las dependencias incluyen:
- streamlit
- pandas
- seaborn
- matplotlib
- scikit-learn

## Ejecución

### Opción 1: Ejecutar la aplicación web interactiva (Streamlit)
```bash
streamlit run app.py
```

O con Python:
```bash
py -m streamlit run app.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`

### Opción 2: Ejecutar el análisis de datos (Script)
```bash
python penguins.py
```

O con Python:
```bash
py penguins.py
```

Este script generará:
- Gráficos PNG con visualizaciones
- Matrices de confusión
- Análisis de clustering
- Métricas de precisión de los modelos

## Características

### app.py
- Dashboard interactivo con filtros por especie
- Selección dinámica de ejes para visualizaciones
- Scatter plot con datos en tiempo real
- Estadísticas descriptivas

### penguins.py
- Modelo de clasificación con Naive Bayes
- Árbol de decisión con visualización
- Clustering con K-Means
- Matrices de confusión
- Gráficos comparativos

## Archivos Generados

Al ejecutar `penguins.py` se generan:
- `arbol_decision.png` - Visualización del árbol de decisión
- `picos.png` - Scatter plot de características de picos
- `peso.png` - Boxplot de peso por especie
- `densidad_aleta.png` - Distribución de densidad de aletas
- `confusion_nb.png` - Matriz de confusión Naive Bayes
- `confusion_dt.png` - Matriz de confusión Árbol de Decisión
- `comparacion_clusters.png` - Visualización de clusters K-Means

## Solución de Problemas

**Error: "No module named streamlit"**
- Asegúrate de haber instalado las dependencias: `pip install -r requirements.txt`

**Puerto 8501 ocupado**
- Streamlit usa el puerto 8501 por defecto. Si está ocupado, usa:
```bash
streamlit run app.py --server.port 8502
```
