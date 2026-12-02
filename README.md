# CineSpark — Recomendador de películas con Apache Spark

Proyecto 1 de Big Data · Universidad Politécnica de Querétaro.

Sistema de filtrado colaborativo basado en ítems. Usa MovieLens 100k para encontrar películas con patrones de calificación similares mediante Self-Join, filtrado de pares redundantes y similitud del coseno.

## Equipo

- Miguel Torres Martínez: descarga, carga, limpieza y validación de datos.
- Juan Daniel Velázquez Martínez: Self-Join, similitud del coseno y pruebas matemáticas.
- Asael Rodríguez León: integración de títulos, ranking, recomendaciones, exportación y aplicación web.

## Requisitos y ejecución

Python 3.11, Java 17, PySpark 3.5.0 y las dependencias de `requirements.txt`. Desde la raíz del repositorio, en Ubuntu:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
export PYSPARK_PYTHON="$PWD/.venv/bin/python"
export SPARK_LOCAL_IP=127.0.0.1
bash scripts/descargar_datos.sh
python src/recomendaciones.py
python src/exportar_resultados.py
```

Abrir `Proyecto1_CineSpark.ipynb` con JupyterLab y ejecutar todas las celdas desde la raíz del proyecto. Los datos y los resultados Parquet se generan localmente y no deben subirse al repositorio.

## Aplicación web (opcional)

Para mostrar las imágenes se necesita una llave personal de TMDB; no se incluye ninguna credencial. El catálogo y el recomendador funcionan sin ella.

```bash
read -rsp "Llave API de TMDB (opcional): " TMDB_API_KEY
export TMDB_API_KEY
echo
python app.py --host 127.0.0.1 --port 8501
```

Abrir `http://127.0.0.1:8501` en el navegador. La versión web permite explorar el catálogo por géneros, buscar títulos y consultar recomendaciones. No es un servicio de reproducción de películas. El acceso público mediante Cloudflare es complementario y depende de la disponibilidad del servidor local.

## Resultados observados

- 100,000 calificaciones, 1,682 películas y 943 usuarios.
- 10,050,406 pares por usuario después de aplicar `movieID_A < movieID_B`.
- 983,206 pares distintos con similitud calculada.
- Cero similitudes inválidas con tolerancia de redondeo.
- Prueba matemática: XX = YY = 50, XY = 49; coseno esperado 0.98.

El notebook incluye el Top 10 global solicitado y una variante con al menos 50 usuarios compartidos. Las evidencias individuales se encuentran en `evidencias/`.

Dataset: [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/), descargado desde el [repositorio del profesor](https://github.com/josepgarcia/datos). Uso académico, no comercial. Imágenes: TMDB, cuando está configurado. This product uses the TMDB API but is not endorsed or certified by TMDB.
