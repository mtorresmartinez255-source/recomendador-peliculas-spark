# Autor: Asael Rodriguez Leon

from pathlib import Path
from pyspark.sql import functions as F

from carga_datos import (
    crear_sesion,
    cargar_calificaciones,
    cargar_peliculas
)

from limpieza import (
    limpiar_calificaciones,
    limpiar_peliculas
)

from similitud import generar_pares
from coseno import calcular_similitud
from recomendaciones import integrar_titulos

BASE_DIR = Path(__file__).resolve().parents[1]
SALIDA = BASE_DIR / "resultados" / "modelo"

spark = crear_sesion()

calificaciones = limpiar_calificaciones(
    cargar_calificaciones(spark)
)

peliculas = limpiar_peliculas(
    cargar_peliculas(spark)
)

pares = generar_pares(calificaciones)
similitudes = calcular_similitud(pares)

resultados = integrar_titulos(
    similitudes, peliculas
).withColumn(
    "similitud",
    F.least(F.lit(1.0), F.col("similitud"))
).cache()

print("Exportando resultados...")

resultados.write.mode("overwrite").parquet(
    str(SALIDA / "similitudes")
)

peliculas.write.mode("overwrite").parquet(
    str(SALIDA / "peliculas")
)

print("Pares exportados:", resultados.count())
print("Peliculas exportadas:", peliculas.count())

resultados.unpersist()
spark.stop()

print("EXPORTACION COMPLETADA")
