# Autor: Miguel Torres Martinez
# Proyecto 1 - Recomendador de Peliculas

from pyspark.sql import functions as F
from carga_datos import (
    crear_sesion,
    cargar_calificaciones,
    cargar_peliculas
)


def limpiar_calificaciones(calificaciones):

    return (
        calificaciones
        .dropna(subset=["userID", "movieID", "rating"])
        .filter(F.col("userID") > 0)
        .filter(F.col("movieID") > 0)
        .filter(F.col("rating").between(1, 5))
        .dropDuplicates(["userID", "movieID"])
    )


def limpiar_peliculas(peliculas):

    return (
        peliculas
        .dropna(subset=["movieID", "titulo"])
        .filter(F.col("movieID") > 0)
        .withColumn("titulo", F.trim(F.col("titulo")))
        .filter(F.length("titulo") > 0)
        .dropDuplicates(["movieID"])
    )


if __name__ == "__main__":

    spark = crear_sesion()

    calificaciones = cargar_calificaciones(spark)
    peliculas = cargar_peliculas(spark)

    calificaciones_limpias = limpiar_calificaciones(
        calificaciones
    ).cache()

    peliculas_limpias = limpiar_peliculas(
        peliculas
    ).cache()

    total_original = calificaciones.count()
    total_limpio = calificaciones_limpias.count()
    total_peliculas = peliculas_limpias.count()

    usuarios = (
        calificaciones_limpias
        .select("userID")
        .distinct()
        .count()
    )

    huerfanas = (
        calificaciones_limpias
        .join(peliculas_limpias, "movieID", "left_anti")
        .count()
    )

    print("=" * 55)
    print("LIMPIEZA Y VALIDACION DE DATOS")
    print("Autor: Miguel Torres Martinez")
    print("=" * 55)

    print("Calificaciones originales:", total_original)
    print("Calificaciones limpias:", total_limpio)
    print("Registros eliminados:", total_original - total_limpio)
    print("Peliculas originales:", peliculas.count())
    print("Peliculas validas:", total_peliculas)
    print("Usuarios distintos:", usuarios)
    print("Calificaciones sin pelicula:", huerfanas)

    print("\nDISTRIBUCION DE CALIFICACIONES")

    (
        calificaciones_limpias
        .groupBy("rating")
        .count()
        .orderBy("rating")
        .show()
    )

    print("\nESTADISTICAS DESCRIPTIVAS")

    calificaciones_limpias.select("rating").describe().show()

    assert total_original == 100000
    assert total_limpio == 100000
    assert total_peliculas == 1682
    assert usuarios == 943
    assert huerfanas == 0

    print("TODAS LAS VALIDACIONES SUPERADAS")

    spark.stop()
