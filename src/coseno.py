# Autor: Juan Daniel Velazquez Martinez
# Proyecto 1 - Recomendador de Peliculas

from pyspark.sql import functions as F
from carga_datos import crear_sesion, cargar_calificaciones
from limpieza import limpiar_calificaciones
from similitud import generar_pares


def calcular_similitud(pares):

    acumulados = (
        pares.groupBy("movieID_A", "movieID_B")
        .agg(
            F.sum(F.col("rating_A") ** 2).alias("XX"),
            F.sum(F.col("rating_B") ** 2).alias("YY"),
            F.sum(
                F.col("rating_A") * F.col("rating_B")
            ).alias("XY"),
            F.count("*").alias("usuarios_comunes")
        )
    )

    return (
        acumulados
        .withColumn(
            "denominador",
            F.sqrt(F.col("XX")) * F.sqrt(F.col("YY"))
        )
        .filter(F.col("denominador") > 0)
        .withColumn(
            "similitud",
            F.col("XY") / F.col("denominador")
        )
        .drop("denominador")
    )


if __name__ == "__main__":

    spark = crear_sesion()

    calificaciones = limpiar_calificaciones(
        cargar_calificaciones(spark)
    ).cache()

    pares = generar_pares(calificaciones)

    resultados = calcular_similitud(pares).cache()

    print("=" * 60)
    print("SIMILITUD DEL COSENO")
    print("Autor: Juan Daniel Velazquez Martinez")
    print("=" * 60)

    print("Calificaciones:", calificaciones.count())
    print("Pares distintos:", resultados.count())

    print("\nACUMULACIONES XX, YY Y XY")
    resultados.show(10, truncate=False)

    print("\nTOP 10 SIN FILTRO")

    resultados.orderBy(
        F.desc("similitud"),
        F.desc("usuarios_comunes"),
        "movieID_A",
        "movieID_B"
    ).show(10, truncate=False)

    print("\nTOP 10 CON MINIMO 50 USUARIOS EN COMUN")

    resultados.filter(
        F.col("usuarios_comunes") >= 50
    ).orderBy(
        F.desc("similitud"),
        F.desc("usuarios_comunes"),
        "movieID_A",
        "movieID_B"
    ).show(10, truncate=False)

    invalidos = resultados.filter(
        F.col("similitud").isNull() |
        F.isnan("similitud") |
        (F.col("similitud") < 0) |
        (F.col("similitud") > 1.000000001)
    ).count()

    print("Similitudes invalidas:", invalidos)

    assert invalidos == 0
    assert resultados.count() > 0

    print("SIMILITUD DEL COSENO VALIDADA CORRECTAMENTE")

    resultados.unpersist()
    calificaciones.unpersist()
    spark.stop()
