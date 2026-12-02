# Autor: Juan Daniel Velazquez Martinez
# Proyecto 1 - Recomendador de Peliculas

from pyspark.sql import functions as F
from carga_datos import crear_sesion, cargar_calificaciones
from limpieza import limpiar_calificaciones


def generar_pares(calificaciones):

    a = calificaciones.alias("a")
    b = calificaciones.alias("b")

    pares = (
        a.join(
            b,
            (F.col("a.userID") == F.col("b.userID")) &
            (F.col("a.movieID") < F.col("b.movieID")),
            "inner"
        )
        .select(
            F.col("a.userID").alias("userID"),
            F.col("a.movieID").alias("movieID_A"),
            F.col("b.movieID").alias("movieID_B"),
            F.col("a.rating").alias("rating_A"),
            F.col("b.rating").alias("rating_B")
        )
    )

    return pares


if __name__ == "__main__":

    spark = crear_sesion()

    calificaciones = limpiar_calificaciones(
        cargar_calificaciones(spark)
    ).cache()

    pares = generar_pares(calificaciones)

    print("=" * 60)
    print("SELF-JOIN DE PELICULAS")
    print("Autor: Juan Daniel Velazquez Martinez")
    print("=" * 60)

    print("Calificaciones originales:", calificaciones.count())

    total_pares = pares.count()
    print("Total de pares generados:", total_pares)

    print("\nMUESTRA DE PARES")
    pares.show(20)

    invalidos = pares.filter(
        F.col("movieID_A") >= F.col("movieID_B")
    ).count()

    print("Pares redundantes o invalidos:", invalidos)

    esperado = (
        calificaciones.groupBy("userID")
        .count()
        .select(
            F.sum(
                F.col("count") * (F.col("count") - 1) / 2
            ).alias("total")
        )
        .first()["total"]
    )

    print("Pares esperados matematicamente:", int(esperado))

    assert invalidos == 0
    assert total_pares == int(esperado)

    print("SELF-JOIN VALIDADO CORRECTAMENTE")

    calificaciones.unpersist()
    spark.stop()
