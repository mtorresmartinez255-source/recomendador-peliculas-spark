# Autor: Asael Rodriguez Leon
# Proyecto 1 - Recomendador de Peliculas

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


def integrar_titulos(similitudes, peliculas):

    peliculas_a = peliculas.select(
        F.col("movieID").alias("movieID_A"),
        F.col("titulo").alias("pelicula_A")
    )

    peliculas_b = peliculas.select(
        F.col("movieID").alias("movieID_B"),
        F.col("titulo").alias("pelicula_B")
    )

    return (
        similitudes
        .join(F.broadcast(peliculas_a), "movieID_A")
        .join(F.broadcast(peliculas_b), "movieID_B")
        .select(
            "movieID_A",
            "pelicula_A",
            "movieID_B",
            "pelicula_B",
            "usuarios_comunes",
            "similitud"
        )
    )


def ranking_global(resultados, minimo=1, cantidad=10):

    return (
        resultados
        .filter(F.col("usuarios_comunes") >= minimo)
        .orderBy(
            F.desc("similitud"),
            F.desc("usuarios_comunes"),
            "movieID_A",
            "movieID_B"
        )
        .limit(cantidad)
    )


def recomendar_pelicula(
    resultados, movie_id, minimo=50, cantidad=10
):

    return (
        resultados
        .filter(
            (F.col("movieID_A") == movie_id) |
            (F.col("movieID_B") == movie_id)
        )
        .filter(F.col("usuarios_comunes") >= minimo)
        .select(
            F.when(
                F.col("movieID_A") == movie_id,
                F.col("movieID_B")
            ).otherwise(
                F.col("movieID_A")
            ).alias("movieID"),

            F.when(
                F.col("movieID_A") == movie_id,
                F.col("pelicula_B")
            ).otherwise(
                F.col("pelicula_A")
            ).alias("pelicula"),

            "usuarios_comunes",
            "similitud"
        )
        .orderBy(
            F.desc("similitud"),
            F.desc("usuarios_comunes"),
            "movieID"
        )
        .limit(cantidad)
    )


if __name__ == "__main__":

    spark = crear_sesion()

    calificaciones = limpiar_calificaciones(
        cargar_calificaciones(spark)
    ).cache()

    peliculas = limpiar_peliculas(
        cargar_peliculas(spark)
    )

    pares = generar_pares(calificaciones)

    similitudes = calcular_similitud(pares).cache()

    resultados = integrar_titulos(
        similitudes, peliculas
    ).cache()

    print("=" * 65)
    print("SISTEMA DE RECOMENDACION DE PELICULAS")
    print("Autor: Asael Rodriguez Leon")
    print("=" * 65)

    total_similitudes = similitudes.count()
    total_resultados = resultados.count()

    print("Pares originales:", total_similitudes)
    print("Pares con titulos:", total_resultados)

    assert total_similitudes == total_resultados

    print("\nTOP 10 GLOBAL SIN FILTRO")

    ranking_global(
        resultados,
        minimo=1
    ).show(truncate=False)

    print("\nTOP 10 GLOBAL CON 50 USUARIOS EN COMUN")

    ranking_global(
        resultados,
        minimo=50
    ).show(truncate=False)

    print("\nRECOMENDACIONES PARA STAR WARS (1977)")

    recomendaciones = recomendar_pelicula(
        resultados,
        movie_id=50
    )

    recomendaciones.show(truncate=False)

    assert recomendaciones.count() == 10

    assert recomendaciones.filter(
        F.col("movieID") == 50
    ).count() == 0

    print("\nRECOMENDADOR VALIDADO CORRECTAMENTE")

    resultados.unpersist()
    similitudes.unpersist()
    calificaciones.unpersist()

    spark.stop()
