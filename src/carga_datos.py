# Autor: Miguel Torres Martinez
# Proyecto 1 - Recomendador de Peliculas

from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "DATOS" / "ml-100k"


def crear_sesion():
    spark = (
        SparkSession.builder
        .appName("RecomendadorPeliculas")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


def cargar_calificaciones(spark):

    esquema = """
        userID INT,
        movieID INT,
        rating INT,
        timestamp LONG
    """

    calificaciones = (
        spark.read
        .option("sep", "\t")
        .schema(esquema)
        .csv(str(DATA_DIR / "u.data"))
        .select("userID", "movieID", "rating")
    )

    return calificaciones


def cargar_peliculas(spark):

    peliculas = (
        spark.read
        .option("sep", "|")
        .option("encoding", "ISO-8859-1")
        .csv(str(DATA_DIR / "u.item"))
        .select(
            F.col("_c0").cast("int").alias("movieID"),
            F.col("_c1").alias("titulo")
        )
    )

    return peliculas


if __name__ == "__main__":

    spark = crear_sesion()

    calificaciones = cargar_calificaciones(spark)
    peliculas = cargar_peliculas(spark)

    print("=" * 55)
    print("CARGA DE DATOS - MOVIELENS 100K")
    print("Autor: Miguel Torres Martinez")
    print("=" * 55)

    print("Total de calificaciones:", calificaciones.count())
    print("Total de peliculas:", peliculas.count())
    print("Usuarios distintos:",
          calificaciones.select("userID").distinct().count())

    print("\nESQUEMA DE CALIFICACIONES")
    calificaciones.printSchema()

    print("\nMUESTRA DE CALIFICACIONES")
    calificaciones.show(10)

    print("\nMUESTRA DE PELICULAS")
    peliculas.show(10, truncate=False)

    spark.stop()

    print("CARGA DE DATOS COMPLETADA")
