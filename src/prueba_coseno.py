# Autor: Juan Daniel Velazquez Martinez
# Validacion matematica del algoritmo

from math import isclose
from carga_datos import crear_sesion
from similitud import generar_pares
from coseno import calcular_similitud

spark = crear_sesion()

datos = [
    (1, 10, 5),
    (1, 20, 4),
    (2, 10, 4),
    (2, 20, 5),
    (3, 10, 3),
    (3, 20, 3),
    (4, 30, 5)
]

calificaciones = spark.createDataFrame(
    datos,
    ["userID", "movieID", "rating"]
)

pares = generar_pares(calificaciones)
resultados = calcular_similitud(pares)

print("=" * 60)
print("PRUEBA MATEMATICA DEL COSENO")
print("Autor: Juan Daniel Velazquez Martinez")
print("=" * 60)

pares.show()

resultados.show(truncate=False)

assert pares.count() == 3
assert resultados.count() == 1

fila = resultados.first()

assert fila["XX"] == 50
assert fila["YY"] == 50
assert fila["XY"] == 49
assert fila["usuarios_comunes"] == 3

assert isclose(
    fila["similitud"],
    0.98,
    rel_tol=1e-9
)

print("XX:", fila["XX"])
print("YY:", fila["YY"])
print("XY:", fila["XY"])
print("Similitud esperada: 0.98")
print("Similitud obtenida:", fila["similitud"])

print("TODAS LAS PRUEBAS SUPERADAS")

spark.stop()
