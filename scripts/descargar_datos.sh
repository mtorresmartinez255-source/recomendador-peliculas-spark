#!/usr/bin/env bash
# Autor: Miguel Torres Martinez

set -e

cd "$(dirname "$0")/.."

mkdir -p DATOS

echo "Descargando MovieLens 100k..."

wget -O DATOS/ml-100k.zip \
"https://raw.githubusercontent.com/josepgarcia/datos/main/ml-100k.zip"

unzip -o DATOS/ml-100k.zip -d DATOS

echo "Dataset descargado correctamente"

wc -l DATOS/ml-100k/u.data
wc -l DATOS/ml-100k/u.item
