#!/usr/bin/env bash
# Script lanzador del Sistema de Composición Musical con IA
# Tesis Doctoral - José Manuel Martínez Durán

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

# Usar el intérprete virtual de Python si existe, de lo contrario python3 del sistema
if [ -f "$DIR/src/venv/bin/python3" ]; then
    PYTHON_EXEC="$DIR/src/venv/bin/python3"
elif [ -f "$DIR/venv/bin/python3" ]; then
    PYTHON_EXEC="$DIR/venv/bin/python3"
else
    PYTHON_EXEC="python3"
fi

export PYTHONPATH="$DIR/src:$PYTHONPATH"

echo "Iniciando Interfaz Gráfica de la Tesis Doctoral..."
echo "Intérprete: $PYTHON_EXEC"
"$PYTHON_EXEC" "$DIR/src/interfaz_grafica.py"
