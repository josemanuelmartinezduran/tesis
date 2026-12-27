"""
Módulo del Modelo Tradicional de Referencia (Baseline)
Tesis Doctoral - IA Generativa Paramétrica para Composición Musical
Autor: José Manuel Martínez Durán

Este módulo implementa:
1. Definición formal de arquitecturas neuronales con capas predefinidas en TensorFlow/Keras
   (Modelo Densa Baseline y Modelo Recurrente LSTM Baseline descritos en el Capítulo 4).
2. Inspección estructural de las capas para su visualización en la interfaz gráfica.
3. Entrenamiento sobre matrices numéricas absolutas (Do=1, Do#=2, ..., Si=12 sin contexto tonal).
4. Generación directa sin filtros deterministas (caja negra estocástica).
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout, Flatten

import procesador_tradicional
import gestor_dataset

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRAD_MODEL_PATH = os.path.join(SRC_DIR, 'modelo_tradicional.keras')

SEQ_LENGTH = 4
NUM_FEATURES = 4  # [Nota_Absoluta (1-12), Duración, Octava, Pitch_MIDI]

# =============================================================================
# DESCRIPCIÓN ESTRUCTURAL DE CAPAS PREDEFINIDAS
# =============================================================================
PREDEFINED_ARCHITECTURES = {
    'dense_baseline': {
        'nombre': "Red Neuronal Densa Tradicional (Capítulo 4.2.1)",
        'descripcion': "Modelo de caja negra estándar con capas densas conectadas en serie, entrenado sobre codificación escalar absoluta.",
        'capas_info': [
            {
                'indice': 1,
                'nombre': "InputLayer",
                'tipo': "Entrada Secuencial",
                'unidades': "-",
                'activacion': "Lineal",
                'dimensiones': f"(None, {SEQ_LENGTH}, {NUM_FEATURES})",
                'parametros': 0,
                'descripcion': "Ventana temporal de 4 eventos musicales absolutos"
            },
            {
                'indice': 2,
                'nombre': "Flatten",
                'tipo': "Aplanar (Flatten)",
                'unidades': "-",
                'activacion': "-",
                'dimensiones': f"(None, {SEQ_LENGTH * NUM_FEATURES})",
                'parametros': 0,
                'descripcion': f"Convierte el tensor 2D de entrada en un vector de {SEQ_LENGTH * NUM_FEATURES} valores"
            },
            {
                'indice': 3,
                'nombre': "Dense_64",
                'tipo': "Densa (Fully Connected)",
                'unidades': "64 neuronas",
                'activacion': "ReLU",
                'dimensiones': "(None, 64)",
                'parametros': (SEQ_LENGTH * NUM_FEATURES) * 64 + 64,
                'descripcion': "Capa oculta inicial para mapeo de patrones absolutos"
            },
            {
                'indice': 4,
                'nombre': "Dropout_0.2",
                'tipo': "Regularización (Dropout)",
                'unidades': "Tasa 20%",
                'activacion': "-",
                'dimensiones': "(None, 64)",
                'parametros': 0,
                'descripcion': "Apaga aleatoriamente el 20% de las conexiones para mitigar sobreajuste"
            },
            {
                'indice': 5,
                'nombre': "Dense_32",
                'tipo': "Densa Intermedia",
                'unidades': "32 neuronas",
                'activacion': "ReLU",
                'dimensiones': "(None, 32)",
                'parametros': 64 * 32 + 32,
                'descripcion': "Capa de refinamiento de representaciones latentes"
            },
            {
                'indice': 6,
                'nombre': "Dense_Output",
                'tipo': "Salida (Regresión)",
                'unidades': f"{NUM_FEATURES} neuronas",
                'activacion': "Lineal",
                'dimensiones': f"(None, {NUM_FEATURES})",
                'parametros': 32 * NUM_FEATURES + NUM_FEATURES,
                'descripcion': "Predicción continua de [Nota_Absoluta, Duración, Octava, Pitch]"
            }
        ]
    },
    'lstm_baseline': {
        'nombre': "Red Recurrente LSTM Tradicional",
        'descripcion': "Modelo recurrente con memoria a corto/largo plazo pero operando sobre alturas absolutas sin árbol de decisión.",
        'capas_info': [
            {
                'indice': 1,
                'nombre': "InputLayer",
                'tipo': "Entrada Secuencial",
                'unidades': "-",
                'activacion': "Lineal",
                'dimensiones': f"(None, {SEQ_LENGTH}, {NUM_FEATURES})",
                'parametros': 0,
                'descripcion': "Ventana temporal de 4 eventos secuenciales"
            },
            {
                'indice': 2,
                'nombre': "LSTM_64",
                'tipo': "Recurrente (LSTM)",
                'unidades': "64 unidades",
                'activacion': "Tanh / Sigmoid",
                'dimensiones': "(None, 64)",
                'parametros': 4 * ((NUM_FEATURES + 64) * 64 + 64),
                'descripcion': "Capa recurrente para capturar dependencias temporales absolutas"
            },
            {
                'indice': 3,
                'nombre': "Dropout_0.2",
                'tipo': "Regularización (Dropout)",
                'unidades': "Tasa 20%",
                'activacion': "-",
                'dimensiones': "(None, 64)",
                'parametros': 0,
                'descripcion': "Descarte aleatorio del 20% de unidades"
            },
            {
                'indice': 4,
                'nombre': "Dense_32",
                'tipo': "Densa Oculta",
                'unidades': "32 neuronas",
                'activacion': "ReLU",
                'dimensiones': "(None, 32)",
                'parametros': 64 * 32 + 32,
                'descripcion': "Capa densa de proyección intermedia"
            },
            {
                'indice': 5,
                'nombre': "Dense_Output",
                'tipo': "Salida (Regresión)",
                'unidades': f"{NUM_FEATURES} neuronas",
                'activacion': "Lineal",
                'dimensiones': f"(None, {NUM_FEATURES})",
                'parametros': 32 * NUM_FEATURES + NUM_FEATURES,
                'descripcion': "Salida continua de 4 atributos absolutos"
            }
        ]
    }
}

def get_architecture_spec(arch_key='dense_baseline'):
    """Retorna la especificación estructurada de la arquitectura seleccionada."""
    return PREDEFINED_ARCHITECTURES.get(arch_key, PREDEFINED_ARCHITECTURES['dense_baseline'])

def build_traditional_model(arch_key='dense_baseline', input_shape=(SEQ_LENGTH, NUM_FEATURES)):
    """
    Construye y compila el modelo TensorFlow con la topología fija predefinida seleccionada.
    """
    model = Sequential(name=f"Modelo_Tradicional_{arch_key}")
    model.add(Input(shape=input_shape))

    if arch_key == 'dense_baseline':
        model.add(Flatten(name="aplanar_entrada"))
        model.add(Dense(64, activation='relu', name="densa_64"))
        model.add(Dropout(0.20, name="dropout_20"))
        model.add(Dense(32, activation='relu', name="densa_32"))
        model.add(Dense(NUM_FEATURES, activation='linear', name="salida_regresion"))

    elif arch_key == 'lstm_baseline':
        model.add(LSTM(64, activation='tanh', recurrent_activation='sigmoid', name="lstm_64"))
        model.add(Dropout(0.20, name="dropout_20"))
        model.add(Dense(32, activation='relu', name="densa_32"))
        model.add(Dense(NUM_FEATURES, activation='linear', name="salida_regresion"))

    else:
        raise ValueError(f"Arquitectura predefinida desconocida: {arch_key}")

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# =============================================================================
# CARGA Y PREPARACIÓN DEL DATASET ABSOLUTO
# =============================================================================
def load_absolute_dataset(folder_path=None):
    """
    Carga todos los archivos MIDI de datos_entrada y los procesa con el
    conversor absoluto (Do=1, Do#=2, ..., Si=12 sin considerar tonalidad).
    """
    if folder_path is None:
        folder_path = os.path.join(SRC_DIR, 'datos_entrada')

    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.mid', '.midi'))]
    data_matrices = []

    for fname in sorted(files):
        fpath = os.path.join(folder_path, fname)
        try:
            mat = procesador_tradicional.midi_to_matrix_absoluta(fpath)
            if len(mat) > SEQ_LENGTH:
                data_matrices.append(mat)
        except Exception as e:
            print(f"Aviso al procesar {fname} de forma absoluta: {e}")

    return data_matrices

def prepare_absolute_sequences(matrices, seq_length=SEQ_LENGTH):
    """
    Genera pares de secuencias (X, y) para el modelo tradicional.
    """
    X = []
    y = []

    for mat in matrices:
        if len(mat) <= seq_length:
            continue
        for i in range(len(mat) - seq_length):
            X.append(mat[i:i+seq_length])
            y.append(mat[i+seq_length])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# =============================================================================
# ENTRENAMIENTO DEL MODELO TRADICIONAL
# =============================================================================
class TradTrainingCallback(tf.keras.callbacks.Callback):
    def __init__(self, total_epochs, external_cb=None):
        super().__init__()
        self.total_epochs = total_epochs
        self.external_cb = external_cb

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get('loss', 0.0)
        val_loss = logs.get('val_loss', 0.0)
        mae = logs.get('mae', 0.0)
        if (epoch + 1) % 5 == 0 or (epoch + 1) == self.total_epochs:
            print(f"[Tradicional] Época {epoch+1:02d}/{self.total_epochs} - Loss: {loss:.4f} - Val Loss: {val_loss:.4f} - MAE: {mae:.4f}")
        if self.external_cb:
            self.external_cb(epoch + 1, self.total_epochs, loss, val_loss)

def train_traditional_model(arch_key='dense_baseline', epochs=30, batch_size=16,
                            save_path=DEFAULT_TRAD_MODEL_PATH, callback=None):
    """
    Entrena el modelo tradicional con capas predefinidas sobre el dataset de notas absolutas.
    """
    print(f"\n[Modelo Tradicional] Cargando dataset en modo absoluto...")
    matrices = load_absolute_dataset()
    X, y = prepare_absolute_sequences(matrices, seq_length=SEQ_LENGTH)

    if len(X) == 0:
        raise ValueError("No se encontraron suficientes datos para entrenar el modelo tradicional.")

    print(f"[Modelo Tradicional] Secuencias preparadas: X={X.shape}, y={y.shape}")
    print(f"[Modelo Tradicional] Construyendo red predefinida: '{arch_key}'...")

    model = build_traditional_model(arch_key=arch_key, input_shape=(SEQ_LENGTH, NUM_FEATURES))

    cb = [TradTrainingCallback(epochs, external_cb=callback)]
    print(f"[Modelo Tradicional] Iniciando entrenamiento por {epochs} épocas...")

    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.15,
        callbacks=cb,
        verbose=0
    )

    try:
        model.save(save_path)
        print(f"[Modelo Tradicional] Modelo guardado en: {save_path}")
    except Exception as e:
        print(f"Aviso al guardar modelo tradicional: {e}")

    return model

def load_or_train_traditional_model(arch_key='dense_baseline', epochs=25, force_retrain=False):
    """Carga el modelo tradicional existente o entrena uno nuevo."""
    if not force_retrain and os.path.exists(DEFAULT_TRAD_MODEL_PATH):
        try:
            return tf.keras.models.load_model(DEFAULT_TRAD_MODEL_PATH)
        except Exception:
            pass
    return train_traditional_model(arch_key=arch_key, epochs=epochs)

# =============================================================================
# GENERACIÓN DE MELODÍA CON EL MODELO TRADICIONAL
# =============================================================================
def generate_traditional_melody(model, seed_matrix=None, length=16, temperature=0.7):
    """
    Genera una secuencia melódica directamente a partir del modelo tradicional.
    Opera como caja negra sin invarianza tonal ni filtros deterministas.
    """
    if seed_matrix is None:
        # Semilla fija absoluta: Do(1), Re(3), Mi(5), Fa(6)
        seed_matrix = np.array([
            [1.0, 1.0, 4.0, 60.0],
            [3.0, 1.0, 4.0, 62.0],
            [5.0, 1.0, 4.0, 64.0],
            [6.0, 1.0, 4.0, 65.0]
        ], dtype=np.float32)

    generated = list(seed_matrix)
    current_seq = np.array(seed_matrix, dtype=np.float32)

    for _ in range(length):
        input_seq = current_seq.reshape(1, SEQ_LENGTH, NUM_FEATURES)
        pred = model.predict(input_seq, verbose=0)[0].copy()

        if temperature > 0:
            noise = np.random.normal(0, 0.1 * temperature, size=pred.shape)
            pred += noise

        # Clampear a rangos absolutos básicos
        # Nota Absoluta: 1 a 12 (1=Do, 12=Si)
        raw_note = int(round(pred[0]))
        pred[0] = float(((raw_note - 1) % 12) + 1)
        pred[1] = max(0.25, min(4.0, float(pred[1]))) # Duración
        pred[2] = max(2.0, min(6.0, float(round(pred[2])))) # Octava
        pred[3] = max(21.0, min(108.0, float(round(pred[3])))) # Pitch MIDI

        generated.append(pred)
        current_seq = np.vstack([current_seq[1:], pred])

    return np.array(generated, dtype=np.float32)

if __name__ == '__main__':
    print("Prueba de Módulo Tradicional...")
    info = get_architecture_spec('dense_baseline')
    print(f"Arquitectura: {info['nombre']}")
    for c in info['capas_info']:
        print(f"  {c['nombre']:<15} | Tipo: {c['tipo']:<25} | Unidades: {c['unidades']:<12} | Act: {c['activacion']}")

    model = build_traditional_model('dense_baseline')
    model.summary()
