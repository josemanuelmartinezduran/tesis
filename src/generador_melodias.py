"""
Módulo del Núcleo Generativo Mediante Aprendizaje Profundo
Tesis Doctoral - IA Generativa Paramétrica para Composición Musical
Autor: José Manuel Martínez Durán

Este módulo implementa:
1. Preparación de secuencias de ventana deslizante a partir de matrices relativas.
2. Construcción dinámica de la red neuronal basada en arquitectura_tensor.txt.
3. Entrenamiento, persistencia (guardado/carga) y ajuste fino (fine-tuning).
4. Generación estocástica de melodías crudas y aplicación de filtros deterministas.
5. Generación de poblaciones de candidatos para la etapa de retroalimentación (feedback).
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf
import mido

# Módulos del proyecto
import procesador_midi as midi_processor
import constructor_red as network_builder
import filtro_arbol_decision as decision_tree_filter
import gestor_dataset

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(SRC_DIR, 'modelo_melodias.keras')
DEFAULT_ARCH_FILE = os.path.join(SRC_DIR, 'arquitectura_tensor.txt')

# Configuración por defecto
SEQ_LENGTH = 4      # Longitud de ventana temporal (notas previas observadas)
NUM_FEATURES = 4    # [PitchClass, Duration, ScaleDegree, Interval]
DEFAULT_EPOCHS = 35
DEFAULT_BATCH_SIZE = 16

def load_midi_dataset(folder_path=None, selected_files=None, callback=None, verbose=True):
    """
    Carga archivos MIDI de la carpeta especificada y los convierte a matrices
    relativas de 4 columnas [PitchClass, Duration, ScaleDegree, Interval].
    
    Parámetros:
      folder_path: Directorio con los archivos MIDI (por defecto 'src/datos_entrada/').
      selected_files: Lista de nombres de archivos a incluir. Si es None o 'all', incluye
                      TODOS los archivos MIDI disponibles en la carpeta.
      callback: Función opcional callback(mensaje) para reportar avance en GUI o CLI.
      verbose: Si True, imprime mensajes informativos en consola.
    """
    if folder_path is None:
        folder_path = os.path.join(SRC_DIR, 'datos_entrada')
        
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        gestor_dataset.poblar_dataset_bach(30)
        
    all_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.mid', '.midi'))]
    all_files.sort()
    
    if len(all_files) == 0:
        if verbose:
            print("Carpeta vacía. Descargando automáticamente corales de Bach...")
        gestor_dataset.poblar_dataset_bach(30)
        all_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.mid', '.midi'))]
        all_files.sort()

    # Filtrar según selected_files si se especifica
    if selected_files is not None and selected_files != 'all':
        if isinstance(selected_files, str):
            selected_set = {os.path.basename(selected_files)}
        else:
            selected_set = {os.path.basename(f) for f in selected_files}
        target_files = [f for f in all_files if f in selected_set]
    else:
        target_files = all_files

    msg_init = f"Cargando dataset: {len(target_files)} piezas seleccionadas de {len(all_files)} disponibles en {folder_path}..."
    if verbose:
        print(msg_init)
    if callback:
        callback(msg_init)

    data_matrices = []
    total_notes = 0

    for idx, filename in enumerate(target_files):
        filepath = os.path.join(folder_path, filename)
        try:
            matrix = midi_processor.midi_to_matrix(filepath)
            if len(matrix) > SEQ_LENGTH:
                data_matrices.append(matrix)
                total_notes += len(matrix)
                msg_p = f"  [{idx+1}/{len(target_files)}] '{filename}': {len(matrix)} notas convertidas a matriz relativa [PC, Dur, Grado, Int]"
                if verbose:
                    print(msg_p)
                if callback and (idx < 5 or idx % 5 == 0 or idx == len(target_files) - 1):
                    callback(msg_p)
            else:
                if verbose:
                    print(f"  Aviso: '{filename}' contiene menos de {SEQ_LENGTH+1} notas; omitida.")
        except Exception as e:
            msg_err = f"  Aviso: No se pudo procesar '{filename}': {e}"
            if verbose:
                print(msg_err)
            if callback:
                callback(msg_err)
            
    summary_msg = f"Conversión concluida: {len(data_matrices)} piezas procesadas ({total_notes} eventos en matrices relativas)."
    if verbose:
        print(summary_msg)
    if callback:
        callback(summary_msg)
    return data_matrices

def prepare_sequences(matrices, seq_length=SEQ_LENGTH):
    """
    Convierte una lista de matrices melódicas en pares de tensores (X, y)
    utilizando una ventana deslizante de tamaño seq_length.
    """
    X = []
    y = []
    
    for matrix in matrices:
        if len(matrix) <= seq_length:
            continue
            
        for i in range(len(matrix) - seq_length):
            X.append(matrix[i:i+seq_length])
            y.append(matrix[i+seq_length])
            
    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    return X_arr, y_arr

def build_model(input_shape=(SEQ_LENGTH, NUM_FEATURES), structure=None):
    """
    Construye la red neuronal dinámica a partir de la especificación matricial.
    Si structure es None, se lee desde 'arquitectura_tensor.txt'.
    """
    if structure is None:
        if os.path.exists(DEFAULT_ARCH_FILE):
            print(f"Cargando arquitectura desde: {DEFAULT_ARCH_FILE}")
            structure = network_builder.load_architecture_from_file(DEFAULT_ARCH_FILE)
        else:
            # Arquitectura fallback estándar
            structure = [
                (network_builder.LAYER_CONV1D, 32, 2, 'relu'),
                (network_builder.LAYER_LSTM, 64, 'relu'),
                (network_builder.LAYER_DROPOUT, 0.2),
                (network_builder.LAYER_DENSE, 32, 'relu')
            ]
    return network_builder.build_dynamic_model(input_shape, structure, output_dim=NUM_FEATURES)

def save_tensorflow_model(model, filepath):
    """
    Guarda el modelo entrenado en un archivo nativo de TensorFlow/Keras (.keras o .h5).
    Garantiza la persistencia completa de arquitectura, pesos entrenados y estado del optimizador.
    """
    try:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if not filepath.lower().endswith(('.keras', '.h5', '.tf')):
            filepath += '.keras'
        model.save(filepath)
        print(f"[TensorFlow] Modelo guardado exitosamente en: {filepath}")
        return filepath
    except Exception as e:
        print(f"Error al guardar modelo de TensorFlow en '{filepath}': {e}")
        raise e

def load_or_train_model(force_retrain=False, epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE,
                        callback=None, selected_files=None, save_path=DEFAULT_MODEL_PATH):
    """
    Carga el modelo guardado si existe; de lo contrario (o si force_retrain=True),
    entrena un nuevo modelo con el dataset y lo guarda.
    """
    if not force_retrain and os.path.exists(save_path):
        try:
            print(f"Cargando modelo neuronal existente desde: {save_path}")
            model = tf.keras.models.load_model(save_path)
            if callback:
                callback(f"Modelo cargado desde {os.path.basename(save_path)}")
            return model
        except Exception as e:
            print(f"No se pudo cargar el modelo guardado ({e}). Re-entrenando...")

    # Entrenar modelo
    return train_model(epochs=epochs, batch_size=batch_size, save_path=save_path,
                       callback=callback, selected_files=selected_files)

class TrainingProgressCallback(tf.keras.callbacks.Callback):
    """Callback para reportar progreso de entrenamiento tanto en CLI como en GUI."""
    def __init__(self, total_epochs, external_callback=None):
        super().__init__()
        self.total_epochs = total_epochs
        self.external_callback = external_callback

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get('loss', 0.0)
        val_loss = logs.get('val_loss', 0.0)
        msg = f"Época {epoch+1}/{self.total_epochs} - Pérdida (MSE): {loss:.4f} - Val Loss: {val_loss:.4f}"
        if (epoch + 1) % 5 == 0 or (epoch + 1) == self.total_epochs:
            print(msg)
        if self.external_callback:
            self.external_callback(epoch + 1, self.total_epochs, loss, val_loss)

def train_model(epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE, structure=None,
                save_path=DEFAULT_MODEL_PATH, callback=None, learning_rate=0.001,
                selected_files=None, log_callback=None):
    """
    Entrena el núcleo generativo sobre las piezas seleccionadas (o todas las de la carpeta).
    Convierte cada pieza a matriz relativa de 4 características.
    """
    # 1. Obtener y preparar datos
    matrices = load_midi_dataset(selected_files=selected_files, callback=log_callback, verbose=True)
    if len(matrices) == 0:
        raise ValueError("No se encontraron secuencias suficientes para entrenar.")

    X, y = prepare_sequences(matrices, SEQ_LENGTH)
    
    if len(X) == 0:
        raise ValueError("No se encontraron secuencias suficientes para entrenar.")
        
    msg_prep = f"Dataset de entrenamiento preparado: X={X.shape}, y={y.shape} (ventanas de {SEQ_LENGTH} notas relativas)"
    print(msg_prep)
    if log_callback:
        log_callback(msg_prep)

    # 2. Construir red
    model = build_model((SEQ_LENGTH, NUM_FEATURES), structure=structure)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse')

    # 3. Callbacks
    callbacks = [
        TrainingProgressCallback(epochs, external_callback=callback),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)
    ]

    # 4. Ajustar modelo
    msg_start = f"Entrenando modelo con TensorFlow por {epochs} épocas (Batch={batch_size})..."
    print(msg_start)
    if log_callback:
        log_callback(msg_start)

    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=0
    )

    # 5. Guardar modelo entrenado
    if save_path:
        save_tensorflow_model(model, save_path)

    return model

def finetune_model_on_melody(model, preferred_melody, epochs=15, learning_rate=0.0005,
                             save_path=DEFAULT_MODEL_PATH, callback=None):
    """
    Ajusta finamente los pesos de la red neuronal sobre la melodía preferida seleccionada
    por el usuario en la etapa de retroalimentación (feedback loop).
    """
    if len(preferred_melody) <= SEQ_LENGTH:
        print("La melodía preferida es demasiado corta para ajuste fino.")
        return model

    X_pref, y_pref = prepare_sequences([preferred_melody], SEQ_LENGTH)
    if len(X_pref) == 0:
        return model

    print(f"[Feedback] Ajustando red sobre la melodía preferida ({len(X_pref)} secuencias)...")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse')

    cb = [TrainingProgressCallback(epochs, external_callback=callback)]
    model.fit(X_pref, y_pref, epochs=epochs, batch_size=min(len(X_pref), 8), verbose=0, callbacks=cb)

    if save_path:
        try:
            save_tensorflow_model(model, save_path)
            print(f"[Feedback] Modelo reentrenado y guardado en: {save_path}")
        except Exception as e:
            print(f"Aviso al guardar: {e}")

    return model

def generate_melody(model, seed_sequence=None, length=16, temperature=0.7):
    """
    Genera una nueva melodía a partir de una secuencia semilla.
    temperature: introduce una variabilidad estocástica controlada en la predicción.
    """
    if seed_sequence is None:
        # Semilla diatónica estándar: Do - Re - Mi - Fa (duración 1.0 cada una)
        seed_sequence = np.array([
            [0.0, 1.0, 1.0, 0.0],
            [2.0, 1.0, 2.0, 1.0],
            [4.0, 1.0, 3.0, 1.0],
            [5.0, 1.0, 4.0, 0.5]
        ], dtype=np.float32)

    generated = list(seed_sequence)
    current_seq = np.array(seed_sequence, dtype=np.float32)

    for _ in range(length):
        input_seq = current_seq.reshape(1, SEQ_LENGTH, NUM_FEATURES)
        pred = model.predict(input_seq, verbose=0)[0].copy()

        # Inyección de variabilidad térmica en duraciones e intervalos
        if temperature > 0.0:
            noise = np.random.normal(0, 0.08 * temperature, size=pred.shape)
            pred += noise

        # Clampear valores a rangos musicales admisibles
        pred[0] = float(int(round(pred[0])) % 12)       # Pitch class en [0, 11]
        pred[1] = max(0.25, min(4.0, float(pred[1])))   # Duración relativa
        pred[2] = max(1.0, min(8.0, float(pred[2])))    # Grado escalar
        pred[3] = max(-6.0, min(6.0, float(pred[3])))   # Intervalo en tonos

        generated.append(pred)
        current_seq = np.vstack([current_seq[1:], pred])

    return np.array(generated)

def generate_candidate_population(model, num_candidates=6, length=16, base_seed=None):
    """
    Genera un conjunto de melodías candidatas variando ligeramente la temperatura
    para permitir la evaluación interactiva del compositor.
    """
    candidates = []
    temperatures = np.linspace(0.2, 1.0, num_candidates)
    
    for i, temp in enumerate(temperatures):
        mel = generate_melody(model, seed_sequence=base_seed, length=length, temperature=temp)
        candidates.append(mel)
        
    return candidates

def full_pipeline_generation(tonic=1, greek_mode=2, max_skips=2, max_leaps=1,
                             max_non_diatonic=0, length=16, start_note=60,
                             species_mode=decision_tree_filter.ESPECIE_COMPLETA,
                             cantus_firmus=None,
                             output_raw="melodia_generada_ia_cruda.mid",
                             output_filtered="melodia_generada_ia_filtrada.mid",
                             output_cf="bajo_cantus_firmus.mid",
                             model=None):
    """
    Ejecuta el pipeline completo de inferencia:
    Red Neuronal -> Melodía Cruda -> Filtro Árbol de Decisión de Fux (4 Especies) -> Melodía Filtrada -> Archivos MIDI.
    """
    if model is None:
        model = load_or_train_model()

    # Generar melodía cruda
    raw_matrix = generate_melody(model, length=length)

    # Filtrar mediante Árbol de Decisión y Contrapunto de 4 Especies
    filtered_matrix = decision_tree_filter.apply_decision_tree_filter(
        raw_matrix,
        tonic=tonic,
        greek_mode=greek_mode,
        max_skips=max_skips,
        max_leaps=max_leaps,
        max_non_diatonic=max_non_diatonic,
        start_note=start_note,
        species_mode=species_mode,
        cantus_firmus=cantus_firmus
    )

    # Exportar MIDIs con metaeventos normativos SMF 1.0
    key_sig = midi_processor.resolve_mido_key_signature(tonic=tonic, greek_mode=greek_mode)
    midi_processor.matrix_to_midi(raw_matrix, output_raw, start_note=start_note,
                                  key_signature=key_sig, track_name="Melodia_IA_Cruda")
    midi_processor.matrix_to_midi(filtered_matrix, output_filtered, start_note=start_note,
                                  key_signature=key_sig, track_name="Melodia_IA_Filtrada")

    # Exportar Cantus Firmus si corresponde
    if output_cf:
        if cantus_firmus is None:
            cf_pitches = decision_tree_filter.generar_bajo_funcional(len(raw_matrix), tonic=tonic, greek_mode=greek_mode, octave=3)
        elif isinstance(cantus_firmus, str) and os.path.exists(cantus_firmus):
            cf_pitches = decision_tree_filter.cargar_cantus_firmus_midi(cantus_firmus, target_length=len(raw_matrix))
            if cf_pitches is None:
                cf_pitches = decision_tree_filter.generar_bajo_funcional(len(raw_matrix), tonic=tonic, greek_mode=greek_mode, octave=3)
        else:
            cf_pitches = np.array(cantus_firmus, dtype=np.int32)
        mid_cf = mido.MidiFile()
        track = mido.MidiTrack()
        mid_cf.tracks.append(track)
        mid_cf.ticks_per_beat = 480
        for p in cf_pitches:
            track.append(mido.Message('note_on', note=int(p), velocity=70, time=0))
            track.append(mido.Message('note_off', note=int(p), velocity=70, time=480 * 2))
        mid_cf.save(output_cf)

    return raw_matrix, filtered_matrix

def main():
    parser = argparse.ArgumentParser(description='Generador de Melodías IA con Red Neuronal Paramétrica')
    parser.add_argument('--train', action='store_true', help='Forzar reentrenamiento del modelo con el dataset ampliado')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS, help='Número de épocas de entrenamiento')
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE, help='Tamaño del batch')
    parser.add_argument('--tonic', type=int, default=1, help='Tónica (1=C, ..., 12=B)')
    parser.add_argument('--mode', type=int, default=2, help='Modo griego (1=Jónico, 2=Dórico, ..., 7=Locrio)')
    parser.add_argument('--max-skips', type=int, default=2, help='Máximo de saltos de tercera')
    parser.add_argument('--max-leaps', type=int, default=1, help='Máximo de saltos amplios')
    parser.add_argument('--max-non-diatonic', type=int, default=1, help='Máximo de notas no diatónicas')
    parser.add_argument('--length', type=int, default=16, help='Longitud de la melodía generada (número de notas)')
    parser.add_argument('--all-midis', action='store_true', help='Entrenar con todos los archivos MIDI de la carpeta de datos')
    parser.add_argument('--midis', nargs='+', default=None, help='Lista de nombres de archivos MIDI específicos para entrenar')
    parser.add_argument('--save-model', default=DEFAULT_MODEL_PATH, help='Ruta para guardar el modelo entrenado de TensorFlow (.keras o .h5)')
    parser.add_argument('--output-raw', default='melodia_generada_ia_cruda.mid', help='Ruta para MIDI crudo')
    parser.add_argument('--output-filtered', default='melodia_generada_ia_filtrada.mid', help='Ruta para MIDI filtrado')

    args = parser.parse_args()

    print("=" * 65)
    print(" SISTEMA HÍBRIDO DE COMPOSICIÓN - NÚCLEO GENERATIVO IA ")
    print("=" * 65)

    if args.train or args.all_midis or args.midis:
        selected_files = args.midis if args.midis else None
        print(f"\n[Fase de Entrenamiento] Iniciando entrenamiento con TensorFlow ({args.epochs} épocas)...")
        if selected_files:
            print(f"  Piezas seleccionadas ({len(selected_files)}): {selected_files}")
        else:
            print(f"  Procesando TODOS los archivos MIDI de 'src/datos_entrada/'...")
        model = train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_path=args.save_model,
            selected_files=selected_files
        )
    else:
        model = load_or_train_model(epochs=args.epochs, batch_size=args.batch_size, save_path=args.save_model)

    print(f"\n[Fase de Generación] Parámetros: Tónica={args.tonic}, Modo={args.mode}")
    raw_mat, filt_mat = full_pipeline_generation(
        tonic=args.tonic,
        greek_mode=args.mode,
        max_skips=args.max_skips,
        max_leaps=args.max_leaps,
        max_non_diatonic=args.max_non_diatonic,
        length=args.length,
        output_raw=args.output_raw,
        output_filtered=args.output_filtered,
        model=model
    )

    print(f"\nGeneración finalizada con éxito:")
    print(f"  - MIDI crudo: {args.output_raw}")
    print(f"  - MIDI filtrado por Árbol de Decisión: {args.output_filtered}")

if __name__ == '__main__':
    main()
