"""
Módulo de Optimización Evolutiva de la Arquitectura Neuronal (Neuroevolución)
Tesis Doctoral - IA Generativa Paramétrica para Composición Musical
Autor: José Manuel Martínez Durán

Este módulo implementa la Etapa 4 de la tesis (Feedback Loop):
A partir de la selección interactiva de una melodía preferida por el usuario:
1. Codifica las capas de la red neuronal como cromosomas paramétricos.
2. Ejecuta un Algoritmo Genético sobre la arquitectura (cruce y mutación de capas, unidades, activaciones y dropout).
3. Evalúa la aptitud (fitness) de cada red candidata midiendo la asimilación del estilo de la melodía preferida y su coherencia armónica.
4. Actualiza 'arquitectura_tensor.txt' con el cromosoma campeón y archiva el historial.
5. Realiza un ajuste fino (fine-tuning) sobre el modelo con la nueva arquitectura para consolidar la preferencia del compositor.
"""

import os
import shutil
import random
import copy
from datetime import datetime
import numpy as np
import tensorflow as tf

import constructor_red as network_builder
import procesador_midi as midi_processor
import generador_melodias as melody_gen
import filtro_arbol_decision as decision_tree_filter

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ARCH_FILE = os.path.join(SRC_DIR, 'arquitectura_tensor.txt')
HIST_DIR = os.path.join(SRC_DIR, 'historial_arquitecturas')

# Opciones válidas de genes paramétricos para mutación
VALID_DENSE_UNITS = [16, 32, 64, 128]
VALID_LSTM_UNITS = [32, 64, 128, 256]
VALID_CONV_FILTERS = [16, 32, 64]
VALID_CONV_KERNELS = [2, 3]
VALID_ACTIVATIONS = [1, 2, 5, 6] # 1: relu, 2: tanh, 5: selu, 6: elu
VALID_DROPOUT_RATES = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]

def ensure_history_dir():
    os.makedirs(HIST_DIR, exist_ok=True)

def load_base_architecture():
    """Carga la arquitectura actual desde archivo o devuelve la arquitectura estándar."""
    if os.path.exists(ARCH_FILE):
        try:
            return network_builder.load_architecture_from_file(ARCH_FILE)
        except Exception:
            pass
    return [
        [6, 32, 2, 1, 1], # Conv1D
        [3, 64, 1, 1, 0], # LSTM
        [4, 0.2, 0, 0, 0], # Dropout
        [1, 32, 1, 0, 0]  # Dense
    ]

def save_architecture_to_file(chromosome, filepath):
    """Guarda un cromosoma de arquitectura en el formato especificado en arquitectura_tensor.txt."""
    with open(filepath, 'w') as f:
        f.write("# Arquitectura de Red Neuronal Paramétrica para Tesis de Melodías\n")
        f.write("# Cada fila representa una capa con sus parámetros: [tipo_capa, p1, p2, p3, p4]\n")
        f.write("# Tipos: 1=Dense, 2=Conv2D, 3=LSTM, 4=Dropout, 5=Flatten, 6=Conv1D\n")
        f.write("# Activaciones: 0:linear, 1:relu, 2:tanh, 3:sigmoid, 5:selu, 6:elu\n#\n")
        for i, layer in enumerate(chromosome, 1):
            row_vals = [float(v) for v in layer]
            # Asegurar longitud 5
            while len(row_vals) < 5:
                row_vals.append(0.0)
            layer_type = int(row_vals[0])
            desc = ""
            if layer_type == network_builder.LAYER_CONV1D:
                desc = f"# Capa {i}: Conv1D, {int(row_vals[1])} filtros, kernel {int(row_vals[2])}, act {int(row_vals[3])}"
            elif layer_type == network_builder.LAYER_LSTM:
                desc = f"# Capa {i}: LSTM, {int(row_vals[1])} unidades, act {int(row_vals[2])}"
            elif layer_type == network_builder.LAYER_DROPOUT:
                desc = f"# Capa {i}: Dropout rate {row_vals[1]:.2f}"
            elif layer_type == network_builder.LAYER_DENSE:
                desc = f"# Capa {i}: Dense, {int(row_vals[1])} unidades, act {int(row_vals[2])}"
            
            f.write(f"{desc}\n")
            f.write(", ".join(f"{v:g}" for v in row_vals[:5]) + "\n")

def mutate_architecture(chromosome, mutation_rate=0.3):
    """
    Introduce mutaciones en los genes de la arquitectura:
    - Modifica unidades de neuronas en capas LSTM o Dense.
    - Modifica filtros o kernel en Conv1D.
    - Modifica tasas de Dropout.
    - Modifica funciones de activación.
    - Ocasionalmente añade o permuta una capa.
    """
    mutated = copy.deepcopy(chromosome)
    
    for layer in mutated:
        if random.random() < mutation_rate:
            layer_type = int(layer[0])
            
            if layer_type == network_builder.LAYER_DENSE:
                # Mutar unidades o activación
                if random.random() < 0.6:
                    layer[1] = random.choice(VALID_DENSE_UNITS)
                else:
                    layer[2] = random.choice(VALID_ACTIVATIONS)
                    
            elif layer_type == network_builder.LAYER_LSTM:
                # Mutar unidades o activación
                if random.random() < 0.6:
                    layer[1] = random.choice(VALID_LSTM_UNITS)
                else:
                    layer[2] = random.choice(VALID_ACTIVATIONS)
                    
            elif layer_type == network_builder.LAYER_CONV1D:
                # Mutar filtros o kernel
                if random.random() < 0.5:
                    layer[1] = random.choice(VALID_CONV_FILTERS)
                else:
                    layer[2] = random.choice(VALID_CONV_KERNELS)
                    
            elif layer_type == network_builder.LAYER_DROPOUT:
                layer[1] = random.choice(VALID_DROPOUT_RATES)

    # Mutación estructural ocasional: insertar o remover capa intermedia (respetando min 2 y max 6 capas)
    if random.random() < (mutation_rate * 0.5):
        if len(mutated) < 5 and random.random() > 0.5:
            # Insertar capa Dense o Dropout adicional antes de la capa final
            insert_pos = max(1, len(mutated) - 1)
            new_layer = [network_builder.LAYER_DENSE, random.choice([32, 64]), 1, 0, 0]
            mutated.insert(insert_pos, new_layer)
        elif len(mutated) > 3:
            # Remover una capa intermedia (evitar remover la única recurrente)
            removable_idx = [i for i, l in enumerate(mutated) if i > 0 and i < len(mutated) - 1]
            if removable_idx:
                idx_to_remove = random.choice(removable_idx)
                mutated.pop(idx_to_remove)

    return mutated

def crossover_architectures(parent_a, parent_b):
    """
    Operador de cruce (crossover) para arquitecturas neuronales:
    Recombina bloques de capas de dos progenitores.
    """
    min_len = min(len(parent_a), len(parent_b))
    if min_len <= 2:
        return copy.deepcopy(parent_a)
        
    cut = random.randint(1, min_len - 1)
    child = copy.deepcopy(parent_a[:cut]) + copy.deepcopy(parent_b[cut:])
    return child

def evaluate_architecture_fitness(arch, preferred_melody, tonic=1, greek_mode=2,
                                  seq_length=4, fast_epochs=4):
    """
    Evalúa la aptitud (fitness) de una arquitectura con respecto a la melodía preferida:
    1. Compila la red neuronal especificada por el cromosoma.
    2. Entrena rápidamente (fast_epochs) sobre las secuencias de la melodía preferida.
    3. Mide la pérdida cuadrática media (MSE) de reconstrucción.
    4. Genera una predicción y mide la adhesión diatónica y la suavidad de conducción de voces.
    5. Retorna un valor de fitness escalar (mayor es mejor) y un desglose detallado.
    """
    try:
        # Preparar secuencias
        X_eval, y_eval = melody_gen.prepare_sequences([preferred_melody], seq_length=seq_length)
        if len(X_eval) == 0:
            # Si la melodía es corta, duplicamos para tener suficiente contexto
            augmented = np.vstack([preferred_melody, preferred_melody])
            X_eval, y_eval = melody_gen.prepare_sequences([augmented], seq_length=seq_length)

        # Construir modelo candidato
        tf.keras.backend.clear_session()
        model = network_builder.build_dynamic_model(
            input_shape=(seq_length, 4),
            layer_configs=arch,
            output_dim=4
        )
        
        # Entrenar de forma ligera
        history = model.fit(
            X_eval, y_eval,
            epochs=fast_epochs,
            batch_size=min(len(X_eval), 8),
            verbose=0
        )
        
        final_loss = float(history.history['loss'][-1])
        
        # Generar melodía de prueba a partir del inicio de la melodía preferida
        seed = preferred_melody[:seq_length]
        pred_melody = melody_gen.generate_melody(model, seed_sequence=seed, length=12, temperature=0.2)
        
        # Evaluar coherencia tonal
        root_note = (tonic - 1) % 12
        scale_intervals = midi_processor.resolve_scale_intervals(greek_mode)
        diatonic_notes = set([(root_note + i) % 12 for i in scale_intervals])
        
        diatonic_count = 0
        leaps_count = 0
        total_notes = len(pred_melody)
        
        for row in pred_melody:
            pc = int(round(row[0])) % 12
            if pc in diatonic_notes:
                diatonic_count += 1
            # Intervalo en semitonos
            semitones = abs(float(row[3]) * 2.0)
            if semitones >= 5.0:
                leaps_count += 1
                
        diatonic_ratio = diatonic_count / max(1, total_notes)
        smoothness_ratio = 1.0 - (leaps_count / max(1, total_notes))
        
        # Penalización leve por exceso de parámetros (favorecer parsimonia)
        param_count = model.count_params()
        complexity_penalty = (param_count / 200000.0) * 2.0
        
        # Fórmula de Fitness unificada
        # 1. Ajuste a la melodía preferida (inverso del loss)
        loss_score = 50.0 / (1.0 + final_loss)
        # 2. Respeto armónico y suavidad
        tonal_score = 30.0 * diatonic_ratio
        voice_leading_score = 20.0 * smoothness_ratio
        
        total_fitness = max(1.0, float(loss_score + tonal_score + voice_leading_score - complexity_penalty))
        
        return total_fitness, {
            'loss': final_loss,
            'diatonic_ratio': diatonic_ratio,
            'smoothness_ratio': smoothness_ratio,
            'params': param_count,
            'fitness': total_fitness
        }
        
    except Exception as e:
        # En caso de incompatibilidad de arquitectura o error de dimensiones
        return 0.1, {'error': str(e), 'fitness': 0.1}

def run_neuroevolution(preferred_melody, tonic=1, greek_mode=2,
                       pop_size=6, generations=4, mutation_rate=0.35,
                       callback=None):
    """
    Ejecuta el Algoritmo Genético interactivo sobre las capas de la red neuronal:
    - Población de cromosomas arquitectónicos.
    - Evaluación de aptitud guiada por la melodía preferida.
    - Selección, cruce y mutación.
    - Guarda la arquitectura óptima y re-entrena el modelo.
    """
    ensure_history_dir()
    base_arch = load_base_architecture()
    
    if callback:
        callback(f"Iniciando Neuroevolución (Población: {pop_size}, Generaciones: {generations})...")

    # 1. Crear población inicial alrededor de la arquitectura actual
    population = [copy.deepcopy(base_arch)]
    for _ in range(pop_size - 1):
        mut_candidate = mutate_architecture(base_arch, mutation_rate=0.4)
        population.append(mut_candidate)

    best_overall_arch = None
    best_overall_fitness = -1.0
    best_overall_info = None

    history_log = []

    for gen in range(generations):
        gen_evals = []
        if callback:
            callback(f"--- Generación Evolutiva {gen+1}/{generations} ---")

        for ind_idx, arch in enumerate(population):
            fitness, info = evaluate_architecture_fitness(
                arch, preferred_melody, tonic=tonic, greek_mode=greek_mode
            )
            gen_evals.append((fitness, arch, info))
            
            if fitness > best_overall_fitness:
                best_overall_fitness = fitness
                best_overall_arch = copy.deepcopy(arch)
                best_overall_info = info

            if callback:
                callback(f"  Individuo {ind_idx+1}: Fitness = {fitness:.2f} (Loss: {info.get('loss', 99):.3f}, Diatónico: {info.get('diatonic_ratio', 0)*100:.1f}%)")

        # Ordenar por aptitud descendente
        gen_evals.sort(key=lambda x: x[0], reverse=True)
        gen_best_fit = gen_evals[0][0]
        history_log.append({
            'generacion': gen + 1,
            'mejor_fitness': gen_best_fit,
            'fitness_promedio': np.mean([g[0] for g in gen_evals])
        })

        # Si es la última generación, no recombinar
        if gen == generations - 1:
            break

        # Selección Elitista: Los 2 mejores pasan directo
        new_pop = [copy.deepcopy(gen_evals[0][1]), copy.deepcopy(gen_evals[1][1])]

        # Generar descendientes
        top_candidates = [g[1] for g in gen_evals[:3]]
        while len(new_pop) < pop_size:
            p_a = random.choice(top_candidates)
            p_b = random.choice(top_candidates)
            child = crossover_architectures(p_a, p_b)
            child = mutate_architecture(child, mutation_rate=mutation_rate)
            new_pop.append(child)

        population = new_pop

    # 2. Respaldar arquitectura previa y guardar campeón
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(HIST_DIR, f"arquitectura_previa_{timestamp}.txt")
    if os.path.exists(ARCH_FILE):
        shutil.copy(ARCH_FILE, backup_path)

    champion_save_path = os.path.join(HIST_DIR, f"arquitectura_campeona_{timestamp}.txt")
    save_architecture_to_file(best_overall_arch, champion_save_path)
    # Actualizar archivo activo
    save_architecture_to_file(best_overall_arch, ARCH_FILE)

    if callback:
        callback(f"\n¡Neuroevolución completada! Mejor Fitness alcanzado: {best_overall_fitness:.2f}")
        callback(f"Nueva arquitectura guardada en: arquitectura_tensor.txt")
        callback(f"Ajustando finamente (fine-tuning) el modelo con la melodía preferida...")

    # 3. Construir y ajustar finamente el modelo final con la nueva arquitectura
    tf.keras.backend.clear_session()
    model = melody_gen.build_model(structure=best_overall_arch)
    
    # Entrenar/ajustar sobre la melodía preferida para transferir los pesos estéticos
    model = melody_gen.finetune_model_on_melody(
        model,
        preferred_melody,
        epochs=15,
        save_path=melody_gen.DEFAULT_MODEL_PATH,
        callback=lambda ep, tot, l, vl: callback(f"  Fine-Tuning Época {ep}/{tot} - Loss: {l:.4f}") if callback else None
    )

    return {
        'best_architecture': best_overall_arch,
        'best_fitness': best_overall_fitness,
        'info': best_overall_info,
        'history': history_log,
        'model': model
    }

def describe_architecture(chromosome):
    """Devuelve un resumen textual legible de las capas de la arquitectura."""
    lines = []
    for i, row in enumerate(chromosome, 1):
        ltype = int(row[0])
        p1 = row[1] if len(row) > 1 else 0
        p2 = row[2] if len(row) > 2 else 0
        p3 = row[3] if len(row) > 3 else 0
        
        if ltype == network_builder.LAYER_CONV1D:
            lines.append(f"Capa {i}: Conv1D (Filtros: {int(p1)}, Kernel: {int(p2)})")
        elif ltype == network_builder.LAYER_LSTM:
            act_name = network_builder.ACTIVATION_MAPPING.get(int(p2), 'relu')
            lines.append(f"Capa {i}: LSTM (Unidades: {int(p1)}, Activación: {act_name})")
        elif ltype == network_builder.LAYER_DROPOUT:
            lines.append(f"Capa {i}: Dropout (Tasa: {p1:.2f})")
        elif ltype == network_builder.LAYER_DENSE:
            act_name = network_builder.ACTIVATION_MAPPING.get(int(p2), 'relu')
            lines.append(f"Capa {i}: Densa (Neuronas: {int(p1)}, Activación: {act_name})")
        elif ltype == network_builder.LAYER_FLATTEN:
            lines.append(f"Capa {i}: Aplanar (Flatten)")
    return "\n".join(lines)

if __name__ == '__main__':
    print("Probando optimizador de arquitectura...")
    sample_melody = np.array([
        [0.0, 1.0, 1.0, 0.0],
        [2.0, 1.0, 2.0, 1.0],
        [4.0, 1.0, 3.0, 1.0],
        [5.0, 2.0, 4.0, 0.5],
        [7.0, 2.0, 5.0, 1.0],
        [9.0, 1.0, 6.0, 1.0],
        [11.0, 1.0, 7.0, 1.0],
        [0.0, 4.0, 1.0, 0.5]
    ], dtype=np.float32)

    res = run_neuroevolution(
        sample_melody,
        tonic=1,
        greek_mode=1,
        pop_size=4,
        generations=2,
        callback=print
    )
    print("\nArquitectura ganadora:")
    print(describe_architecture(res['best_architecture']))
