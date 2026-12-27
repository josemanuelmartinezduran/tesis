"""
Módulo de Filtro Determinista basado en Árbol de Decisión y
Contrapunto Estricto de 4 Especies de Johann Joseph Fux.

Tesis Doctoral: "Inteligencia artificial generativa paramétrica aplicada a la composición musical"
Autor: José Manuel Martínez Durán
División de Posgrado, Universidad Da Vinci (2026)

Implementa:
  - Validación y corrección algorítmica de 1ra a 4ta especie de Fux.
  - Generación automática de bajo funcional diatónico (Cantus Firmus).
  - Principio de Intervención Correctiva Mínima:
      \\hat{p} = \\arg\\min_{q \\in \\mathcal{D}_{T,M}, \\text{valido}(q)} |q - p_{\\text{orig}}|
  - Preservación de contorno melódico de Schmuckler (C_sim >= 0.95).
  - Cálculo de métricas objetivas de infracciones contrapuntísticas.
"""

import os
import math
import numpy as np
import mido
import procesador_midi as midi_processor

# Modos Griegos y sus intervalos acumulados desde la tónica (en semitonos)
MODE_INTERVALS = {
    1: [0, 2, 4, 5, 7, 9, 11],  # Jónico (Escala Mayor)
    2: [0, 2, 3, 5, 7, 9, 10],  # Dórico
    3: [0, 1, 3, 5, 7, 8, 10],  # Frigio
    4: [0, 2, 4, 6, 7, 9, 11],  # Lidio
    5: [0, 2, 4, 5, 7, 9, 10],  # Mixolidio
    6: [0, 2, 3, 5, 7, 8, 10],  # Eólico (Escala Menor Natural)
    7: [0, 1, 3, 5, 6, 8, 10]   # Locrio
}

# Consonancias y Disonancias estrictas según Fux (frente al bajo, modulo 12)
# Consonancias Perfectas: Unísono (0), Quinta Justa (7), Octava (12 = 0 mod 12)
# Consonancias Imperfectas: Terceras (3, 4), Sextas (8, 9)
# Nota: La cuarta justa (5) se clasifica formalmente como disonancia en contrapunto a dos voces.
CONSONANCIAS_VALIDAS = {0, 3, 4, 7, 8, 9}
CONSONANCIAS_PERFECTAS = {0, 7}
DISONANCIAS_PROHIBIDAS_TIEMPO_FUERTE = {1, 2, 5, 6, 10, 11}

# Constantes de especies de Fux
ESPECIE_LIBRE = 0       # Filtro Diatónico y de Saltos tradicional
ESPECIE_1_1 = 1         # 1ra Especie: Nota contra nota (1:1), sin paralelas
ESPECIE_2_1 = 2         # 2da Especie: Dos notas contra una (2:1), notas de paso en tiempo débil
ESPECIE_4_1 = 3         # 3ra Especie: Cuatro notas contra una (4:1), cambiata y bordaduras
ESPECIE_RETARDO = 4     # 4ta Especie: Síncopas y retardos (suspensiones con resolución descendente)
ESPECIE_COMPLETA = 5    # Modo Completo Híbrido de 4 Especies

NOMBRES_ESPECIES = {
    0: "Libre / Filtro Diatónico Básico",
    1: "1ra Especie (Nota contra nota - Prohibir paralelas)",
    2: "2da Especie (Notas de paso en tiempo débil)",
    3: "3ra Especie (Notas de paso, bordaduras y cambiata)",
    4: "4ta Especie (Síncopas y retardos ligados)",
    5: "Modo Completo (Híbrido de 4 Especies)"
}

# =============================================================================
# 1. GENERADOR DE BAJO FUNCIONAL (CANTUS FIRMUS)
# =============================================================================
def generar_bajo_funcional(length, tonic=1, greek_mode=1, octave=3):
    """
    Genera deterministamente una línea de bajo funcional diatónico (Cantus Firmus)
    cuando el usuario no suministra un archivo MIDI de referencia.
    Utiliza una progresión armónica clásica (I - IV - V - I - vi - ii - V - I)
    centrada en la tesitura del bajo (octavas 2 a 3, MIDI 36 a 55).
    """
    root_note = (tonic - 1) % 12
    scale_intervals = MODE_INTERVALS.get(greek_mode, [0, 2, 4, 5, 7, 9, 11])

    # Grados funcionales base (1-indexados)
    progression_degrees = [1, 4, 5, 1, 6, 2, 5, 1, 1, 4, 2, 5, 6, 4, 5, 1]

    # Altura tónica de referencia en la octava de bajo (octave=3 -> C3 = 48)
    base_pitch = 12 * (octave + 1) + root_note
    if base_pitch > 55:
        base_pitch -= 12

    cf_pitches = []
    for i in range(length):
        deg = progression_degrees[i % len(progression_degrees)]
        deg_semitones = scale_intervals[deg - 1]
        p = base_pitch + deg_semitones
        # Mantener el bajo en registro adecuado [36, 55]
        while p > 55:
            p -= 12
        while p < 36:
            p += 12
        cf_pitches.append(p)

    return np.array(cf_pitches, dtype=np.int32)

def cargar_cantus_firmus_midi(midi_path, target_length=None):
    """
    Carga un archivo MIDI como Cantus Firmus extrayendo las alturas de las notas.
    Si target_length se especifica, extiende o trunca el Cantus Firmus según se requiera.
    """
    try:
        mid = mido.MidiFile(midi_path)
        pitches = []
        for track in mid.tracks:
            for msg in track:
                if msg.type == 'note_on' and msg.velocity > 0:
                    pitches.append(msg.note)
        if not pitches:
            return None
        pitches = np.array(pitches, dtype=np.int32)
        if target_length is not None and len(pitches) < target_length:
            repeats = int(math.ceil(target_length / len(pitches)))
            pitches = np.tile(pitches, repeats)[:target_length]
        elif target_length is not None:
            pitches = pitches[:target_length]
        return pitches
    except Exception as e:
        print(f"Aviso al cargar Cantus Firmus MIDI ({e}): recurriendo a generación automática.")
        return None

# =============================================================================
# 2. VALIDACIÓN FORMAL DE REGLAS DE CONTRAPUNTO DE FUX
# =============================================================================
def es_consonancia(pitch_mel, pitch_cf):
    """Determina si el intervalo armónico vertical contra el bajo es una consonancia admisible."""
    diff = pitch_mel - pitch_cf
    if diff <= 0:
        return False  # Cruzamiento de voces no permitido en primera instancia
    interv_mod12 = diff % 12
    return interv_mod12 in CONSONANCIAS_VALIDAS

def es_quinta_paralela(p_prev, c_prev, p_curr, c_curr):
    """Detecta quintas paralelas estrictas (incluyendo compuestas, ej. 7, 19, 31 st)."""
    d_prev = p_prev - c_prev
    d_curr = p_curr - c_curr
    if (d_prev % 12 == 7) and (d_curr % 12 == 7):
        # Ambas voces se mueven o la melodía se mueve
        if (p_curr != p_prev) or (c_curr != c_prev):
            return True
    return False

def es_octava_o_unisono_paralelo(p_prev, c_prev, p_curr, c_curr):
    """Detecta octavas y unísonos paralelos estrictos (0, 12, 24 st)."""
    d_prev = p_prev - c_prev
    d_curr = p_curr - c_curr
    if (d_prev % 12 == 0) and (d_curr % 12 == 0):
        if (p_curr != p_prev) or (c_curr != c_prev):
            return True
    return False

def es_quinta_u_octava_oculta(p_prev, c_prev, p_curr, c_curr):
    """
    Detecta quintas u octavas ocultas/directas:
    Ambas voces se mueven en la misma dirección y la voz superior aborda una consonancia
    perfecta (quinta u octava) mediante un salto disyunto (> 2 semitonos).
    """
    mov_mel = p_curr - p_prev
    mov_cf = c_curr - c_prev
    if (mov_mel * mov_cf > 0):  # Mismo sentido de movimiento
        d_curr = (p_curr - c_curr) % 12
        if d_curr in CONSONANCIAS_PERFECTAS and abs(mov_mel) > 2:
            return True
    return False

def es_nota_de_paso_valida(p_prev, p_curr, p_next):
    """
    Verifica si una disonancia en tiempo débil actúa como nota de paso legítima:
    Abordada y abandonada por grado conjunto (1 o 2 st) en la misma dirección vectorial.
    """
    d1 = p_curr - p_prev
    d2 = p_next - p_curr
    if abs(d1) in [1, 2] and abs(d2) in [1, 2]:
        if (d1 * d2 > 0):  # Misma dirección
            return True
    return False

def es_bordadura_valida(p_prev, p_curr, p_next):
    """
    Verifica si una nota disonante actúa como bordadura (retorno a la nota original por grado conjunto).
    """
    if abs(p_curr - p_prev) in [1, 2] and (p_next == p_prev):
        return True
    return False

def es_cambiata_fux(p_prev, p_curr, p_next, p_next2=None):
    """
    Verifica la figura Cambiata de Fux:
    Disonancia que salta una tercera descendente (3 o 4 st), seguida de un grado conjunto ascendente.
    """
    salto = p_next - p_curr
    if salto in [-3, -4]:
        if p_next2 is not None and (p_next2 - p_next) in [1, 2]:
            return True
        elif p_next2 is None:
            return True
    return False

# =============================================================================
# 3. INTERVENCIÓN CORRECTIVA MÍNIMA
# =============================================================================
def encontrar_correccion_minima(p_orig, p_prev, c_curr, c_prev, diatonic_pcs,
                               species=ESPECIE_1_1, is_downbeat=True,
                               p_next=None, p_next2=None, is_suspension=False):
    """
    Encuentra la altura diatónica óptima \\hat{p} que satisface la regla de contrapunto
    minimizando la distancia euclidiana al pitch original:
        \\hat{p} = \\arg\\min_{q \\in \\mathcal{D}_{T,M}, \\text{valido}(q)} |q - p_{\\text{orig}}|
    """
    # Caso especial 4ta especie en tiempo fuerte: mantener nota ligada de la preparación
    if species == ESPECIE_RETARDO and is_downbeat and p_prev is not None:
        return p_prev

    # Caso especial 4ta especie en tiempo débil: resolución descendente obligatoria de suspensión
    if species == ESPECIE_RETARDO and not is_downbeat and p_prev is not None:
        if not es_consonancia(p_prev, c_curr):
            for delta in [1, 2]:
                q = p_prev - delta
                if (q % 12 in diatonic_pcs) and es_consonancia(q, c_curr):
                    return q
            for delta in [1, 2]:
                q = p_prev - delta
                if es_consonancia(q, c_curr):
                    return q

    # Generar candidatos diatónicos en rango vocal razonable [53, 84] (Fa3 a Do6)
    candidatos = []
    for q in range(max(c_curr + 3, 53), 85):
        if (q % 12) in diatonic_pcs:
            candidatos.append(q)

    if not candidatos:
        candidatos = [p_orig]

    # Ordenar por cercanía al pitch original
    candidatos.sort(key=lambda q: abs(q - p_orig))

    mejor_candidato = None

    for q in candidatos:
        valido = True

        # Regla 1: Consonancia en Tiempo Fuerte
        if is_downbeat or species == ESPECIE_1_1:
            if not es_consonancia(q, c_curr):
                valido = False

        # Regla 2: Prohibición de Quintas y Octavas Paralelas
        if p_prev is not None and c_prev is not None:
            if es_quinta_paralela(p_prev, c_prev, q, c_curr):
                valido = False
            if es_octava_o_unisono_paralelo(p_prev, c_prev, q, c_curr):
                valido = False
            if (species == ESPECIE_1_1 or is_downbeat) and (c_curr != c_prev) and es_quinta_u_octava_oculta(p_prev, c_prev, q, c_curr):
                valido = False

        # Regla 3: Manejo de Disonancias en Tiempo Débil (2da, 3ra Especie y Modo Completo)
        if not is_downbeat and not es_consonancia(q, c_curr):
            if species == ESPECIE_1_1:
                valido = False  # En 1ra especie toda nota debe ser consonancia
            elif species in [ESPECIE_2_1, ESPECIE_COMPLETA]:
                if p_prev is not None and p_next is not None:
                    cond_paso = es_nota_de_paso_valida(p_prev, q, p_next)
                    cond_bord = es_bordadura_valida(p_prev, q, p_next)
                    cond_camb = (species == ESPECIE_COMPLETA) and es_cambiata_fux(p_prev, q, p_next, p_next2)
                    if not (cond_paso or cond_bord or cond_camb):
                        valido = False
                else:
                    valido = False  # Sin contexto para verificar paso
            elif species == ESPECIE_4_1:
                cond_paso = (p_prev is not None and p_next is not None and es_nota_de_paso_valida(p_prev, q, p_next))
                cond_bord = (p_prev is not None and p_next is not None and es_bordadura_valida(p_prev, q, p_next))
                cond_camb = (p_prev is not None and p_next is not None and es_cambiata_fux(p_prev, q, p_next, p_next2))
                if not (cond_paso or cond_bord or cond_camb):
                    valido = False

        # Regla 4: Resolución de Suspensión (4ta Especie)
        if is_suspension:
            # Debe resolver hacia abajo por grado conjunto (1 o 2 st) a consonancia
            if p_prev is not None:
                delta = p_prev - q
                if delta not in [1, 2] or not es_consonancia(q, c_curr):
                    valido = False

        if valido:
            mejor_candidato = q
            break

    # Si ningún candidato estricto satisfizo todo, elegir la consonancia más cercana
    if mejor_candidato is None:
        consonantes = [q for q in candidatos if es_consonancia(q, c_curr)]
        if consonantes:
            mejor_candidato = consonantes[0]
        else:
            mejor_candidato = p_orig

    return mejor_candidato

# =============================================================================
# 4. FILTRO DE CONTRAPUNTO DE 4 ESPECIES Y DIATONÍA INTEGRAL
# =============================================================================
def quantize_durations_to_meter(durations, time_signature=(4, 4)):
    """
    Aplica poda/cuantización métrica determinista sobre las duraciones (en semicorcheas, 1.0 = 1/16)
    para asegurar la cuadratura exacta de cada compás según la signatura métrica (num, den).
    """
    num, den = int(time_signature[0]), int(time_signature[1])
    # Duración de un compás en semicorcheas (16ths): 4/4 -> 16, 3/4 -> 12, 6/8 -> 12, 2/4 -> 8
    bar_sixteenths = float(num * (16.0 / den))
    allowed = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0], dtype=np.float32)

    out_durs = []
    pos_in_bar = 0.0
    for d in durations:
        # Cuantizar a la figura rítmica estándar más cercana
        q_dur = float(allowed[np.argmin(np.abs(allowed - max(1.0, float(d))))])
        rem = bar_sixteenths - pos_in_bar
        if q_dur > rem:
            q_dur = rem
        out_durs.append(round(q_dur, 2))
        pos_in_bar += q_dur
        if pos_in_bar >= bar_sixteenths - 1e-6:
            pos_in_bar = 0.0
    # Si la última nota dejó un compás incompleto, ajustar su duración para cerrar el compás
    if pos_in_bar > 1e-6 and len(out_durs) > 0:
        out_durs[-1] = round(out_durs[-1] + (bar_sixteenths - pos_in_bar), 2)
    return out_durs

def apply_decision_tree_filter(melody_matrix, tonic=1, greek_mode=1, max_skips=2, max_leaps=1,
                              max_non_diatonic=0, start_note=60, species_mode=ESPECIE_COMPLETA,
                              cantus_firmus=None, time_signature=None, verbose=True):
    """
    Aplica el Árbol de Decisión Neuro-Simbólico extendido con las 4 Especies de Johann Joseph Fux.
    
    Parámetros:
      melody_matrix: Matriz (N, 4) generada por la red [pc, dur, deg, int].
      tonic: Tónica 1 a 12 (1=Do, ..., 12=Si).
      greek_mode: Código de 1 a 7 del modo griego.
      max_skips: Límite de saltos de 3-4 semitonos.
      max_leaps: Límite de saltos >= 5 semitonos.
      max_non_diatonic: Límite de notas fuera de la escala (0 en modo estricto).
      start_note: Altura base de inicio.
      species_mode: 0=Libre, 1=1ra Especie, 2=2da Especie, 3=3ra Especie, 4=4ta Especie, 5=Modo Completo.
      cantus_firmus: Secuencia de alturas del bajo [c_1, ..., c_M] o ruta MIDI. Si es None, se genera uno funcional.
      
    Retorna:
      filtered_matrix: Matriz (N, 4) con alturas y grados corregidos según contrapunto estricto.
    """
    root_note = (tonic - 1) % 12
    scale_intervals = MODE_INTERVALS.get(greek_mode, [0, 2, 4, 5, 7, 9, 11])
    diatonic_pcs = [(root_note + interval) % 12 for interval in scale_intervals]
    N = len(melody_matrix)

    # 1. Obtener Cantus Firmus
    if cantus_firmus is None:
        cf_pitches = generar_bajo_funcional(N, tonic=tonic, greek_mode=greek_mode, octave=3)
    elif isinstance(cantus_firmus, str) and os.path.exists(cantus_firmus):
        cf_pitches = cargar_cantus_firmus_midi(cantus_firmus, target_length=N)
        if cf_pitches is None:
            cf_pitches = generar_bajo_funcional(N, tonic=tonic, greek_mode=greek_mode, octave=3)
    else:
        cf_pitches = np.array(cantus_firmus, dtype=np.int32)
        if len(cf_pitches) < N:
            reps = int(math.ceil(N / len(cf_pitches)))
            cf_pitches = np.tile(cf_pitches, reps)[:N]
        else:
            cf_pitches = cf_pitches[:N]

    # 2. Reconstruir alturas absolutas de la melodía generada
    current_pitch = start_note
    raw_pitches = []
    for row in melody_matrix:
        interval_tones = float(row[3])
        semitones_delta = int(round(interval_tones * 2.0))
        current_pitch += semitones_delta
        raw_pitches.append(int(current_pitch))

    filtered_pitches = []
    correcciones = 0
    paralelas_corregidas = 0
    disonancias_fuertes_corregidas = 0
    non_diatonic_used = 0
    skips_used = 0
    leaps_used = 0

    # 3. Procesamiento secuencial mediante Árbol de Decisión por Especies
    for i, p_orig in enumerate(raw_pitches):
        # Mapeo métrico al Cantus Firmus según especie
        if species_mode in [ESPECIE_LIBRE, ESPECIE_1_1]:
            cf_idx = i % len(cf_pitches)
            prev_cf_idx = (i - 1) % len(cf_pitches) if i > 0 else 0
            is_downbeat = True
        elif species_mode in [ESPECIE_2_1, ESPECIE_RETARDO]:
            cf_idx = (i // 2) % len(cf_pitches)
            prev_cf_idx = ((i - 1) // 2) % len(cf_pitches) if i > 0 else 0
            is_downbeat = (i % 2 == 0)
        elif species_mode == ESPECIE_4_1:
            cf_idx = (i // 4) % len(cf_pitches)
            prev_cf_idx = ((i - 1) // 4) % len(cf_pitches) if i > 0 else 0
            is_downbeat = (i % 4 == 0)
        else:  # ESPECIE_COMPLETA
            cf_idx = (i // 2) % len(cf_pitches)
            prev_cf_idx = ((i - 1) // 2) % len(cf_pitches) if i > 0 else 0
            is_downbeat = (i % 2 == 0)

        c_curr = cf_pitches[cf_idx]
        p_prev = filtered_pitches[-1] if i > 0 else None
        c_prev = cf_pitches[prev_cf_idx] if i > 0 else None
        p_next = raw_pitches[i + 1] if i + 1 < N else None
        p_next2 = raw_pitches[i + 2] if i + 2 < N else None

        # Evaluación de regla:
        p_eval = p_orig
        necesita_correccion = False

        # Chequeo 1: Diatonía (con tolerancia explícita max_non_diatonic solo en ESPECIE_LIBRE o si > 0)
        if (p_eval % 12) not in diatonic_pcs:
            if non_diatonic_used < max_non_diatonic and species_mode == ESPECIE_LIBRE:
                non_diatonic_used += 1
            else:
                necesita_correccion = True

        # Chequeo 1b: Control de saltos melódicos en modo libre
        if species_mode == ESPECIE_LIBRE and p_prev is not None:
            interval_st = abs(p_eval - p_prev)
            if interval_st >= 5:
                if leaps_used < max_leaps:
                    leaps_used += 1
                else:
                    necesita_correccion = True
            elif interval_st in [3, 4]:
                if skips_used < max_skips:
                    skips_used += 1
                else:
                    necesita_correccion = True

        # Chequeo 2: Consonancia en Tiempo Fuerte (1ra, 2da, 3ra especie y Modo Completo)
        if species_mode != ESPECIE_LIBRE:
            if species_mode != ESPECIE_RETARDO:
                if is_downbeat and not es_consonancia(p_eval, c_curr):
                    necesita_correccion = True
                    disonancias_fuertes_corregidas += 1
            else:
                # 4ta Especie:
                if is_downbeat:
                    if i > 0 and p_eval != p_prev:
                        necesita_correccion = True
                    elif i == 0 and not es_consonancia(p_eval, c_curr):
                        necesita_correccion = True
                        disonancias_fuertes_corregidas += 1
                else:
                    if p_prev is not None and not es_consonancia(p_prev, c_curr):
                        delta = p_prev - p_eval
                        if delta not in [1, 2] or not es_consonancia(p_eval, c_curr):
                            necesita_correccion = True
                    elif not es_consonancia(p_eval, c_curr):
                        necesita_correccion = True

            # Chequeo 3: Quintas y Octavas Paralelas y Ocultas
            if p_prev is not None and c_prev is not None:
                if es_quinta_paralela(p_prev, c_prev, p_eval, c_curr) or es_octava_o_unisono_paralelo(p_prev, c_prev, p_eval, c_curr):
                    necesita_correccion = True
                    paralelas_corregidas += 1
                elif (species_mode == ESPECIE_1_1 or (is_downbeat and c_curr != c_prev)) and es_quinta_u_octava_oculta(p_prev, c_prev, p_eval, c_curr):
                    necesita_correccion = True

            # Chequeo 4: Tiempo Débil en 2da Especie (Notas de paso)
            if species_mode == ESPECIE_2_1 and not is_downbeat:
                if not es_consonancia(p_eval, c_curr):
                    if p_prev is not None and p_next is not None:
                        if not es_nota_de_paso_valida(p_prev, p_eval, p_next):
                            necesita_correccion = True
                    else:
                        necesita_correccion = True

            # Chequeo 5: 3ra Especie (Subdivisiones: paso, bordadura o cambiata)
            if species_mode == ESPECIE_4_1 and not is_downbeat:
                if not es_consonancia(p_eval, c_curr):
                    cond_paso = (p_prev is not None and p_next is not None and es_nota_de_paso_valida(p_prev, p_eval, p_next))
                    cond_bord = (p_prev is not None and p_next is not None and es_bordadura_valida(p_prev, p_eval, p_next))
                    cond_camb = (p_prev is not None and p_next is not None and es_cambiata_fux(p_prev, p_eval, p_next, p_next2))
                    if not (cond_paso or cond_bord or cond_camb):
                        necesita_correccion = True

            # Chequeo 6: Modo Completo Híbrido
            if species_mode == ESPECIE_COMPLETA:
                if not is_downbeat and not es_consonancia(p_eval, c_curr):
                    if p_prev is not None and p_next is not None:
                        cond_paso = es_nota_de_paso_valida(p_prev, p_eval, p_next)
                        cond_bord = es_bordadura_valida(p_prev, p_eval, p_next)
                        cond_camb = es_cambiata_fux(p_prev, p_eval, p_next, p_next2)
                        if not (cond_paso or cond_bord or cond_camb):
                            necesita_correccion = True
                    else:
                        necesita_correccion = True

        # Aplicar Intervención Correctiva Mínima si se detectó infracción
        if necesita_correccion:
            is_susp = (species_mode == ESPECIE_RETARDO and not is_downbeat)
            p_corr = encontrar_correccion_minima(
                p_orig=p_orig,
                p_prev=p_prev,
                c_curr=c_curr,
                c_prev=c_prev,
                diatonic_pcs=diatonic_pcs,
                species=species_mode,
                is_downbeat=is_downbeat,
                p_next=p_next,
                p_next2=p_next2,
                is_suspension=is_susp
            )
            filtered_pitches.append(p_corr)
            correcciones += 1
        else:
            filtered_pitches.append(p_eval)

    # 4. Reconstrucción de Matriz Relativa Normalizada
    quantized_durs = None
    if time_signature is not None:
        quantized_durs = quantize_durations_to_meter(melody_matrix[:, 1], time_signature=time_signature)

    filtered_matrix = []
    last_p = start_note
    for i, pitch in enumerate(filtered_pitches):
        row = melody_matrix[i].copy()
        row[0] = float(pitch % 12)  # Pitch class
        if quantized_durs is not None:
            row[1] = float(quantized_durs[i])
        row[2] = midi_processor.get_scale_degree(pitch % 12, root_note, scale_intervals)
        row[3] = (pitch - last_p) / 2.0  # Intervalo en tonos
        filtered_matrix.append(row)
        last_p = pitch

    if verbose:
        print(f"\n[Filtro Contrapunto 4 Especies - {NOMBRES_ESPECIES.get(species_mode, 'Personalizado')}]")
        print(f"  - Total notas procesadas: {N}")
        print(f"  - Intervenciones correctivas mínimas: {correcciones} ({(correcciones / max(1, N)) * 100:.1f}%)")
        print(f"  - Paralelas suprimidas: {paralelas_corregidas}")
        print(f"  - Disonancias en tiempo fuerte resueltas: {disonancias_fuertes_corregidas}")

    return np.array(filtered_matrix, dtype=np.float32)

# =============================================================================
# 5. MÉTRICAS OBJETIVAS Y EVALUACIÓN CIENTÍFICA
# =============================================================================
def evaluar_violaciones_fux(melody_pitches, cf_pitches, species_mode=ESPECIE_1_1):
    """
    Evalúa exhaustivamente una secuencia melódica frente a un Cantus Firmus
    y computa la tasa y desglose de infracciones a las reglas de Fux.
    """
    N = len(melody_pitches)
    if len(cf_pitches) < N:
        reps = int(math.ceil(N / len(cf_pitches)))
        cf_pitches = np.tile(cf_pitches, reps)[:N]

    paralelas = 0
    ocultas = 0
    disonancias_tiempo_fuerte = 0
    disonancias_no_preparadas = 0
    retardos_invalidos = 0
    total_evaluaciones = 0

    for i in range(N):
        p_curr = melody_pitches[i]
        p_prev = melody_pitches[i - 1] if i > 0 else None

        # Mapeo según especie
        if species_mode in [ESPECIE_LIBRE, ESPECIE_1_1]:
            cf_idx = i % len(cf_pitches)
            prev_cf_idx = (i - 1) % len(cf_pitches) if i > 0 else 0
            is_downbeat = True
        elif species_mode in [ESPECIE_2_1, ESPECIE_RETARDO, ESPECIE_COMPLETA]:
            cf_idx = (i // 2) % len(cf_pitches)
            prev_cf_idx = ((i - 1) // 2) % len(cf_pitches) if i > 0 else 0
            is_downbeat = (i % 2 == 0)
        else:  # ESPECIE_4_1
            cf_idx = (i // 4) % len(cf_pitches)
            prev_cf_idx = ((i - 1) // 4) % len(cf_pitches) if i > 0 else 0
            is_downbeat = (i % 4 == 0)

        c_curr = cf_pitches[cf_idx]
        c_prev = cf_pitches[prev_cf_idx] if i > 0 else None
        p_next = melody_pitches[i + 1] if i + 1 < N else None

        total_evaluaciones += 1

        # 1. Disonancias en Tiempo Fuerte
        if is_downbeat and not es_consonancia(p_curr, c_curr):
            if species_mode != ESPECIE_RETARDO or i == 0:
                disonancias_tiempo_fuerte += 1

        # 2. Paralelas y Ocultas
        if p_prev is not None and c_prev is not None:
            if es_quinta_paralela(p_prev, c_prev, p_curr, c_curr) or es_octava_o_unisono_paralelo(p_prev, c_prev, p_curr, c_curr):
                paralelas += 1
            if species_mode == ESPECIE_1_1 and es_quinta_u_octava_oculta(p_prev, c_prev, p_curr, c_curr):
                ocultas += 1
            elif is_downbeat and (c_curr != c_prev) and es_quinta_u_octava_oculta(p_prev, c_prev, p_curr, c_curr):
                ocultas += 1

        # 3. Disonancias no preparadas en tiempo débil
        p_next2 = melody_pitches[i + 2] if i + 2 < N else None
        if not is_downbeat and not es_consonancia(p_curr, c_curr):
            if species_mode != ESPECIE_RETARDO:
                if p_prev is not None and p_next is not None:
                    cond_paso = es_nota_de_paso_valida(p_prev, p_curr, p_next)
                    cond_bord = es_bordadura_valida(p_prev, p_curr, p_next)
                    cond_camb = (species_mode in [ESPECIE_4_1, ESPECIE_COMPLETA]) and es_cambiata_fux(p_prev, p_curr, p_next, p_next2)
                    if not (cond_paso or cond_bord or cond_camb):
                        disonancias_no_preparadas += 1
                else:
                    disonancias_no_preparadas += 1

        # 4. Retardos no descendentes en 4ta especie
        if species_mode == ESPECIE_RETARDO:
            if is_downbeat and i > 0 and (p_prev is not None and p_curr != p_prev):
                retardos_invalidos += 1
            elif not is_downbeat and p_prev is not None:
                if not es_consonancia(p_prev, c_curr):
                    delta = p_prev - p_curr
                    if delta not in [1, 2] or not es_consonancia(p_curr, c_curr):
                        retardos_invalidos += 1
                elif not es_consonancia(p_curr, c_curr):
                    retardos_invalidos += 1

    total_infracciones = paralelas + ocultas + disonancias_tiempo_fuerte + disonancias_no_preparadas + retardos_invalidos
    tasa_infraccion = (total_infracciones / max(1, total_evaluaciones)) * 100.0

    return {
        'total_notas': N,
        'paralelas': paralelas,
        'ocultas': ocultas,
        'disonancias_tiempo_fuerte': disonancias_tiempo_fuerte,
        'disonancias_no_preparadas': disonancias_no_preparadas,
        'retardos_invalidos': retardos_invalidos,
        'total_infracciones': total_infracciones,
        'total': total_infracciones,
        'tasa_infraccion': tasa_infraccion,
        'precision_fux': max(0.0, 100.0 - tasa_infraccion)
    }

def calcular_similitud_contorno(pitches_orig, pitches_filt):
    """
    Calcula el coeficiente de similitud de contorno melódico de Schmuckler (C_sim):
        C_{sim} = \\frac{1}{N - 1} \\sum_{i=1}^{N - 1} \\mathbb{I}(\\text{sign}(p_{i+1} - p_i) == \\text{sign}(\\hat{p}_{i+1} - \\hat{p}_i))
    """
    N = min(len(pitches_orig), len(pitches_filt))
    if N <= 1:
        return 1.0

    coincidencias = 0
    for i in range(N - 1):
        dir_orig = np.sign(pitches_orig[i + 1] - pitches_orig[i])
        dir_filt = np.sign(pitches_filt[i + 1] - pitches_filt[i])
        if dir_orig == dir_filt:
            coincidencias += 1

    return float(coincidencias / (N - 1))
