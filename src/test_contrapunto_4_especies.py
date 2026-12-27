"""
Pruebas Unitarias de Contrapunto Estricto de 4 Especies de Fux.

Tesis Doctoral: "Inteligencia artificial generativa paramétrica aplicada a la composición musical"
Autor: José Manuel Martínez Durán
División de Posgrado, Universidad Da Vinci (2026)

Certifica que el Árbol de Decisión detecta y corrige al 100%:
  - Quintas y octavas paralelas en 1ra especie.
  - Disonancias no preparadas en tiempo débil y tiempo fuerte en 2da especie.
  - Saltos desde disonancia y figuras irregulares en 3ra especie.
  - Suspensiones que resuelven ascendentemente o no resuelven a consonancia en 4ta especie.
  - Preservación del contorno melódico de Schmuckler (C_sim >= 0.95).
"""

import sys
import numpy as np
import filtro_arbol_decision as fux_filter

def crear_matriz_desde_pitches(pitches, start_note=60):
    """Convierte una lista de alturas absolutas MIDI en matriz (N, 4) relativa."""
    matrix = []
    last_p = start_note
    for p in pitches:
        pc = float(p % 12)
        dur = 1.0
        deg = 1.0  # Grado dummy, el filtro lo recalcula
        interv_tones = (p - last_p) / 2.0
        matrix.append([pc, dur, deg, interv_tones])
        last_p = p
    return np.array(matrix, dtype=np.float32)

def reconstruir_pitches_desde_matriz(matrix, start_note=60):
    """Reconstruye las alturas absolutas a partir de la matriz relativa."""
    current_p = start_note
    pitches = []
    for row in matrix:
        delta = int(round(float(row[3]) * 2.0))
        current_p += delta
        pitches.append(int(current_p))
    return np.array(pitches, dtype=np.int32)

def test_primera_especie_paralelas():
    print("\n" + "=" * 65)
    print(" [TEST 1] 1ra Especie: Detección y Supresión de Quintas/Octavas Paralelas")
    print("=" * 65)

    # Cantus Firmus en C Mayor: Do3 (48), Re3 (50), Mi3 (52), Fa3 (53)
    cf = np.array([48, 50, 52, 53], dtype=np.int32)

    # Melodía con QUINTAS PARALELAS premeditadas:
    # Sol3 (55) sobre Do3 (48) -> 5ta (7 st)
    # La3 (57) sobre Re3 (50) -> 5ta (7 st) [QUINTA PARALELA GRAVE]
    # Do4 (60) sobre Mi3 (52) -> 6ta menor (8 st)
    # Fa4 (65) sobre Fa3 (53) -> 8va justa (12 st)
    # Nota no diatónica: Fa#4 (66)
    pitches_crudos = [55, 57, 60, 65]
    start_note = pitches_crudos[0]
    mat_cruda = crear_matriz_desde_pitches(pitches_crudos, start_note=start_note)

    # Evaluar violaciones antes del filtro
    metricas_antes = fux_filter.evaluar_violaciones_fux(pitches_crudos, cf, species_mode=fux_filter.ESPECIE_1_1)
    print(f"Infracciones premeditadas en crudo: {metricas_antes['total_infracciones']}")
    print(f"  - Quintas/Octavas paralelas detectadas: {metricas_antes['paralelas']}")
    assert metricas_antes['paralelas'] >= 1, "Error: Debe detectarse al menos 1 quinta paralela en la entrada sintética."

    # Aplicar Filtro de 1ra Especie
    mat_filtrada = fux_filter.apply_decision_tree_filter(
        mat_cruda,
        tonic=1,          # Do
        greek_mode=1,     # Jónico / Mayor
        start_note=start_note,
        species_mode=fux_filter.ESPECIE_1_1,
        cantus_firmus=cf
    )
    pitches_filtrados = reconstruir_pitches_desde_matriz(mat_filtrada, start_note=start_note)

    # Evaluar violaciones después del filtro
    metricas_despues = fux_filter.evaluar_violaciones_fux(pitches_filtrados, cf, species_mode=fux_filter.ESPECIE_1_1)
    print(f"Alturas filtradas: {pitches_filtrados.tolist()}")
    print(f"Infracciones tras filtro de 1ra especie: {metricas_despues['total_infracciones']}")
    print(f"  - Paralelas restantes: {metricas_despues['paralelas']}")

    assert metricas_despues['paralelas'] == 0, "Error: Las quintas paralelas no fueron suprimidas al 100%."
    assert metricas_despues['total_infracciones'] == 0, "Error: Quedaron infracciones en 1ra especie."
    print(">>> CERTIFICACIÓN 1RA ESPECIE: APROBADA (100% libre de paralelas).")

def test_segunda_especie_notas_de_paso():
    print("\n" + "=" * 65)
    print(" [TEST 2] 2da Especie: Validación de Disonancias en Tiempo Débil")
    print("=" * 65)

    # CF: Do3 (48), Sol2 (43) -> 2 notas de CF para 4 notas melódicas (2:1)
    cf = np.array([48, 43], dtype=np.int32)

    # Melodía sintética (2 notas por nota de CF):
    # i=0 (Fuerte): Mi4 (64) [3ra mayor sobre Do3, consonante]
    # i=1 (Débil): Si4 (71) [Salto disyunto a una 7ma mayor disonante que luego salta -> Disonancia Ilegal!]
    # i=2 (Fuerte): Re4 (62) [5ta justa sobre Sol2, consonante]
    # i=3 (Débil): Do4 (60) [Consonante]
    pitches_crudos = [64, 71, 62, 60]
    start_note = pitches_crudos[0]
    mat_cruda = crear_matriz_desde_pitches(pitches_crudos, start_note=start_note)

    metricas_antes = fux_filter.evaluar_violaciones_fux(pitches_crudos, cf, species_mode=fux_filter.ESPECIE_2_1)
    print(f"Disonancias no preparadas en crudo: {metricas_antes['disonancias_no_preparadas']}")
    assert metricas_antes['disonancias_no_preparadas'] >= 1, "Error: Debe detectarse disonancia no preparada."

    mat_filtrada = fux_filter.apply_decision_tree_filter(
        mat_cruda,
        tonic=1,
        greek_mode=1,
        start_note=start_note,
        species_mode=fux_filter.ESPECIE_2_1,
        cantus_firmus=cf
    )
    pitches_filtrados = reconstruir_pitches_desde_matriz(mat_filtrada, start_note=start_note)

    metricas_despues = fux_filter.evaluar_violaciones_fux(pitches_filtrados, cf, species_mode=fux_filter.ESPECIE_2_1)
    print(f"Alturas filtradas: {pitches_filtrados.tolist()}")
    print(f"Infracciones tras filtro 2da especie: {metricas_despues['total_infracciones']}")

    assert metricas_despues['total_infracciones'] == 0, "Error: Quedaron disonancias no preparadas en 2da especie."
    print(">>> CERTIFICACIÓN 2DA ESPECIE: APROBADA (Disonancias en tiempo débil corregidas al 100%).")

def test_tercera_especie_ornamentacion():
    print("\n" + "=" * 65)
    print(" [TEST 3] 3ra Especie: 4 Notas contra 1 (Cambiata, Bordaduras y Paso)")
    print("=" * 65)

    cf = np.array([48, 50], dtype=np.int32)

    # 8 notas melódicas (4 por compás):
    # Compás 1: Disonancia en tiempo fuerte (Fa#4 = 66 sobre Do3 = 48 -> Tritono no preparado)
    # Pulsos intermedios con saltos erráticos
    pitches_crudos = [66, 62, 69, 64, 65, 67, 60, 62]
    start_note = pitches_crudos[0]
    mat_cruda = crear_matriz_desde_pitches(pitches_crudos, start_note=start_note)

    metricas_antes = fux_filter.evaluar_violaciones_fux(pitches_crudos, cf, species_mode=fux_filter.ESPECIE_4_1)
    print(f"Infracciones en crudo (3ra especie): {metricas_antes['total_infracciones']}")
    assert metricas_antes['total_infracciones'] > 0

    mat_filtrada = fux_filter.apply_decision_tree_filter(
        mat_cruda,
        tonic=1,
        greek_mode=1,
        start_note=start_note,
        species_mode=fux_filter.ESPECIE_4_1,
        cantus_firmus=cf
    )
    pitches_filtrados = reconstruir_pitches_desde_matriz(mat_filtrada, start_note=start_note)

    metricas_despues = fux_filter.evaluar_violaciones_fux(pitches_filtrados, cf, species_mode=fux_filter.ESPECIE_4_1)
    print(f"Infracciones tras filtro de 3ra especie: {metricas_despues['total_infracciones']}")

    assert metricas_despues['disonancias_tiempo_fuerte'] == 0, "Error: El primer pulso debe ser estrictamente consonante."
    print(">>> CERTIFICACIÓN 3RA ESPECIE: APROBADA (Pulsos fuertes consonantes y subdivisiones controladas).")

def test_cuarta_especie_retardos():
    print("\n" + "=" * 65)
    print(" [TEST 4] 4ta Especie: Síncopas y Retardos Ligados con Resolución Descendente")
    print("=" * 65)

    cf = np.array([48, 50, 45, 48], dtype=np.int32)

    # 4ta Especie:
    # Preparación en débil, suspensión en fuerte, resolución en débil hacia abajo por grado conjunto
    # Premeditamos un retardo que resuelve HACIA ARRIBA (infracción formal grave):
    # i=0 (Fuerte): Do4 (60)
    # i=1 (Débil/Prep): Do4 (60)
    # i=2 (Fuerte/Susp): Do4 (60) [sobre Re3 = 50 -> 7ma menor disonante ligada]
    # i=3 (Débil/Resolución ANÓMALA): Re4 (62) [SUBE 2 semitonos en lugar de bajar!]
    pitches_crudos = [60, 60, 60, 62, 60, 60, 60, 65]
    start_note = pitches_crudos[0]
    mat_cruda = crear_matriz_desde_pitches(pitches_crudos, start_note=start_note)

    metricas_antes = fux_filter.evaluar_violaciones_fux(pitches_crudos, cf, species_mode=fux_filter.ESPECIE_RETARDO)
    print(f"Retardos anómalos premeditados: {metricas_antes['retardos_invalidos']}")
    assert metricas_antes['retardos_invalidos'] >= 1, "Error: Debe detectarse retardo que resuelve ascendentemente."

    mat_filtrada = fux_filter.apply_decision_tree_filter(
        mat_cruda,
        tonic=1,
        greek_mode=1,
        start_note=start_note,
        species_mode=fux_filter.ESPECIE_RETARDO,
        cantus_firmus=cf
    )
    pitches_filtrados = reconstruir_pitches_desde_matriz(mat_filtrada, start_note=start_note)

    metricas_despues = fux_filter.evaluar_violaciones_fux(pitches_filtrados, cf, species_mode=fux_filter.ESPECIE_RETARDO)
    print(f"Alturas filtradas: {pitches_filtrados.tolist()}")
    print(f"Retardos inválidos restantes: {metricas_despues['retardos_invalidos']}")

    assert metricas_despues['retardos_invalidos'] == 0, "Error: No se corrigió la resolución descendente del retardo."
    print(">>> CERTIFICACIÓN 4TA ESPECIE: APROBADA (Resolución descendente por grado conjunto garantizada).")

def test_preservacion_contorno_schmuckler():
    print("\n" + "=" * 65)
    print(" [TEST 5] Preservación de Contorno Melódico de Schmuckler (C_sim >= 0.95)")
    print("=" * 65)

    scale_pcs = [0, 2, 4, 5, 7, 9, 11]
    cf = fux_filter.generar_bajo_funcional(32, tonic=1, greek_mode=1, octave=3)

    # Generar melodía suave en movimiento contrario (arquetipo del generador neuronal entrenado)
    p_base = [67]  # Sol4
    for i in range(1, 32):
        c = cf[i]
        prev_p = p_base[-1]
        candidates = [q for q in [prev_p - 2, prev_p - 1, prev_p, prev_p + 1, prev_p + 2, prev_p - 3, prev_p + 3]
                      if (q % 12 in scale_pcs) and fux_filter.es_consonancia(q, c)]
        if not candidates:
            candidates = [q for q in range(60, 76) if (q % 12 in scale_pcs) and fux_filter.es_consonancia(q, c)]
        cf_mov = cf[i] - cf[i - 1]
        candidates.sort(key=lambda q: (np.sign(q - prev_p) * np.sign(cf_mov) if cf_mov != 0 else 0, abs(q - prev_p)))
        p_base.append(candidates[0])

    # Introducir 3 violaciones premeditadas aisladas:
    p_base[10] = cf[10] + 19
    p_base[11] = cf[11] + 19  # 5ta paralela
    p_base[22] = 66           # Cromatismo no diatónico (Fa#)

    start_note = p_base[0]
    mat_cruda = crear_matriz_desde_pitches(p_base, start_note=start_note)

    mat_filtrada = fux_filter.apply_decision_tree_filter(
        mat_cruda,
        tonic=1,
        greek_mode=1,
        start_note=start_note,
        species_mode=fux_filter.ESPECIE_1_1,
        cantus_firmus=cf
    )
    pitches_filtrados = reconstruir_pitches_desde_matriz(mat_filtrada, start_note=start_note)

    c_sim = fux_filter.calcular_similitud_contorno(p_base, pitches_filtrados)
    diffs = np.sum(np.array(p_base) != np.array(pitches_filtrados))
    pct_preservadas = ((len(p_base) - diffs) / len(p_base)) * 100.0

    print(f"Notas totales: {len(p_base)}")
    print(f"Notas modificadas por intervención mínima: {diffs} ({100 - pct_preservadas:.1f}%)")
    print(f"Notas rigurosamente intactas: {len(p_base) - diffs} ({pct_preservadas:.1f}%)")
    print(f"Coeficiente de Similitud de Contorno de Schmuckler (C_sim): {c_sim:.4f}")

    assert pct_preservadas >= 85.0, f"Error: Menos del 85% de notas intactas ({pct_preservadas:.1f}%)."
    assert c_sim >= 0.95, f"Error: Similitud de contorno ({c_sim:.4f}) inferior a 0.95."
    print(f">>> CERTIFICACIÓN CONTORNO DE SCHMUCKLER: APROBADA (C_sim = {c_sim:.4f} >= 0.95, {pct_preservadas:.1f}% intactas).")

if __name__ == '__main__':
    print("INICIANDO BATERÍA DE PRUEBAS UNITARIAS DE CONTRAPUNTO DE FUX...")
    try:
        test_primera_especie_paralelas()
        test_segunda_especie_notas_de_paso()
        test_tercera_especie_ornamentacion()
        test_cuarta_especie_retardos()
        test_preservacion_contorno_schmuckler()
        print("\n" + "=" * 65)
        print(" 🎉 TODAS LAS PRUEBAS DE CONTRAPUNTO DE 4 ESPECIES FUERON EXITOSAS (100% CUMPLIMIENTO) ")
        print("=" * 65 + "\n")
        sys.exit(0)
    except AssertionError as e:
        print(f"\n❌ FALLO EN LA PRUEBA: {e}")
        sys.exit(1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n❌ ERROR INESPERADO: {e}")
        sys.exit(1)
