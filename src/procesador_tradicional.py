"""
Módulo de Procesamiento Absoluto (Modelo Tradicional / Baseline)
Tesis Doctoral - IA Generativa Paramétrica para Composición Musical
Autor: José Manuel Martínez Durán

Este módulo implementa:
1. Conversión de archivos MIDI a una matriz numérica absoluta:
   - Sin considerar la tonalidad ni el modo de la pieza.
   - Mapeo unívoco de notas: Do=1, Do#=2, Re=3, Re#=4, Mi=5, Fa=6,
     Fa#=7, Sol=8, Sol#=9, La=10, La#=11, Si=12.
   - Columnas: [Nota_Absoluta_1_12, Duración_16ths, Octava, Pitch_MIDI_0_127].
2. Reconstrucción inversa de la matriz numérica absoluta a archivo MIDI estándar.
"""

import os
import numpy as np
import mido

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def midi_pitch_to_absolute_note(midi_pitch):
    """
    Mapeo de nota absoluta fija:
    Do=1, Do#=2, Re=3, Re#=4, Mi=5, Fa=6, Fa#=7, Sol=8, Sol#=9, La=10, La#=11, Si=12.
    """
    return (int(midi_pitch) % 12) + 1

def absolute_note_to_name(abs_note):
    """Convierte el valor numérico 1-12 a nombre de nota musical."""
    idx = (int(round(abs_note)) - 1) % 12
    return NOTE_NAMES[idx]

def midi_to_matrix_absoluta(midi_path):
    """
    Convierte un archivo MIDI a matriz absoluta sin conocimiento tonal.
    Estructura de cada fila:
    [Nota_Absoluta (1-12), Duración (16ths), Octava (0-10), Pitch_MIDI (0-127)]
    """
    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    ticks_per_unit = ticks_per_beat / 4.0  # Unidad base: semicorchea (1/16)

    merged_events = []
    for track in mid.tracks:
        abs_time = 0
        for msg in track:
            abs_time += msg.time
            if msg.type in ['note_on', 'note_off']:
                merged_events.append((abs_time, msg))

    merged_events.sort(key=lambda x: x[0])

    final_notes = []
    active_notes = {}

    for abs_tick, msg in merged_events:
        if msg.type == 'note_on' and msg.velocity > 0:
            active_notes[msg.note] = abs_tick
        elif (msg.type == 'note_off') or (msg.type == 'note_on' and msg.velocity == 0):
            if msg.note in active_notes:
                start_tick = active_notes.pop(msg.note)
                duration = abs_tick - start_tick
                final_notes.append({
                    'pitch': msg.note,
                    'duration': duration,
                    'start': start_tick
                })

    final_notes.sort(key=lambda x: x['start'])

    matrix_list = []
    for note in final_notes:
        midi_pitch = note['pitch']
        # 1. Nota Absoluta: Do=1, Do#=2, ..., Si=12 (sin considerar tonalidad)
        note_abs = float(midi_pitch_to_absolute_note(midi_pitch))

        # 2. Duración en unidades de semicorchea
        duration_units = round(note['duration'] / ticks_per_unit, 2)
        if duration_units <= 0:
            duration_units = 1.0

        # 3. Octava estándar MIDI (Do central 60 -> octava 4)
        octave = float(midi_pitch // 12 - 1)

        # 4. Altura MIDI absoluta (0-127)
        pitch_raw = float(midi_pitch)

        matrix_list.append([note_abs, duration_units, octave, pitch_raw])

    return np.array(matrix_list, dtype=np.float32)

def matrix_absoluta_to_midi(matrix, output_path='melodia_tradicional.mid', bpm=120):
    """
    Convierte una matriz absoluta de vuelta a archivo MIDI.
    Utiliza Nota_Absoluta (1-12) y Octava para reconstruir el pitch exacto.
    """
    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)

    ticks_per_beat = 480
    mid.ticks_per_beat = ticks_per_beat
    tempo = int(60000000 / bpm)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo))
    track.append(mido.MetaMessage('track_name', name="Melodia Tradicional Baseline"))

    ticks_per_unit = int(ticks_per_beat / 4)

    for row in matrix:
        abs_note = float(row[0])
        dur_val = max(0.1, float(row[1]))
        duration_ticks = int(dur_val * ticks_per_unit)

        # Reconstrucción de pitch MIDI
        if len(row) >= 4 and float(row[3]) > 0:
            pitch = int(round(float(row[3])))
        elif len(row) >= 3:
            octave = int(round(float(row[2])))
            pitch = (octave + 1) * 12 + (int(round(abs_note)) - 1)
        else:
            # Fallback en octava 4 (Do central = 60)
            pitch = 60 + (int(round(abs_note)) - 1)

        pitch = max(0, min(127, pitch))

        track.append(mido.Message('note_on', note=pitch, velocity=64, time=0))
        track.append(mido.Message('note_off', note=pitch, velocity=64, time=duration_ticks))

    mid.save(output_path)
    return output_path

if __name__ == '__main__':
    print("Probando conversor absoluto...")
    test_pitches = [60, 61, 62, 63, 64, 65, 71, 72]
    for p in test_pitches:
        abs_n = midi_pitch_to_absolute_note(p)
        print(f"MIDI Pitch {p} -> Nota Absoluta: {abs_n} ({absolute_note_to_name(abs_n)})")
