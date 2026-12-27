import mido
import math
import os
import shutil
import subprocess
import wave
import struct
import numpy as np

def note_name_to_number(name):
    """Convierte nombre de nota (ej: 'C', 'G#') a número 0-11."""
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    return notes.index(name.upper())

def get_scale_degree(pitch_class, root_note, scale_intervals):
    """
    Calcula la posición relativa en la escala.
    pitch_class: 0-11 (nota actual)
    root_note: 0-11 (tonica)
    scale_intervals: lista de intervalos acumulados desde la tónica (ej: Mayor = [0, 2, 4, 5, 7, 9, 11])
    
    Retorna:
    - 1.0, 2.0, 3.0... para notas diatónicas.
    - 1.5, 2.5... para notas cromáticas intermedias.
    """
    # Normalizar la nota actual relativa a la tónica
    relative_pitch = (pitch_class - root_note) % 12
    
    if relative_pitch in scale_intervals:
        return float(scale_intervals.index(relative_pitch) + 1)
    
    for i in range(len(scale_intervals) - 1):
        lower = scale_intervals[i]
        upper = scale_intervals[i+1]
        if lower < relative_pitch < upper:
            return float((i + 1) + 0.5)
            
    if relative_pitch > scale_intervals[-1]:
         return float(len(scale_intervals) + 0.5)
         
    return 0.0 # Fallback

# Mapeo unificado de modos griegos (intervalos acumulados desde la tónica en semitonos)
MODE_INTERVALS = {
    1: [0, 2, 4, 5, 7, 9, 11], # Jónico (Mayor)
    2: [0, 2, 3, 5, 7, 9, 10], # Dórico
    3: [0, 1, 3, 5, 7, 8, 10], # Frigio
    4: [0, 2, 4, 6, 7, 9, 11], # Lidio
    5: [0, 2, 4, 5, 7, 9, 10], # Mixolidio
    6: [0, 2, 3, 5, 7, 8, 10], # Eólico (Menor Natural)
    7: [0, 1, 3, 5, 6, 8, 10]  # Locrio
}

def resolve_scale_intervals(scale_type):
    """Resuelve cualquier especificación de escala o modo a una lista de semitonos."""
    if isinstance(scale_type, list):
        return scale_type
    if isinstance(scale_type, int) and scale_type in MODE_INTERVALS:
        return MODE_INTERVALS[scale_type]
    
    st = str(scale_type).strip().lower()
    if st in ['major', 'mayor', 'ionian', 'jónico', 'jonico', '1']:
        return MODE_INTERVALS[1]
    elif st in ['dorian', 'dórico', 'dorico', '2']:
        return MODE_INTERVALS[2]
    elif st in ['phrygian', 'frigio', '3']:
        return MODE_INTERVALS[3]
    elif st in ['lydian', 'lidio', '4']:
        return MODE_INTERVALS[4]
    elif st in ['mixolydian', 'mixolidio', '5']:
        return MODE_INTERVALS[5]
    elif st in ['minor', 'menor', 'aeolian', 'eólico', 'eolico', '6']:
        return MODE_INTERVALS[6]
    elif st in ['locrian', 'locrio', '7']:
        return MODE_INTERVALS[7]
    else:
        # Fallback por defecto: Escala Mayor
        return MODE_INTERVALS[1]

def midi_to_matrix(midi_path, root_note_name='C', scale_type='major'):
    """
    Convierte un MIDI a la matriz numérica especificada.
    """
    mid = mido.MidiFile(midi_path)
    scale_intervals = resolve_scale_intervals(scale_type)
    
    root = note_name_to_number(root_note_name)
    
    matrix_list = []
    
    last_note_pitch = None
    ticks_per_beat = mid.ticks_per_beat
    ticks_per_unit = ticks_per_beat / 4.0
    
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
    
    for i, note in enumerate(final_notes):
        row = []
        midi_pitch = note['pitch']
        
        pitch_class = midi_pitch % 12
        row.append(float(pitch_class))
        
        duration_units = note['duration'] / ticks_per_unit
        row.append(round(duration_units, 2))
        
        degree = get_scale_degree(pitch_class, root, scale_intervals)
        row.append(degree)
        
        if last_note_pitch is None:
            interval = 0.0
        else:
            semitones = midi_pitch - last_note_pitch
            interval = semitones / 2.0
        
        row.append(interval)
        
        matrix_list.append(row)
        
        last_note_pitch = midi_pitch
        
    return np.array(matrix_list)

# Mapeo de (tónica 1-12, modo 1-7) a armadura MIDI estándar soportada por mido
_MAJOR_KEYS_MIDO = {
    1: 'C', 2: 'Db', 3: 'D', 4: 'Eb', 5: 'E', 6: 'F',
    7: 'F#', 8: 'G', 9: 'Ab', 10: 'A', 11: 'Bb', 12: 'B'
}
_MINOR_KEYS_MIDO = {
    1: 'Cm', 2: 'C#m', 3: 'Dm', 4: 'D#m', 5: 'Em', 6: 'Fm',
    7: 'F#m', 8: 'Gm', 9: 'G#m', 10: 'Am', 11: 'Bbm', 12: 'Bm'
}
# Desplazamiento en semitonos desde la tónica modal hacia su relativa mayor (Jónica)
_MODE_TO_RELATIVE_MAJOR_OFFSET = {
    1: 0,   # Jónico
    2: -2,  # Dórico -> -2 st (ej. D Dórico = C Mayor)
    3: -4,  # Frigio -> -4 st (ej. E Frigio = C Mayor)
    4: -5,  # Lidio -> -5 st (ej. F Lidio = C Mayor)
    5: -7,  # Mixolidio -> -7 st (ej. G Mixolidio = C Mayor)
    6: 3,   # Eólico -> armadura menor directa
    7: 1    # Locrio -> +1 st (ej. B Locrio = C Mayor)
}

def resolve_mido_key_signature(tonic=1, greek_mode=1):
    """Devuelve la cadena de armadura MIDI estándar para mido (MetaMessage 'key_signature')."""
    if greek_mode == 6:
        return _MINOR_KEYS_MIDO.get(tonic, 'Am')
    offset = _MODE_TO_RELATIVE_MAJOR_OFFSET.get(greek_mode, 0)
    rel_major_tonic = ((tonic - 1 + offset) % 12) + 1
    return _MAJOR_KEYS_MIDO.get(rel_major_tonic, 'C')

def matrix_to_midi(matrix, output_path='output.mid', start_note=60, bpm=120,
                   time_signature=(4, 4), key_signature='C', track_name='Melodia_IA_Filtrada',
                   verbose=True):
    """
    Reconstruye un archivo MIDI estándar (SMF 1.0) a partir de la matriz numérica.
    Emite explícitamente metaeventos de nombre de pista, tempo, compás y armadura,
    y usa la columna de 'Intervalo' (en tonos) para calcular la altura de las notas.
    """
    mid = mido.MidiFile(type=0)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    # Configuración de resolución temporal (PPQ = 480)
    ticks_per_beat = 480
    mid.ticks_per_beat = ticks_per_beat

    # Metaeventos normativos SMF 1.0 (0xFF 0x03, 0xFF 0x51, 0xFF 0x58, 0xFF 0x59)
    if track_name:
        track.append(mido.MetaMessage('track_name', name=str(track_name), time=0))

    tempo = int(60000000 / bpm)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))

    if time_signature is not None:
        num, den = int(time_signature[0]), int(time_signature[1])
        track.append(mido.MetaMessage('time_signature', numerator=num, denominator=den,
                                      clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))

    if key_signature is not None:
        track.append(mido.MetaMessage('key_signature', key=str(key_signature), time=0))

    # 1/16 de nota (semicorchea) en ticks (Duration = 1.0 en la matriz)
    ticks_per_unit = int(ticks_per_beat / 4)

    current_pitch = int(start_note)

    # La matriz tiene: [PitchClass, Duration, Degree, Interval]
    for row in matrix:
        # 1. Calcular Duración
        duration_val = max(0.25, float(row[1]))
        duration_ticks = max(1, int(round(duration_val * ticks_per_unit)))

        # 2. Calcular Pitch (1 tono = 2 semitonos MIDI)
        interval_tones = float(row[3])
        semitones_delta = int(round(interval_tones * 2))
        current_pitch += semitones_delta

        # Acotar altura al rango MIDI válido [0, 127]
        mid_pitch = max(0, min(127, int(current_pitch)))

        # 3. Crear eventos MIDI con paridad estricta 1:1 Note On / Note Off
        track.append(mido.Message('note_on', note=mid_pitch, velocity=64, time=0))
        track.append(mido.Message('note_off', note=mid_pitch, velocity=64, time=duration_ticks))

    track.append(mido.MetaMessage('end_of_track', time=0))
    mid.save(output_path)
    if verbose:
        print(f"Archivo guardado: {output_path}")
    return output_path

# --- Síntesis y Reproducción de Audio ---
_CURRENT_AUDIO_PROC = None

def midi_pitch_to_freq(pitch):
    """Convierte número de nota MIDI a frecuencia en Hertz."""
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))

def midi_file_to_wav(midi_path, wav_path=None, sample_rate=22050):
    """
    Sintetiza de forma directa y pura (sin depender de sintetizadores externos ni soundfonts)
    cualquier archivo MIDI monofónico o polifónico a un archivo WAV de audio de alta fidelidad.
    """
    if wav_path is None:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        wav_path = os.path.join(src_dir, "temp_reproduccion.wav")

    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat or 480

    # Determinar tempo (por defecto 120 bpm = 500,000 microsegundos por beat)
    tempo = 500000
    for track in mid.tracks:
        for msg in track:
            if msg.type == 'set_tempo':
                tempo = msg.tempo
                break

    seconds_per_tick = (tempo / 1_000_000.0) / float(ticks_per_beat)

    events = []
    for track in mid.tracks:
        cur_ticks = 0
        for msg in track:
            cur_ticks += msg.time
            if msg.type in ['note_on', 'note_off']:
                events.append((cur_ticks, msg))

    events.sort(key=lambda x: x[0])

    active_notes = {}
    notes = []
    for cur_ticks, msg in events:
        if msg.type == 'note_on' and msg.velocity > 0:
            active_notes[msg.note] = (cur_ticks, msg.velocity)
        elif (msg.type == 'note_off') or (msg.type == 'note_on' and msg.velocity == 0):
            if msg.note in active_notes:
                start_tick, vel = active_notes.pop(msg.note)
                dur_ticks = max(1, cur_ticks - start_tick)
                notes.append({
                    'pitch': msg.note,
                    'start': start_tick,
                    'duration': dur_ticks,
                    'velocity': vel
                })

    if not notes:
        audio_buffer = np.zeros(sample_rate // 2, dtype=np.float32)
    else:
        max_ticks = max(n['start'] + n['duration'] for n in notes)
        total_samples = int((max_ticks * seconds_per_tick + 0.5) * sample_rate) + sample_rate // 2
        audio_buffer = np.zeros(total_samples, dtype=np.float32)

        for n in notes:
            s_idx = int(n['start'] * seconds_per_tick * sample_rate)
            d_samples = int(n['duration'] * seconds_per_tick * sample_rate)
            if d_samples <= 0:
                continue

            t = np.arange(d_samples, dtype=np.float32) / sample_rate
            freq = 440.0 * (2.0 ** ((n['pitch'] - 69) / 12.0))

            # Timbre instrumental enriquecido: armónicos 1x, 2x y 3x
            w = (
                0.65 * np.sin(2.0 * np.pi * freq * t) +
                0.25 * np.sin(4.0 * np.pi * freq * t) +
                0.10 * np.sin(6.0 * np.pi * freq * t)
            )

            # Envolvente anti-clic con ataque y relajación suaves
            env = np.ones(d_samples, dtype=np.float32)
            att = min(int(0.005 * sample_rate), d_samples // 4)
            if att > 0:
                env[:att] = np.linspace(0.0, 1.0, att)
            rel = min(int(0.015 * sample_rate), d_samples // 4)
            if rel > 0:
                env[-rel:] = np.linspace(1.0, 0.0, rel)

            decay = np.linspace(1.0, 0.70, d_samples, dtype=np.float32)
            vel_factor = max(0.2, min(1.0, n['velocity'] / 127.0))
            sig = w * env * decay * vel_factor

            end_idx = min(total_samples, s_idx + d_samples)
            audio_buffer[s_idx:end_idx] += sig[:end_idx - s_idx]

        max_val = np.max(np.abs(audio_buffer))
        if max_val > 0:
            audio_buffer = (audio_buffer / max_val) * 0.90

    pcm = (audio_buffer * 32767.0).astype(np.int16)
    with wave.open(wav_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return wav_path

def matrix_to_wav(matrix, wav_path='output.wav', bpm=120, start_note=60, sample_rate=22050):
    """
    Sintetiza la melodía de una matriz numérica directamente a un archivo WAV de audio.
    Genera ondas suaves con envolvente ADSR corta para evitar chasquidos.
    """
    # 1 unidad de duración en la matriz = 1 semicorchea = 60 / (bpm * 4) segundos
    seconds_per_unit = 60.0 / (bpm * 4.0)
    current_pitch = start_note
    all_frames = []

    for row in matrix:
        dur_units = max(0.1, float(row[1]))
        duration_sec = dur_units * seconds_per_unit
        
        interval_tones = float(row[3])
        semitones_delta = int(round(interval_tones * 2))
        current_pitch += semitones_delta
        pitch = max(21, min(108, int(current_pitch)))
        
        freq = midi_pitch_to_freq(pitch)
        total_samples = int(sample_rate * duration_sec)
        
        # Envolvente: ataque 5ms, decaimiento exponencial suave
        attack_samples = min(int(0.005 * sample_rate), total_samples // 4)
        
        for s in range(total_samples):
            t = float(s) / sample_rate
            # Envolvente
            if s < attack_samples:
                env = float(s) / max(1, attack_samples)
            else:
                # Decaimiento suave
                rel = float(s - attack_samples) / max(1, total_samples - attack_samples)
                env = max(0.05, (1.0 - 0.7 * rel))
            
            # Onda híbrida: fundamental + 2do armónico para timbre agradable de teclado/flauta
            val1 = math.sin(2.0 * math.pi * freq * t)
            val2 = 0.3 * math.sin(4.0 * math.pi * freq * t)
            sample_val = int(32767.0 * 0.45 * env * (val1 + val2))
            sample_val = max(-32767, min(32767, sample_val))
            all_frames.append(struct.pack('<h', sample_val))

    with wave.open(wav_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b''.join(all_frames))
        
    return wav_path

def play_audio(wav_or_midi_path):
    """
    Reproduce un archivo de audio (WAV o MIDI) en segundo plano.
    Si se suministra un archivo MIDI (.mid o .midi), lo sintetiza al vuelo a WAV
    garantizando reproducción auditiva inmediata en cualquier sistema Linux.
    """
    global _CURRENT_AUDIO_PROC
    stop_audio()
    
    try:
        if str(wav_or_midi_path).lower().endswith(('.mid', '.midi')):
            src_dir = os.path.dirname(os.path.abspath(__file__))
            temp_wav = os.path.join(src_dir, "temp_reproduccion.wav")
            wav_path = midi_file_to_wav(wav_or_midi_path, temp_wav)
        else:
            wav_path = wav_or_midi_path

        if not os.path.exists(wav_path):
            print(f"Error: El archivo de audio '{wav_path}' no existe.")
            return

        cmd = None
        if shutil.which('pw-play'):
            cmd = ['pw-play', wav_path]
        elif shutil.which('aplay'):
            cmd = ['aplay', '-q', wav_path]
        elif shutil.which('paplay'):
            cmd = ['paplay', wav_path]
        elif shutil.which('ffplay'):
            cmd = ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'quiet', wav_path]

        if cmd:
            _CURRENT_AUDIO_PROC = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        else:
            print("Aviso: No se encontró ningún reproductor compatible en el sistema (pw-play, aplay, paplay, ffplay).")
    except Exception as e:
        print(f"Error al reproducir audio: {e}")

def stop_audio():
    """Detiene cualquier reproducción activa de audio."""
    global _CURRENT_AUDIO_PROC
    if _CURRENT_AUDIO_PROC is not None:
        try:
            _CURRENT_AUDIO_PROC.terminate()
            _CURRENT_AUDIO_PROC.wait(timeout=0.4)
        except Exception:
            try:
                _CURRENT_AUDIO_PROC.kill()
            except Exception:
                pass
        _CURRENT_AUDIO_PROC = None

def create_test_midi(filename='test_output.mid'):
    """Crea un archivo MIDI simple: Escala de Do Mayor con una nota cromática."""
    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    
    # Ticks por pulso por defecto es usualmente 480
    ticks_per_beat = 480
    mid.ticks_per_beat = ticks_per_beat
    # Nota de un dieciseisavo (semicorchea) = 120 ticks
    sixteenth = int(ticks_per_beat / 4)
    
    # Notas: C, D, D#, E (Do, Re, Re# (no diatónico), Mi)
    # Duraciones: 1/16, 1/8 (2/16), 1/16, 1/4 (4/16)
    notes = [
        (60, sixteenth),      # C4, dura 1
        (62, sixteenth * 2),  # D4, dura 2
        (63, sixteenth),      # D#4, dura 1 (Cromático en Do Mayor)
        (64, sixteenth * 4)   # E4, dura 4
    ]
    
    current_time = 0
    for pitch, duration in notes:
        # Nota Encendida (Note On)
        track.append(mido.Message('note_on', note=pitch, velocity=64, time=0))
        # Nota Apagada (Note Off - tiempo delta = duración)
        track.append(mido.Message('note_off', note=pitch, velocity=64, time=duration))
        
    mid.save(filename)
    print(f"Archivo MIDI de prueba creado: {filename}")

if __name__ == "__main__":
    import argparse
    import sys
    import os

    parser = argparse.ArgumentParser(description='Convertir MIDI a Matriz Numérica (4 columnas).')
    parser.add_argument('file', nargs='?', help='Ruta al archivo MIDI de entrada')
    parser.add_argument('--root', default='C', help='Nota tónica de la escala (ej: C, G, F#). Por defecto: C')
    parser.add_argument('--scale', default='major', help='Tipo de escala (major). Por defecto: major')
    parser.add_argument('--test', action='store_true', help='Generar y procesar archivo de prueba')
    parser.add_argument('--convert-back', help='Ruta para guardar el MIDI reconvertido (prueba inversa)')

    args = parser.parse_args()

    # Si se pide test o no hay archivo, generar test
    if args.test or not args.file:
        test_file = 'melodia_prueba.mid'
        create_test_midi(test_file)
        target_file = test_file
        print(f"--- Modo Prueba: Usando {test_file} ---")
    else:
        target_file = args.file

    if not os.path.exists(target_file):
        print(f"Error: El archivo '{target_file}' no existe.")
        sys.exit(1)

    print(f"Procesando: {target_file} | Tonalidad: {args.root} {args.scale}")
    
    try:
        result_matrix = midi_to_matrix(target_file, root_note_name=args.root, scale_type=args.scale)
        
        print("\nMatriz Resultante:")
        print(f"{'Nota':<6} {'Dur':<6} {'Grado':<6} {'Intervalo':<8}")
        print("-" * 30)
        for row in result_matrix:
            # Formato limpio: Nota(int), Dur(float), Grado(float), Int(float)
            print(f"{int(row[0]):<6} {row[1]:<6} {row[2]:<6} {row[3]:<8}")
            
        if args.convert_back:
            print(f"\nReconstruyendo MIDI en: {args.convert_back}")
            # Usamos la primera nota del MIDI original si es posible, sino 60 (Do central)
            # Como la matriz no guarda la octava absoluta, el resultado puede estar transpuesto.
            matrix_to_midi(result_matrix, output_path=args.convert_back, start_note=60)
            
    except Exception as e:
        print(f"Error crítico: {e}")
        import traceback
        traceback.print_exc()
        print("Asegúrate de ejecutar esto en un entorno con 'mido' instalado.")
