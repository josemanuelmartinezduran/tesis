"""
Módulo de Gestión y Ampliación de Dataset de Entrada
Tesis Doctoral - IA Generativa Paramétrica para Composición Musical
Autor: José Manuel Martínez Durán

Este módulo se encarga de:
1. Ampliar el dataset en 'src/datos_entrada/' utilizando los corales canónicos
   de J.S. Bach (dataset Boulanger-Lewandowski / Hadjeres et al.).
2. Extraer melodías limpias (voz soprano/cantus firmus) en formato MIDI estándar.
3. Cargar y preparar secuencias matriciales relativas unificadas para el entrenamiento
   del núcleo generativo.
"""

import os
import json
import urllib.request
import numpy as np
import mido
import procesador_midi

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATOS_DIR = os.path.join(SRC_DIR, 'datos_entrada')
JSON_URL = "https://raw.githubusercontent.com/czhuang/JSB-Chorales-dataset/master/Jsb16thSeparated.json"
CACHE_JSON_PATH = os.path.join(SRC_DIR, 'jsb_chorales_cache.json')

def ensure_dataset_dir():
    """Asegura que exista la carpeta de datos de entrada."""
    os.makedirs(DATOS_DIR, exist_ok=True)

def descargar_o_cargar_json():
    """Obtiene los datos estructurados de corales de Bach."""
    # Revisar en cache local del proyecto
    if os.path.exists(CACHE_JSON_PATH):
        with open(CACHE_JSON_PATH, 'r') as f:
            return json.load(f)
            
    # Revisar en /tmp por si ya fue descargado previamente
    tmp_path = '/tmp/jsb_chorales.json'
    if os.path.exists(tmp_path):
        with open(tmp_path, 'r') as f:
            data = json.load(f)
        try:
            with open(CACHE_JSON_PATH, 'w') as f:
                json.dump(data, f)
        except Exception:
            pass
        return data

    print(f"Descargando corpus canónico de corales de Bach desde {JSON_URL}...")
    try:
        req = urllib.request.Request(JSON_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as response:
            content = response.read().decode('utf-8')
            data = json.loads(content)
            with open(CACHE_JSON_PATH, 'w') as f:
                f.write(content)
            return data
    except Exception as e:
        print(f"Advertencia: No se pudo descargar el dataset externo ({e}).")
        return None

def poblar_dataset_bach(num_piezas=40, callback=None):
    """
    Convierte piezas canónicas de Bach (voz soprano) en archivos MIDI limpios
    y los almacena en 'src/datos_entrada/'.
    """
    ensure_dataset_dir()
    data = descargar_o_cargar_json()
    if not data:
        if callback:
            callback("No se pudo obtener el dataset externo de Bach.")
        return 0

    piezas = data.get('train', []) + data.get('valid', [])
    if not piezas:
        return 0

    ticks_per_beat = 480
    step_ticks = ticks_per_beat // 4  # Cada paso en el dataset es 1/16 de nota (semicorchea)
    guardados = 0

    for idx, piece in enumerate(piezas[:num_piezas]):
        filename = f"bach_coral_{idx+1:02d}.mid"
        filepath = os.path.join(DATOS_DIR, filename)
        
        # Si ya existe, no sobreescribir innecesariamente
        if os.path.exists(filepath):
            guardados += 1
            continue

        mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
        track = mido.MidiTrack()
        mid.tracks.append(track)
        
        # Tempo estándar: 100 BPM (600,000 microsegundos por beat)
        track.append(mido.MetaMessage('set_tempo', tempo=600000))
        track.append(mido.MetaMessage('track_name', name=f"Bach Chorale {idx+1} Soprano"))

        # Extraer voz soprano (índice 0)
        current_pitch = None
        current_dur = 0
        
        for step in piece:
            p = step[0] # Voz soprano
            if p == current_pitch:
                current_dur += 1
            else:
                if current_pitch is not None and current_pitch > 0:
                    track.append(mido.Message('note_on', note=int(current_pitch), velocity=68, time=0))
                    track.append(mido.Message('note_off', note=int(current_pitch), velocity=68, time=int(current_dur * step_ticks)))
                current_pitch = p
                current_dur = 1
                
        if current_pitch is not None and current_pitch > 0:
            track.append(mido.Message('note_on', note=int(current_pitch), velocity=68, time=0))
            track.append(mido.Message('note_off', note=int(current_pitch), velocity=68, time=int(current_dur * step_ticks)))

        mid.save(filepath)
        guardados += 1
        if callback:
            callback(f"Generado archivo MIDI: {filename}")

    msg = f"Dataset ampliado con éxito. Total de {guardados} archivos procesados en {DATOS_DIR}."
    print(msg)
    if callback:
        callback(msg)
    return guardados

def listar_archivos_midi():
    """Retorna la lista de archivos MIDI disponibles en la carpeta de datos."""
    ensure_dataset_dir()
    archivos = [f for f in os.listdir(DATOS_DIR) if f.lower().endswith(('.mid', '.midi'))]
    archivos.sort()
    return archivos

def obtener_info_archivos_midi():
    """
    Retorna información estructurada de todos los archivos MIDI en DATOS_DIR:
    nombre de archivo, tamaño en KB y ruta completa en disco.
    """
    ensure_dataset_dir()
    archivos = listar_archivos_midi()
    info = []
    for f in archivos:
        fpath = os.path.join(DATOS_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024.0
        info.append({
            'archivo': f,
            'tamano_kb': size_kb,
            'fpath': fpath
        })
    return info

def obtener_estadisticas_dataset(root_note='C', scale_type='major'):
    """
    Analiza todos los archivos del dataset y calcula estadísticas:
    número de archivos, total de notas, y rango interválico.
    """
    archivos = listar_archivos_midi()
    total_notas = 0
    total_secuencias = 0
    detalles = []

    for f in archivos:
        fpath = os.path.join(DATOS_DIR, f)
        try:
            mat = procesador_midi.midi_to_matrix(fpath, root_note_name=root_note, scale_type=scale_type)
            n_notas = len(mat)
            total_notas += n_notas
            detalles.append({
                'archivo': f,
                'notas': n_notas,
                'duracion_total': float(np.sum(mat[:, 1])) if n_notas > 0 else 0
            })
        except Exception:
            detalles.append({
                'archivo': f,
                'notas': 0,
                'duracion_total': 0
            })

    return {
        'total_archivos': len(archivos),
        'total_notas': total_notas,
        'detalles': detalles
    }

def cargar_todas_las_matrices(root_note='C', scale_type='major', max_files=None):
    """
    Carga todos los archivos MIDI de 'datos_entrada/' y los convierte a matrices numéricas.
    """
    archivos = listar_archivos_midi()
    if max_files:
        archivos = archivos[:max_files]
        
    matrices = []
    for f in archivos:
        fpath = os.path.join(DATOS_DIR, f)
        try:
            mat = procesador_midi.midi_to_matrix(fpath, root_note_name=root_note, scale_type=scale_type)
            if len(mat) > 0:
                matrices.append(mat)
        except Exception as e:
            print(f"Error procesando {f}: {e}")
            
    return matrices

if __name__ == '__main__':
    print("Iniciando ampliación de dataset con corales de Bach...")
    n = poblar_dataset_bach(40)
    print(f"Archivos listados en datos_entrada: {len(listar_archivos_midi())}")
    stats = obtener_estadisticas_dataset()
    print(f"Total notas en el dataset ampliado: {stats['total_notas']}")
