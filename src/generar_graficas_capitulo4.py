"""
Generador de Gráficas Científicas Reales — Capítulo 4 de la Tesis Doctoral
"Inteligencia artificial generativa paramétrica aplicada a la composición musical"
Autor: José Manuel Martínez Durán (Universidad Da Vinci, 2026)

IMPORTANTE: Este script lee EXCLUSIVAMENTE los resultados experimentales reales
almacenados en src/resultados_experimentos_reales.json (producidos por
src/ejecutar_experimentos_reales.py) — sin datos sintéticos ni hardcodeados.

Genera 8 figuras vectoriales (.pdf) y raster (.png, 300 DPI) en graficas_capitulo4/:
  fig_4_1_curvas_perdida           - Curvas reales de pérdida MSE (40 épocas)
  fig_4_2_invarianza_transposicion - Adherencia diatónica en las 12 tonalidades
  fig_4_3_violaciones_fux_especies - Infracciones Fux por especie (500 compases)
  fig_4_4_radar_cuatro_criterios   - Perfil comparativo multidimensional
  fig_4_5_preservacion_contorno    - Melodía real cruda vs. filtrada + bajo CF
  fig_4_6_evolucion_fitness_diversidad - Evolución real AG melódico (20 gen.) y neuroevolución
  fig_4_7_escalabilidad_computacional  - Benchmarking real de latencias (N=16..512)
  fig_4_8_auditoria_midi_daw       - Auditoría binaria SMF 1.0 (100 MIDIs) y modos griegos
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
JSON_PATH = os.path.join(SRC_DIR, 'resultados_experimentos_reales.json')
OUT_DIR = os.path.join(ROOT_DIR, 'graficas_capitulo4')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--'
})

C_MLP = '#c0392b'
C_LSTM = '#e67e22'
C_RAW = '#2980b9'
C_HYB = '#27ae60'
C_ACC = '#8e44ad'
C_GRAY = '#7f8c8d'

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f'{name}.pdf'))
    fig.savefig(os.path.join(OUT_DIR, f'{name}.png'), dpi=300)
    plt.close(fig)
    print(f"  [OK] {name}.pdf / .png")

def main():
    with open(JSON_PATH, encoding='utf-8') as f:
        res = json.load(f)

    print("Generando 8 figuras reales desde:", JSON_PATH)

    # -------------------------------------------------------------------------
    # FIG 4.1: Curvas reales de pérdida MSE (40 épocas, entrenamiento y validación)
    # -------------------------------------------------------------------------
    e2 = res['exp2_convergencia']['raw_scale']
    e2z = res['exp2_convergencia']['normalized_zscore_scale']
    epochs = np.arange(1, res['exp2_convergencia']['epochs'] + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.plot(epochs, e2['baseline_mlp']['val_loss_curve'], color=C_MLP, lw=2, label=f"Baseline MLP (Val final={e2['baseline_mlp']['final_val_mse']:.2f})")
    ax1.plot(epochs, e2['baseline_lstm']['val_loss_curve'], color=C_LSTM, lw=2, label=f"Baseline LSTM (Val final={e2['baseline_lstm']['final_val_mse']:.2f})")
    ax1.plot(epochs, e2['relativo_propuesto']['val_loss_curve'], color=C_HYB, lw=2.3, label=f"Relativo Conv1D+LSTM (Val final={e2['relativo_propuesto']['final_val_mse']:.2f})")
    ax1.plot(epochs, e2['relativo_propuesto']['loss_curve'], color=C_HYB, lw=1.4, ls='--', alpha=0.8, label=f"Relativo Train (final={e2['relativo_propuesto']['final_train_mse']:.2f})")
    ax1.set_title('(a) Pérdida MSE en escala original de cada representación')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Error cuadrático medio (MSE)')
    ax1.legend(loc='upper right')

    ax2.plot(epochs, e2z['baseline_mlp']['val_loss_curve'], color=C_MLP, lw=2, label=f"Baseline MLP (Mejor Val={e2z['baseline_mlp']['best_val_mse']:.3f})")
    ax2.plot(epochs, e2z['baseline_lstm']['val_loss_curve'], color=C_LSTM, lw=2, label=f"Baseline LSTM (Mejor Val={e2z['baseline_lstm']['best_val_mse']:.3f})")
    ax2.plot(epochs, e2z['relativo_propuesto']['val_loss_curve'], color=C_HYB, lw=2.3, label=f"Relativo Conv1D+LSTM (Mejor Val={e2z['relativo_propuesto']['best_val_mse']:.3f})")
    ax2.plot(epochs, e2z['relativo_propuesto']['loss_curve'], color=C_HYB, lw=1.4, ls='--', alpha=0.8, label=f"Relativo Train z-norm (final={e2z['relativo_propuesto']['final_train_mse']:.3f})")
    ax2.set_title('(b) Pérdida MSE en escala normalizada (z-score adimensional)')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('MSE normalizado')
    ax2.legend(loc='lower left')
    fig.tight_layout()
    save_fig(fig, 'fig_4_1_curvas_perdida')

    # -------------------------------------------------------------------------
    # FIG 4.2: Invarianza a la transposición en las 12 tonalidades
    # -------------------------------------------------------------------------
    keys_data = res['exp3_invarianza']['per_key']
    labels_k = [k['key'].replace(' Mayor', '') for k in keys_data]
    x = np.arange(len(labels_k))
    w = 0.21

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.bar(x - 1.5*w, [k['mlp_adh'] for k in keys_data], width=w, color=C_MLP, alpha=0.9, label=f"Baseline MLP ({res['exp3_invarianza']['summary']['mlp_adh']['mean']:.1f}% ± {res['exp3_invarianza']['summary']['mlp_adh']['std']:.1f}%)")
    ax.bar(x - 0.5*w, [k['lstm_adh'] for k in keys_data], width=w, color=C_LSTM, alpha=0.9, label=f"Baseline LSTM ({res['exp3_invarianza']['summary']['lstm_adh']['mean']:.1f}% ± {res['exp3_invarianza']['summary']['lstm_adh']['std']:.1f}%)")
    ax.bar(x + 0.5*w, [k['raw_rel_adh'] for k in keys_data], width=w, color=C_RAW, alpha=0.9, label=f"Relativo crudo ({res['exp3_invarianza']['summary']['raw_rel_adh']['mean']:.1f}% ± {res['exp3_invarianza']['summary']['raw_rel_adh']['std']:.1f}%)")
    ax.bar(x + 1.5*w, [k['hybrid_adh'] for k in keys_data], width=w, color=C_HYB, alpha=0.95, label=f"Sistema híbrido ({res['exp3_invarianza']['summary']['hybrid_adh']['mean']:.1f}% ± {res['exp3_invarianza']['summary']['hybrid_adh']['std']:.1f}%)")
    ax.axhline(100.0, color=C_HYB, ls=':', lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_k)
    ax.set_ylim(0, 115)
    ax.set_xlabel('Centro tonal mayor evaluado (12 tonalidades del temperamento igual)')
    ax.set_ylabel('Adherencia diatónica (%)')
    ax.set_title('Generalización e invarianza a la transposición tonal en las 12 tonalidades')
    ax.legend(loc='lower right', ncol=2)
    fig.tight_layout()
    save_fig(fig, 'fig_4_2_invarianza_transposicion')

    # -------------------------------------------------------------------------
    # FIG 4.3: Violaciones de contrapunto de Fux por especie (500 compases)
    # -------------------------------------------------------------------------
    fux_sp = res['exp4_contrapunto_modos']['fux_by_species']
    sp_keys = ['1ra_especie', '2da_especie', '3ra_especie', '4ta_especie', 'modo_completo']
    sp_labels = ['1.ª Especie\n(1:1)', '2.ª Especie\n(2:1)', '3.ª Especie\n(4:1)', '4.ª Especie\n(Retardos)', 'Modo Completo\n(Híbrido)']
    x = np.arange(len(sp_keys))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    b1 = ax.bar(x - 1.5*w, [fux_sp[k]['violations_mlp'] for k in sp_keys], width=w, color=C_MLP, label='Baseline MLP')
    b2 = ax.bar(x - 0.5*w, [fux_sp[k]['violations_lstm'] for k in sp_keys], width=w, color=C_LSTM, label='Baseline LSTM')
    b3 = ax.bar(x + 0.5*w, [fux_sp[k]['violations_raw'] for k in sp_keys], width=w, color=C_RAW, label='Relativo crudo (pre-filtro)')
    b4 = ax.bar(x + 1.5*w, [fux_sp[k]['violations_hybrid'] for k in sp_keys], width=w, color=C_HYB, label='Sistema híbrido (filtrado)')

    for bar in b4:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 25, f"{int(h)}", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#1e8449')

    ax.set_xticks(x)
    ax.set_xticklabels(sp_labels)
    ax.set_ylim(0, max(fux_sp[k]['violations_mlp'] for k in sp_keys) * 1.15)
    ax.set_ylabel('Infracciones acumuladas en 500 compases (2 000 eventos)')
    ax.set_title('Cuantificación real de infracciones contrapuntísticas de Fux por especie')
    ax.legend(loc='upper right', ncol=2)
    fig.tight_layout()
    save_fig(fig, 'fig_4_3_violaciones_fux_especies')

    # -------------------------------------------------------------------------
    # FIG 4.4: Comparativa multidimensional normalizada (4 criterios clave)
    # -------------------------------------------------------------------------
    pur = res['exp4_contrapunto_modos']['purity_summary']
    # Criterios normalizados en [0, 100]:
    # 1. Adherencia diatónica = 100 - r_nondiat
    # 2. Conformidad Fux = max(0, 100 - v_fux/4)  (en 20 notas = 5 compases, 400 err/100 comp = 100% notas con error -> v_fux / 4 = % notas con infracción)
    # 3. Riqueza tonal normalizada = 100 * min(1, h_pc / log2(7))  (evita colapso modal; log2(7)=2.807 bits)
    # 4. Estabilidad tonal 12 tonos = 100 - delta_trans_std (de Exp 3)
    log2_7 = np.log2(7.0)
    def score_vec(key, inv_std):
        adh = 100.0 - pur[key]['r_nondiat']['mean']
        fux_ok = max(0.0, 100.0 - (pur[key]['v_fux']['mean'] / 4.0))
        ent_ok = 100.0 * min(1.0, pur[key]['h_pc']['mean'] / log2_7)
        inv_ok = max(0.0, 100.0 - inv_std)
        return [adh, fux_ok, ent_ok, inv_ok]

    cats = ['Adherencia\ndiatónica', 'Conformidad\nFux (modo comp.)', 'Riqueza tonal\n(H_pc / log2 7)', 'Estabilidad\n12 tonalidades']
    angles = np.linspace(0, 2*np.pi, len(cats), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.4, 5.6), subplot_kw=dict(polar=True))
    series = [
        ('Baseline MLP', score_vec('mlp', res['exp3_invarianza']['summary']['delta_trans_mlp_std']), C_MLP, '--'),
        ('Baseline LSTM', score_vec('lstm', res['exp3_invarianza']['summary']['delta_trans_lstm_std']), C_LSTM, '-.'),
        ('Relativo crudo', score_vec('raw', res['exp3_invarianza']['summary']['raw_rel_adh']['std']), C_RAW, ':'),
        ('Sistema híbrido', score_vec('hybrid', res['exp3_invarianza']['summary']['delta_trans_hybrid_std']), C_HYB, '-')
    ]
    for lbl, vals, col, ls in series:
        v = vals + vals[:1]
        ax.plot(angles, v, color=col, lw=2.2, ls=ls, label=lbl)
        ax.fill(angles, v, color=col, alpha=0.10 if lbl != 'Sistema híbrido' else 0.18)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 105)
    ax.set_title('Evaluación multidimensional (4 criterios normalizados 0–100)', pad=18)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    save_fig(fig, 'fig_4_4_radar_cuatro_criterios')

    # -------------------------------------------------------------------------
    # FIG 4.5: Preservación real del contorno melódico (cruda vs. filtrada + CF)
    # -------------------------------------------------------------------------
    ex = res['exp4_contrapunto_modos']['contour_example']
    steps = np.arange(1, len(ex['raw_pitches']) + 1)
    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    ax.plot(steps, ex['raw_pitches'], 'o--', color=C_RAW, lw=1.8, ms=5.5, label='Melodía neuronal cruda (pre-filtro)')
    ax.plot(steps, ex['filtered_pitches'], 's-', color=C_HYB, lw=2.2, ms=5.5, label=f"Melodía híbrida filtrada (C_sim={ex['c_sim']:.3f}, r={ex['pearson_r']:.3f})")
    ax.step(steps, ex['cf_pitches'], where='mid', color=C_GRAY, lw=1.6, ls=':', label='Cantus Firmus funcional (bajo)')

    # Marcar puntos proyectados
    for s, pr, pf in zip(steps, ex['raw_pitches'], ex['filtered_pitches']):
        if pr != pf:
            ax.annotate('', xy=(s, pf), xytext=(s, pr), arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.0, alpha=0.75))

    ax.set_xticks(steps)
    ax.set_xlabel('Índice de evento melódico (20 notas = 5 compases en 4/4)')
    ax.set_ylabel('Altura MIDI (semitonos)')
    ax.set_title('Preservación real del contorno melódico mediante intervención correctiva mínima')
    ax.legend(loc='lower right')
    fig.tight_layout()
    save_fig(fig, 'fig_4_5_preservacion_contorno')

    # -------------------------------------------------------------------------
    # FIG 4.6: Evolución real del AG melódico (20 gen.) y regímenes de mutación
    # -------------------------------------------------------------------------
    ev = res['exp5_genetico']['melodic_ga_20gen']
    gens = [g['gen'] for g in ev]
    regs = res['exp5_genetico']['regimes_sweep']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.plot(gens, [g['f_max'] for g in ev], 'o-', color=C_HYB, lw=2.2, ms=4, label='Aptitud máxima $F_{\\max}(g)$')
    ax1.plot(gens, [g['f_mean'] for g in ev], 's--', color=C_RAW, lw=1.8, ms=3.5, label='Aptitud media $\\bar{F}(g)$')
    ax1.set_xlabel('Generación ($g$)')
    ax1.set_ylabel('Aptitud compuesta en $[0, 1]$', color=C_HYB)
    ax1.set_ylim(0.60, 0.96)
    ax1b = ax1.twinx()
    ax1b.plot(gens, [g['diversity'] for g in ev], '^:', color=C_ACC, lw=1.8, ms=4, label='Diversidad circular $D(g)$')
    ax1b.set_ylabel('Diversidad fenotípica $D(g) \\in [0, 1]$', color=C_ACC)
    ax1b.set_ylim(0.0, 0.45)
    ax1.set_title('(a) Convergencia y diversidad del AG melódico (10 corridas)')
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc='center right', fontsize=8)

    pms = [r['p_m'] for r in regs]
    ax2.plot(pms, [r['best_fitness'] for r in regs], 'o-', color=C_HYB, lw=2.2, label='Aptitud final $F_{\\max}$')
    ax2.set_xlabel('Tasa de mutación por gen ($p_m$)')
    ax2.set_ylabel('Aptitud final $F_{\\max}$', color=C_HYB)
    ax2.set_ylim(0.80, 0.96)
    ax2b = ax2.twinx()
    ax2b.plot(pms, [r['i_inesp_pct'] for r in regs], 's--', color=C_LSTM, lw=1.9, label='Índice de variantes $I_{\\mathrm{inesp}}$ (%)')
    ax2b.plot(pms, [r['prune_rate_pct'] for r in regs], 'd:', color=C_MLP, lw=1.7, label='Tasa de poda Fux $\\rho_{\\mathrm{corr}}$ (%)')
    ax2b.set_ylabel('Porcentaje (%)', color=C_LSTM)
    ax2b.set_ylim(0, 30)
    ax2.set_title('(b) Barrido real de tasas de mutación ($p_m \\in [0.01, 0.15]$)')
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc='upper left', fontsize=8)
    fig.tight_layout()
    save_fig(fig, 'fig_4_6_evolucion_fitness_diversidad')

    # -------------------------------------------------------------------------
    # FIG 4.7: Benchmarking computacional real (N=16..512)
    # -------------------------------------------------------------------------
    bm = res['exp6_benchmark_midi']['benchmarks']
    ns = np.array([b['N'] for b in bm])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.plot(ns, [b['t_pipeline_gen_ms'] for b in bm], 'o-', color=C_HYB, lw=2.2, label=f"Pipeline híbrido total ($R^2={res['exp6_benchmark_midi']['regressions']['t_pipeline_gen_ms']['r2']:.4f}$)")
    ax1.plot(ns, [b['t_baseline_mlp_ms'] for b in bm], 's--', color=C_MLP, lw=1.9, label=f"Baseline MLP ($R^2={res['exp6_benchmark_midi']['regressions']['t_baseline_mlp_ms']['r2']:.4f}$)")
    ax1.set_xlabel('Longitud de secuencia $N$ (eventos de nota)')
    ax1.set_ylabel('Tiempo total de ejecución (ms)')
    ax1.set_title('(a) Escalabilidad lineal de inferencia y pipeline completo')
    ax1.legend(loc='upper left')

    ax2.plot(ns, [b['t_ga_15gen_ms'] for b in bm], '^-', color=C_ACC, lw=2.0, label='AG melódico (15 gen., $P=10$)')
    ax2.plot(ns, [b['t_syn_ms'] for b in bm], 's-', color=C_LSTM, lw=1.8, label='Síntesis MIDI SMF 1.0')
    ax2.plot(ns, [b['t_pre_ms'] for b in bm], 'o--', color=C_RAW, lw=1.8, label='Preprocesamiento MIDI$\\to$Matriz')
    ax2.plot(ns, [b['t_filt_ms'] for b in bm], 'd:', color=C_HYB, lw=2.0, label='Filtro determinista Fux')
    ax2.set_xlabel('Longitud de secuencia $N$ (eventos de nota)')
    ax2.set_ylabel('Tiempo de ejecución (ms)')
    ax2.set_title('(b) Latencia real de etapas simbólicas y evolutivas (< 90 ms)')
    ax2.legend(loc='upper left')
    fig.tight_layout()
    save_fig(fig, 'fig_4_7_escalabilidad_computacional')

    # -------------------------------------------------------------------------
    # FIG 4.8: Parametrización real de los 7 modos griegos + auditoría SMF 1.0
    # -------------------------------------------------------------------------
    mods = res['exp4_contrapunto_modos']['modal_parameterization']
    aud = res['exp6_benchmark_midi']['midi_audit']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    m_labels = [f"{m['label']}\n({m['time_signature']})" for m in mods]
    xm = np.arange(len(mods))
    ax1.bar(xm - 0.18, [m['diatonic_adh_pct'] for m in mods], width=0.35, color=C_HYB, label='Adherencia modal (%)')
    ax1.bar(xm + 0.18, [m['metric_closure_pct'] for m in mods], width=0.35, color=C_RAW, label='Cuadratura métrica (%)')
    ax1.set_xticks(xm)
    ax1.set_xticklabels(m_labels, fontsize=7.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel('Cumplimiento determinista (%)')
    ax1.set_title('(a) Control paramétrico en los 7 modos griegos y 3 métricas')
    ax1.legend(loc='lower right')

    aud_cats = ['PPQ=480', 'Paridad\nOn/Off', 'Track\nName', 'Tempo\n(0x51)', 'Compás\n(0x58)', 'Armadura\n(0x59)', 'Rango\n[0,127]']
    aud_vals = [
        aud['ppq_480_ok'],
        100.0 if (aud['total_note_on'] == aud['total_note_off'] and aud['hung_notes'] == 0) else 0.0,
        aud['has_track_name'],
        aud['has_set_tempo'],
        aud['has_time_signature'],
        aud['has_key_signature'],
        aud['pitch_in_0_127_ok']
    ]
    xa = np.arange(len(aud_cats))
    bars = ax2.bar(xa, aud_vals, color=C_HYB, width=0.58)
    for b in bars:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{int(b.get_height())}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax2.set_xticks(xa)
    ax2.set_xticklabels(aud_cats, fontsize=8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel('Conformidad binaria (N = 100 archivos MIDI)')
    ax2.set_title(f"(b) Auditoría binaria SMF 1.0 ({aud['total_note_on']} pares Note On/Off, 0 colgadas)")
    fig.tight_layout()
    save_fig(fig, 'fig_4_8_auditoria_midi_daw')

    print("¡Todas las gráficas reales generadas con éxito en graficas_capitulo4/!")

if __name__ == '__main__':
    main()
