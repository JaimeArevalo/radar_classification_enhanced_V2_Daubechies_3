#!/usr/bin/env python3
"""
Análisis de Resultados SNR
==========================

Script para analizar y mostrar los resultados del análisis SNR.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def analyze_snr_results():
    """Analiza los resultados del análisis SNR"""
    
    # Cargar resultados
    df = pd.read_csv('results/snr_analysis/snr_performance.csv')
    
    print("RESULTADOS DEL ANÁLISIS SNR")
    print("=" * 50)
    print(f"Mejor precisión: {df.accuracy.max():.4f} en SNR {df.loc[df.accuracy.idxmax(), 'snr_level']} dB")
    print(f"Peor precisión: {df.accuracy.min():.4f} en SNR {df.loc[df.accuracy.idxmin(), 'snr_level']} dB")
    print(f"Precisión promedio: {df.accuracy.mean():.4f}")
    print(f"Desviación estándar: {df.accuracy.std():.4f}")
    
    print("\nPrecisión por nivel SNR:")
    print("-" * 30)
    for _, row in df.iterrows():
        print(f"  SNR {row.snr_level:3d} dB: {row.accuracy:.4f}")
    
    # Crear gráfico
    plt.figure(figsize=(12, 8))
    
    # Gráfico principal
    plt.subplot(2, 2, 1)
    plt.plot(df.snr_level, df.accuracy, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Precisión')
    plt.title('Precisión vs SNR')
    plt.grid(True, alpha=0.3)
    plt.ylim(0.85, 0.95)
    
    # Gráfico de métricas adicionales
    plt.subplot(2, 2, 2)
    plt.plot(df.snr_level, df.precision, 'ro-', label='Precision', linewidth=2)
    plt.plot(df.snr_level, df.recall, 'go-', label='Recall', linewidth=2)
    plt.plot(df.snr_level, df.f1_score, 'mo-', label='F1-Score', linewidth=2)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Métricas')
    plt.title('Métricas vs SNR')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico de precisión AM
    plt.subplot(2, 2, 3)
    plt.plot(df.snr_level, df.am_accuracy, 'co-', linewidth=2, markersize=8)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Precisión AM')
    plt.title('Precisión AM vs SNR')
    plt.grid(True, alpha=0.3)
    
    # Gráfico de distribución de precisión
    plt.subplot(2, 2, 4)
    plt.hist(df.accuracy, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Precisión')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de Precisión')
    plt.axvline(df.accuracy.mean(), color='red', linestyle='--', label=f'Media: {df.accuracy.mean():.3f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('results/snr_analysis/snr_analysis_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Análisis adicional
    print("\nANÁLISIS ADICIONAL")
    print("=" * 30)
    
    # SNR óptimo
    optimal_snr = df.loc[df.accuracy.idxmax(), 'snr_level']
    print(f"SNR óptimo para clasificación: {optimal_snr} dB")
    
    # Rango de SNR efectivo (precisión > 90%)
    effective_snr = df[df.accuracy > 0.90]
    if len(effective_snr) > 0:
        print(f"Rango SNR efectivo (>90%): {effective_snr.snr_level.min()} a {effective_snr.snr_level.max()} dB")
    
    # Correlación SNR-Precisión
    correlation = df.snr_level.corr(df.accuracy)
    print(f"Correlación SNR-Precisión: {correlation:.3f}")
    
    # Guardar resumen
    with open('results/snr_analysis/analysis_summary.txt', 'w') as f:
        f.write("RESUMEN DEL ANÁLISIS SNR\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Mejor precisión: {df.accuracy.max():.4f} en SNR {df.loc[df.accuracy.idxmax(), 'snr_level']} dB\n")
        f.write(f"Peor precisión: {df.accuracy.min():.4f} en SNR {df.loc[df.accuracy.idxmin(), 'snr_level']} dB\n")
        f.write(f"Precisión promedio: {df.accuracy.mean():.4f}\n")
        f.write(f"Desviación estándar: {df.accuracy.std():.4f}\n")
        f.write(f"SNR óptimo: {optimal_snr} dB\n")
        f.write(f"Correlación SNR-Precisión: {correlation:.3f}\n")
    
    print(f"\nResumen guardado en: results/snr_analysis/analysis_summary.txt")
    print(f"Gráfico guardado en: results/snr_analysis/snr_analysis_summary.png")

if __name__ == "__main__":
    analyze_snr_results() 