#!/usr/bin/env python3
"""
SNR Structure Analysis Script
============================

Este script analiza la estructura de SNR en el dataset HDF5 para extraer
información sobre los niveles de SNR disponibles y crear el mapeo correspondiente.

Autor: IA Assistant
Fecha: 2025
"""

import h5py
import numpy as np
import ast
import logging
import os
import json
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def analyze_snr_structure(dataset_path):
    """
    Analiza la estructura de SNR en el dataset HDF5
    
    Args:
        dataset_path (str): Ruta al archivo HDF5 del dataset
        
    Returns:
        dict: Información sobre la estructura SNR
    """
    logger.info(f"Analizando estructura SNR en: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset no encontrado: {dataset_path}")
    
    # Contenedores para análisis
    all_snr_indices = []
    snr_by_modulation = defaultdict(list)
    key_structure = []
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            # Obtener todas las keys
            all_keys = list(f.keys())
            logger.info(f"Total de keys en el dataset: {len(all_keys)}")
            
            # Analizar cada key
            for i, key in enumerate(all_keys):
                if i % 10000 == 0:
                    logger.info(f"Procesando key {i}/{len(all_keys)}")
                
                # Parsear la key como tupla
                try:
                    if isinstance(key, str) and '(' in key:
                        key_tuple = ast.literal_eval(key)
                    elif isinstance(key, tuple):
                        key_tuple = key
                    else:
                        logger.warning(f"Key no reconocida: {key}")
                        continue
                    
                    # Extraer componentes
                    modulation = key_tuple[0]
                    signal_type = key_tuple[1]
                    param1 = key_tuple[2] if len(key_tuple) > 2 else None
                    snr_index = key_tuple[3] if len(key_tuple) > 3 else None
                    
                    # Guardar estructura
                    key_structure.append({
                        'key': key,
                        'modulation': modulation,
                        'signal_type': signal_type,
                        'param1': param1,
                        'snr_index': snr_index
                    })
                    
                    # Recolectar índices SNR
                    if snr_index is not None:
                        all_snr_indices.append(snr_index)
                        snr_by_modulation[f"{modulation}_{signal_type}"].append(snr_index)
                        
                except Exception as e:
                    logger.warning(f"Error parseando key {key}: {e}")
                    continue
    
    except Exception as e:
        logger.error(f"Error abriendo dataset: {e}")
        raise
    
    # Análisis de índices SNR
    unique_snr_indices = sorted(set(all_snr_indices))
    logger.info(f"Índices SNR únicos encontrados: {unique_snr_indices}")
    
    # Crear mapeo SNR
    snr_mapping = {}
    for snr_index in unique_snr_indices:
        # Convertir a entero si es string
        if isinstance(snr_index, str):
            try:
                snr_index_int = int(snr_index)
            except ValueError:
                logger.warning(f"Índice SNR no numérico: {snr_index}")
                continue
        else:
            snr_index_int = snr_index
        
        # Mapeo cíclico: índice -> SNR dB
        snr_dB = -20 + (snr_index_int % 20) * 2
        snr_mapping[snr_index] = snr_dB
    
    # Análisis por modulación
    modulation_snr_analysis = {}
    for modulation, snr_indices in snr_by_modulation.items():
        unique_snrs = sorted(set(snr_indices))
        snr_values = [snr_mapping[idx] for idx in unique_snrs]
        modulation_snr_analysis[modulation] = {
            'snr_indices': unique_snrs,
            'snr_values_dB': snr_values,
            'count': len(snr_indices)
        }
    
    # Crear reporte
    analysis_results = {
        'dataset_path': dataset_path,
        'total_keys': len(all_keys),
        'unique_snr_indices': unique_snr_indices,
        'snr_mapping': snr_mapping,
        'modulation_analysis': modulation_snr_analysis,
        'key_structure_sample': key_structure[:10],  # Primeras 10 keys como ejemplo
        'snr_range_dB': {
            'min': min(snr_mapping.values()),
            'max': max(snr_mapping.values())
        }
    }
    
    return analysis_results

def create_snr_summary_report(analysis_results, output_dir):
    """
    Crea un reporte detallado del análisis SNR
    
    Args:
        analysis_results (dict): Resultados del análisis
        output_dir (str): Directorio de salida
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Crear reporte de texto
    report_path = os.path.join(output_dir, 'snr_summary.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("ANÁLISIS DE ESTRUCTURA SNR - DATASET RADAR\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Dataset: {analysis_results['dataset_path']}\n")
        f.write(f"Total de keys: {analysis_results['total_keys']:,}\n\n")
        
        f.write("MAPEO SNR:\n")
        f.write("-" * 20 + "\n")
        f.write("Índice SNR -> SNR (dB)\n")
        for idx, snr_dB in analysis_results['snr_mapping'].items():
            f.write(f"  {idx} -> {snr_dB} dB\n")
        
        f.write(f"\nRango SNR: {analysis_results['snr_range_dB']['min']} a {analysis_results['snr_range_dB']['max']} dB\n\n")
        
        f.write("ANÁLISIS POR MODULACIÓN:\n")
        f.write("-" * 30 + "\n")
        for modulation, data in analysis_results['modulation_analysis'].items():
            f.write(f"\n{modulation}:\n")
            f.write(f"  Muestras: {data['count']:,}\n")
            f.write(f"  Niveles SNR disponibles: {len(data['snr_values_dB'])}\n")
            f.write(f"  SNR range: {min(data['snr_values_dB'])} a {max(data['snr_values_dB'])} dB\n")
        
        f.write("\nEJEMPLO DE ESTRUCTURA DE KEYS:\n")
        f.write("-" * 35 + "\n")
        for i, key_data in enumerate(analysis_results['key_structure_sample']):
            f.write(f"Key {i+1}: {key_data['key']}\n")
            f.write(f"  Modulación: {key_data['modulation']}\n")
            f.write(f"  Tipo señal: {key_data['signal_type']}\n")
            f.write(f"  Parámetro: {key_data['param1']}\n")
            f.write(f"  Índice SNR: {key_data['snr_index']}\n")
            if key_data['snr_index'] is not None:
                snr_dB = analysis_results['snr_mapping'][key_data['snr_index']]
                f.write(f"  SNR real: {snr_dB} dB\n")
            f.write("\n")
    
    logger.info(f"Reporte guardado en: {report_path}")
    
    # Guardar resultados en JSON
    json_path = os.path.join(output_dir, 'snr_analysis.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(analysis_results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Análisis JSON guardado en: {json_path}")
    
    return report_path, json_path

def create_snr_visualization(analysis_results, output_dir):
    """
    Crea visualizaciones del análisis SNR
    
    Args:
        analysis_results (dict): Resultados del análisis
        output_dir (str): Directorio de salida
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Configurar estilo
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Figura 1: Distribución de índices SNR
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Subplot 1: Distribución de índices SNR
    snr_indices = list(analysis_results['snr_mapping'].keys())
    snr_values = list(analysis_results['snr_mapping'].values())
    
    axes[0, 0].bar(snr_indices, snr_values, color='skyblue', alpha=0.7)
    axes[0, 0].set_xlabel('Índice SNR')
    axes[0, 0].set_ylabel('SNR (dB)')
    axes[0, 0].set_title('Mapeo Índice SNR → SNR (dB)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Subplot 2: Rango SNR por modulación
    modulations = list(analysis_results['modulation_analysis'].keys())
    min_snrs = [min(data['snr_values_dB']) for data in analysis_results['modulation_analysis'].values()]
    max_snrs = [max(data['snr_values_dB']) for data in analysis_results['modulation_analysis'].values()]
    
    x_pos = np.arange(len(modulations))
    axes[0, 1].barh(x_pos, [max_snr - min_snr for min_snr, max_snr in zip(min_snrs, max_snrs)], 
                     left=min_snrs, alpha=0.7, color='lightcoral')
    axes[0, 1].set_yticks(x_pos)
    axes[0, 1].set_yticklabels(modulations)
    axes[0, 1].set_xlabel('SNR (dB)')
    axes[0, 1].set_title('Rango SNR por Modulación')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Subplot 3: Conteo de muestras por modulación
    sample_counts = [data['count'] for data in analysis_results['modulation_analysis'].values()]
    axes[1, 0].bar(modulations, sample_counts, color='lightgreen', alpha=0.7)
    axes[1, 0].set_xlabel('Modulación')
    axes[1, 0].set_ylabel('Número de Muestras')
    axes[1, 0].set_title('Distribución de Muestras por Modulación')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Subplot 4: Niveles SNR disponibles
    all_snr_levels = sorted(set(snr_values))
    axes[1, 1].plot(all_snr_levels, range(len(all_snr_levels)), 'o-', color='purple', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel('SNR (dB)')
    axes[1, 1].set_ylabel('Nivel SNR')
    axes[1, 1].set_title('Niveles SNR Disponibles')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'snr_structure_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Visualización guardada en: {plot_path}")

def main():
    """Función principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Análisis de estructura SNR en dataset radar')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Ruta al archivo HDF5 del dataset')
    parser.add_argument('--output_dir', type=str, default='results/snr_analysis',
                       help='Directorio de salida para resultados')
    
    args = parser.parse_args()
    
    try:
        # Analizar estructura SNR
        logger.info("Iniciando análisis de estructura SNR...")
        analysis_results = analyze_snr_structure(args.dataset)
        
        # Crear reportes
        logger.info("Creando reportes...")
        report_path, json_path = create_snr_summary_report(analysis_results, args.output_dir)
        
        # Crear visualizaciones
        logger.info("Creando visualizaciones...")
        create_snr_visualization(analysis_results, args.output_dir)
        
        # Resumen final
        logger.info("=" * 50)
        logger.info("ANÁLISIS SNR COMPLETADO")
        logger.info("=" * 50)
        logger.info(f"Dataset analizado: {args.dataset}")
        logger.info(f"Total de keys: {analysis_results['total_keys']:,}")
        logger.info(f"Índices SNR únicos: {len(analysis_results['unique_snr_indices'])}")
        logger.info(f"Rango SNR: {analysis_results['snr_range_dB']['min']} a {analysis_results['snr_range_dB']['max']} dB")
        logger.info(f"Modulaciones analizadas: {len(analysis_results['modulation_analysis'])}")
        logger.info(f"Reporte: {report_path}")
        logger.info(f"JSON: {json_path}")
        logger.info(f"Visualización: {args.output_dir}/snr_structure_analysis.png")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error en análisis SNR: {e}")
        return 1

if __name__ == '__main__':
    exit(main()) 