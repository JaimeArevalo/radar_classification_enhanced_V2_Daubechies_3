#!/usr/bin/env python3
"""
SNR Analysis Pipeline
=====================

Pipeline automatizado para análisis de SNR en clasificación de señales radar.
Ejecuta análisis de estructura SNR y evaluación del modelo en diferentes niveles SNR.

Autor: IA Assistant
Fecha: 2025
"""

import os
import sys
import logging
import time
import subprocess
import argparse
from pathlib import Path

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def run_command(command, description):
    """
    Ejecuta un comando y maneja errores
    
    Args:
        command (str): Comando a ejecutar
        description (str): Descripción del comando
        
    Returns:
        bool: True si el comando fue exitoso, False en caso contrario
    """
    logger.info(f"Ejecutando: {description}")
    logger.info(f"Comando: {command}")
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            logger.info(f"Salida: {result.stdout.strip()}")
        
        logger.info(f"✅ {description} completado exitosamente")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Error en {description}: {e}")
        if e.stderr:
            logger.error(f"Error detallado: {e.stderr}")
        return False
    except Exception as e:
        logger.error(f"❌ Error inesperado en {description}: {e}")
        return False

def check_output_files(output_dir):
    """
    Verifica que todos los archivos de output se hayan generado correctamente
    
    Args:
        output_dir (str): Directorio de salida
        
    Returns:
        bool: True si todos los archivos están presentes
    """
    logger.info("Verificando archivos de output...")
    
    expected_files = [
        'snr_analysis.json',
        'snr_summary.txt',
        'snr_structure_analysis.png',
        'snr_performance.csv',
        'snr_performance.json',
        'snr_vs_accuracy.png',
        'snr_summary.txt',
        'latex_table.txt'
    ]
    
    missing_files = []
    for filename in expected_files:
        filepath = os.path.join(output_dir, filename)
        if not os.path.exists(filepath):
            missing_files.append(filename)
        else:
            file_size = os.path.getsize(filepath)
            logger.info(f"✅ {filename} ({file_size} bytes)")
    
    if missing_files:
        logger.warning(f"❌ Archivos faltantes: {missing_files}")
        return False
    
    logger.info("✅ Todos los archivos de output verificados")
    return True

def print_summary(output_dir, execution_time):
    """
    Imprime un resumen final del análisis
    
    Args:
        output_dir (str): Directorio de salida
        execution_time (float): Tiempo de ejecución en segundos
    """
    logger.info("=" * 60)
    logger.info("🎯 ANÁLISIS SNR COMPLETADO EXITOSAMENTE")
    logger.info("=" * 60)
    
    # Leer resultados principales
    snr_performance_csv = os.path.join(output_dir, 'snr_performance.csv')
    if os.path.exists(snr_performance_csv):
        import pandas as pd
        try:
            df = pd.read_csv(snr_performance_csv)
            valid_results = df[df['samples'] > 0]
            
            if len(valid_results) > 0:
                best_snr = valid_results.loc[valid_results['accuracy'].idxmax()]
                worst_snr = valid_results.loc[valid_results['accuracy'].idxmin()]
                
                logger.info("📊 RESULTADOS PRINCIPALES:")
                logger.info(f"   • Niveles SNR evaluados: {len(valid_results)}")
                logger.info(f"   • Rango SNR: {valid_results['snr_level'].min()} a {valid_results['snr_level'].max()} dB")
                logger.info(f"   • Mejor rendimiento: SNR {best_snr['snr_level']} dB (Accuracy: {best_snr['accuracy']:.4f})")
                logger.info(f"   • Peor rendimiento: SNR {worst_snr['snr_level']} dB (Accuracy: {worst_snr['accuracy']:.4f})")
                logger.info(f"   • Total muestras evaluadas: {valid_results['samples'].sum():,}")
        except Exception as e:
            logger.warning(f"No se pudieron leer los resultados: {e}")
    
    logger.info("📁 ARCHIVOS GENERADOS:")
    logger.info(f"   • Análisis estructura: {output_dir}/snr_analysis.json")
    logger.info(f"   • Resultados evaluación: {output_dir}/snr_performance.csv")
    logger.info(f"   • Visualización SNR: {output_dir}/snr_vs_accuracy.png")
    logger.info(f"   • Reporte detallado: {output_dir}/snr_summary.txt")
    logger.info(f"   • Tabla LaTeX: {output_dir}/latex_table.txt")
    
    logger.info(f"⏱️  TIEMPO TOTAL: {execution_time:.2f} segundos ({execution_time/60:.1f} minutos)")
    
    logger.info("🎉 ¡Análisis SNR completado! Los resultados están listos para el paper.")

def main():
    """Función principal del pipeline"""
    parser = argparse.ArgumentParser(description='Pipeline de análisis SNR para clasificación radar')
    
    # Argumentos requeridos
    parser.add_argument('--dataset', type=str, required=True,
                       help='Ruta al archivo HDF5 del dataset')
    parser.add_argument('--model', type=str, required=True,
                       help='Ruta al modelo Keras (.h5)')
    
    # Argumentos opcionales
    parser.add_argument('--output_dir', type=str, default='results/snr_analysis',
                       help='Directorio de salida para resultados')
    parser.add_argument('--combine_am', action='store_true', default=True,
                       help='Combinar señales AM (por defecto: True)')
    parser.add_argument('--skip_structure_analysis', action='store_true',
                       help='Saltar análisis de estructura SNR')
    
    args = parser.parse_args()
    
    # Verificar archivos de entrada
    if not os.path.exists(args.dataset):
        logger.error(f"❌ Dataset no encontrado: {args.dataset}")
        return 1
    
    if not os.path.exists(args.model):
        logger.error(f"❌ Modelo no encontrado: {args.model}")
        return 1
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Iniciar cronómetro
    start_time = time.time()
    
    logger.info("🚀 INICIANDO PIPELINE DE ANÁLISIS SNR")
    logger.info("=" * 50)
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Modelo: {args.model}")
    logger.info(f"Directorio salida: {args.output_dir}")
    logger.info(f"Combinar AM: {args.combine_am}")
    logger.info("=" * 50)
    
    # STEP 1: Análisis de estructura SNR
    if not args.skip_structure_analysis:
        logger.info("\n📋 PASO 1: Análisis de estructura SNR")
        structure_cmd = f"python scripts/snr_structure_analysis.py --dataset {args.dataset} --output_dir {args.output_dir}"
        
        if not run_command(structure_cmd, "Análisis de estructura SNR"):
            logger.error("❌ Falló el análisis de estructura SNR")
            return 1
    else:
        logger.info("⏭️  Saltando análisis de estructura SNR")
    
    # STEP 2: Evaluación del modelo por SNR
    logger.info("\n🔍 PASO 2: Evaluación del modelo por SNR")
    evaluation_cmd = f"python scripts/evaluate_model_snr.py --model {args.model} --dataset {args.dataset} --output_dir {args.output_dir}"
    
    if args.combine_am:
        evaluation_cmd += " --combine_am"
    
    if not run_command(evaluation_cmd, "Evaluación del modelo por SNR"):
        logger.error("❌ Falló la evaluación del modelo por SNR")
        return 1
    
    # STEP 3: Verificación de outputs
    logger.info("\n✅ PASO 3: Verificación de archivos de output")
    if not check_output_files(args.output_dir):
        logger.warning("⚠️  Algunos archivos de output no se generaron correctamente")
    
    # STEP 4: Resumen final
    execution_time = time.time() - start_time
    print_summary(args.output_dir, execution_time)
    
    return 0

if __name__ == '__main__':
    exit(main()) 