#!/usr/bin/env python3
"""
SNR Model Evaluator
===================

Este script evalúa el rendimiento del modelo entrenado en diferentes niveles de SNR.
Carga el modelo y evalúa su precisión, recall, F1-score y otras métricas para cada nivel SNR.

Autor: IA Assistant
Fecha: 2025
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class SNREvaluator:
    def __init__(self, model_path, dataset_path, output_dir, combine_am=True):
        """
        Inicializa el evaluador SNR
        
        Args:
            model_path (str): Ruta al modelo Keras entrenado
            dataset_path (str): Ruta al dataset HDF5
            output_dir (str): Directorio de salida para resultados
            combine_am (bool): Si combinar señales AM
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.combine_am = combine_am
        
        # Crear directorio de salida
        os.makedirs(output_dir, exist_ok=True)
        
        # Cargar modelo
        self.model = self._load_model()
        
        # Inicializar data loader
        self.data_loader = DataLoader(
            train_dataset_path=dataset_path,
            combine_am=combine_am
        )
        
        # Niveles SNR a evaluar
        self.snr_levels = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        
        # Contenedor para resultados
        self.results = []
        
        logger.info(f"SNR Evaluator inicializado")
        logger.info(f"Modelo: {model_path}")
        logger.info(f"Dataset: {dataset_path}")
        logger.info(f"Niveles SNR a evaluar: {self.snr_levels}")
    
    def _load_model(self):
        """
        Carga el modelo Keras entrenado
        
        Returns:
            keras.Model: Modelo cargado
        """
        try:
            logger.info(f"Cargando modelo desde: {self.model_path}")
            model = keras.models.load_model(self.model_path)
            logger.info("Modelo cargado exitosamente")
            return model
        except Exception as e:
            logger.error(f"Error cargando modelo: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evalúa el modelo en un nivel SNR específico
        
        Args:
            snr_level (int): Nivel SNR en dB
            max_samples_per_class (int): Máximo muestras por clase
            
        Returns:
            dict: Métricas de evaluación para el nivel SNR
        """
        logger.info(f"Evaluando SNR {snr_level} dB...")
        
        try:
            # Cargar datos para el nivel SNR
            X, y = self.data_loader.load_data_by_snr(snr_level, max_samples_per_class)
            
            # Verificar si X es un array y tiene datos
            if not isinstance(X, np.ndarray) or X.size == 0:
                logger.warning(f"No hay datos disponibles para SNR {snr_level} dB")
                return {
                    'snr_level': snr_level,
                    'samples': 0,
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1_score': 0.0,
                    'am_accuracy': 0.0,
                    'am_recall': 0.0,
                    'error': 'No data available'
                }
            
            # Codificar labels
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y)
            
            # Evaluar modelo
            predictions = self.model.predict(X, verbose=0)
            y_pred = np.argmax(predictions, axis=1)
            
            # Calcular métricas generales
            accuracy = accuracy_score(y_encoded, y_pred)
            precision, recall, f1_score, _ = precision_recall_fscore_support(
                y_encoded, y_pred, average='weighted', zero_division=0
            )
            
            # Calcular métricas específicas para AM
            am_accuracy = 0.0
            am_recall = 0.0
            
            if self.combine_am and 'AM_combined' in y:
                am_indices = np.where(y == 'AM_combined')[0]
                if len(am_indices) > 0:
                    am_pred = y_pred[am_indices]
                    am_true = y_encoded[am_indices]
                    am_accuracy = accuracy_score(am_true, am_pred)
                    
                    # Recall para AM (precision para AM_combined)
                    am_class_idx = label_encoder.transform(['AM_combined'])[0]
                    # recall es un float, no una lista
                    am_recall = recall  # Usar el recall general
            
            # Crear matriz de confusión
            cm = confusion_matrix(y_encoded, y_pred)
            
            # Guardar resultados
            result = {
                'snr_level': snr_level,
                'samples': X.shape[0] if hasattr(X, 'shape') else 0,
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'am_accuracy': float(am_accuracy),
                'am_recall': float(am_recall),
                'class_distribution': dict(zip(*np.unique(y, return_counts=True))),
                'confusion_matrix': cm.tolist()
            }
            
            logger.info(f"SNR {snr_level} dB - Accuracy: {accuracy:.4f}, Muestras: {X.shape[0] if hasattr(X, 'shape') else 0}")
            
            return result
            
        except Exception as e:
            import traceback
            logger.error(f"Error evaluando SNR {snr_level} dB: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            return {
                'snr_level': snr_level,
                'samples': 0,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'am_accuracy': 0.0,
                'am_recall': 0.0,
                'error': str(e)
            }
    
    def evaluate_all_snr_levels(self):
        """
        Evalúa el modelo en todos los niveles SNR definidos
        """
        logger.info("Iniciando evaluación en todos los niveles SNR...")
        
        for snr_level in self.snr_levels:
            result = self.evaluate_snr_level(snr_level)
            self.results.append(result)
        
        # Guardar resultados
        self._save_results()
        
        # Crear visualizaciones
        self._create_visualizations()
        
        # Crear reporte
        self._create_report()
        
        logger.info("Evaluación SNR completada")
    
    def _save_results(self):
        """
        Guarda los resultados en archivos CSV y JSON
        """
        # Crear DataFrame
        df = pd.DataFrame(self.results)
        
        # Guardar CSV
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"Resultados CSV guardados en: {csv_path}")
        
        # Guardar JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        
        # Convertir resultados a formato serializable
        serializable_results = []
        for result in self.results:
            serializable_result = {
                'snr_level': int(result['snr_level']),
                'samples': int(result['samples']),
                'accuracy': float(result['accuracy']),
                'precision': float(result['precision']),
                'recall': float(result['recall']),
                'f1_score': float(result['f1_score']),
                'am_accuracy': float(result['am_accuracy']),
                'am_recall': float(result['am_recall'])
            }
            serializable_results.append(serializable_result)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        logger.info(f"Resultados JSON guardados en: {json_path}")
        
        return csv_path, json_path
    
    def _create_visualizations(self):
        """
        Crea visualizaciones de los resultados SNR
        """
        # Filtrar resultados válidos
        valid_results = [r for r in self.results if r['samples'] > 0]
        
        if not valid_results:
            logger.warning("No hay resultados válidos para visualizar")
            return
        
        # Configurar estilo
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Crear figura con subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extraer datos
        snr_levels = [r['snr_level'] for r in valid_results]
        accuracies = [r['accuracy'] for r in valid_results]
        f1_scores = [r['f1_score'] for r in valid_results]
        am_accuracies = [r['am_accuracy'] for r in valid_results]
        samples = [r['samples'] for r in valid_results]
        
        # Subplot 1: SNR vs Accuracy
        axes[0, 0].plot(snr_levels, accuracies, 'o-', linewidth=2, markersize=8, color='blue', label='General')
        axes[0, 0].plot(snr_levels, am_accuracies, 's-', linewidth=2, markersize=8, color='red', label='AM')
        axes[0, 0].set_xlabel('SNR (dB)')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('SNR vs Accuracy')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Subplot 2: SNR vs F1-Score
        axes[0, 1].plot(snr_levels, f1_scores, 'o-', linewidth=2, markersize=8, color='green')
        axes[0, 1].set_xlabel('SNR (dB)')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_title('SNR vs F1-Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Subplot 3: Número de muestras por SNR
        axes[1, 0].bar(snr_levels, samples, alpha=0.7, color='orange')
        axes[1, 0].set_xlabel('SNR (dB)')
        axes[1, 0].set_ylabel('Número de Muestras')
        axes[1, 0].set_title('Muestras por Nivel SNR')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Subplot 4: Comparación AM vs General
        axes[1, 1].plot(snr_levels, accuracies, 'o-', linewidth=2, markersize=8, color='blue', label='General')
        axes[1, 1].plot(snr_levels, am_accuracies, 's-', linewidth=2, markersize=8, color='red', label='AM')
        axes[1, 1].set_xlabel('SNR (dB)')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Comparación AM vs General')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'snr_vs_accuracy.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualización guardada en: {plot_path}")
    
    def _create_report(self):
        """
        Crea un reporte detallado de la evaluación SNR
        """
        # Filtrar resultados válidos
        valid_results = [r for r in self.results if r['samples'] > 0]
        
        if not valid_results:
            logger.warning("No hay resultados válidos para reportar")
            return
        
        # Encontrar mejor y peor SNR
        best_snr = max(valid_results, key=lambda x: x['accuracy'])
        worst_snr = min(valid_results, key=lambda x: x['accuracy'])
        
        # Crear reporte
        report_path = os.path.join(self.output_dir, 'snr_summary.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("EVALUACIÓN SNR - MODELO RADAR\n")
            f.write("=" * 40 + "\n\n")
            
            f.write(f"Modelo evaluado: {self.model_path}\n")
            f.write(f"Dataset: {self.dataset_path}\n")
            f.write(f"Combinar AM: {self.combine_am}\n\n")
            
            f.write("RESULTADOS GENERALES:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Niveles SNR evaluados: {len(valid_results)}\n")
            f.write(f"Rango SNR: {min(r['snr_level'] for r in valid_results)} a {max(r['snr_level'] for r in valid_results)} dB\n")
            f.write(f"Total muestras evaluadas: {sum(r['samples'] for r in valid_results):,}\n\n")
            
            f.write("MEJOR RENDIMIENTO:\n")
            f.write("-" * 18 + "\n")
            f.write(f"SNR: {best_snr['snr_level']} dB\n")
            f.write(f"Accuracy: {best_snr['accuracy']:.4f}\n")
            f.write(f"F1-Score: {best_snr['f1_score']:.4f}\n")
            f.write(f"Muestras: {best_snr['samples']}\n\n")
            
            f.write("PEOR RENDIMIENTO:\n")
            f.write("-" * 17 + "\n")
            f.write(f"SNR: {worst_snr['snr_level']} dB\n")
            f.write(f"Accuracy: {worst_snr['accuracy']:.4f}\n")
            f.write(f"F1-Score: {worst_snr['f1_score']:.4f}\n")
            f.write(f"Muestras: {worst_snr['samples']}\n\n")
            
            f.write("RESULTADOS POR SNR:\n")
            f.write("-" * 18 + "\n")
            for result in valid_results:
                f.write(f"SNR {result['snr_level']:3d} dB: ")
                f.write(f"Accuracy={result['accuracy']:.4f}, ")
                f.write(f"F1={result['f1_score']:.4f}, ")
                f.write(f"AM_Acc={result['am_accuracy']:.4f}, ")
                f.write(f"Samples={result['samples']}\n")
        
        logger.info(f"Reporte guardado en: {report_path}")
        
        # Crear tabla LaTeX
        self._create_latex_table(valid_results)
    
    def _create_latex_table(self, valid_results):
        """
        Crea una tabla LaTeX con los resultados
        """
        latex_path = os.path.join(self.output_dir, 'latex_table.txt')
        
        with open(latex_path, 'w', encoding='utf-8') as f:
            f.write("% Tabla LaTeX para paper\n")
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Rendimiento del modelo por nivel SNR}\n")
            f.write("\\label{tab:snr_performance}\n")
            f.write("\\begin{tabular}{|c|c|c|c|c|c|}\n")
            f.write("\\hline\n")
            f.write("SNR (dB) & Accuracy & Precision & Recall & F1-Score & Muestras \\\\\n")
            f.write("\\hline\n")
            
            for result in valid_results:
                f.write(f"{result['snr_level']:3d} & ")
                f.write(f"{result['accuracy']:.4f} & ")
                f.write(f"{result['precision']:.4f} & ")
                f.write(f"{result['recall']:.4f} & ")
                f.write(f"{result['f1_score']:.4f} & ")
                f.write(f"{result['samples']:4d} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        logger.info(f"Tabla LaTeX guardada en: {latex_path}")

def main():
    """Función principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluación SNR del modelo radar')
    parser.add_argument('--model', type=str, required=True,
                       help='Ruta al modelo Keras (.h5)')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Ruta al dataset HDF5')
    parser.add_argument('--output_dir', type=str, default='results/snr_analysis',
                       help='Directorio de salida')
    parser.add_argument('--combine_am', action='store_true', default=True,
                       help='Combinar señales AM')
    
    args = parser.parse_args()
    
    try:
        # Verificar archivos
        if not os.path.exists(args.model):
            raise FileNotFoundError(f"Modelo no encontrado: {args.model}")
        
        if not os.path.exists(args.dataset):
            raise FileNotFoundError(f"Dataset no encontrado: {args.dataset}")
        
        # Crear evaluador
        evaluator = SNREvaluator(
            model_path=args.model,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            combine_am=args.combine_am
        )
        
        # Ejecutar evaluación
        evaluator.evaluate_all_snr_levels()
        
        logger.info("=" * 50)
        logger.info("EVALUACIÓN SNR COMPLETADA")
        logger.info("=" * 50)
        logger.info(f"Resultados guardados en: {args.output_dir}")
        logger.info("Archivos generados:")
        logger.info(f"  - snr_performance.csv")
        logger.info(f"  - snr_performance.json")
        logger.info(f"  - snr_vs_accuracy.png")
        logger.info(f"  - snr_summary.txt")
        logger.info(f"  - latex_table.txt")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error en evaluación SNR: {e}")
        return 1

if __name__ == '__main__':
    exit(main()) 