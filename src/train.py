
import os
import json
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance
import joblib

from pipelines import load_data, train_test_split_data, build_preprocessor, build_pipelines

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "hair_loss.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def evaluate_model(name: str, model, X_test, y_test) -> Dict[str, float]:
    """Calcula métricas de desempenho para um modelo treinado."""
    y_pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
        "recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
        "f1": f1_score(y_test, y_pred, average='weighted', zero_division=0),
    }


def extract_feature_importance(model, model_name: str, X_test, y_test, feature_names: List[str]) -> Dict[str, float]:
    """Extrai a importância das features para identificar fatores causais da queda de cabelo.
    
    Retorna um dicionário com as features ordenadas por importância.
    """
    importance_dict = {}
    
    if model_name == "RandomForest" and hasattr(model.named_steps['model'], 'feature_importances_'):
        importances = model.named_steps['model'].feature_importances_
        perm_importance = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        importances = perm_importance.importances_mean

    elif model_name == "LogisticRegression" and hasattr(model.named_steps['model'], 'coef_'):
        coef = model.named_steps['model'].coef_
        importances = np.abs(coef).mean(axis=0)
    
    else:
        perm_importance = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        importances = perm_importance.importances_mean
    
    # Normalizar importâncias para 0-1
    if len(importances) > 0:
        importances = np.abs(importances)
        importances = (importances - importances.min()) / (importances.max() - importances.min() + 1e-10)
        
        for i, feature_name in enumerate(feature_names):
            if i < len(importances):
                importance_dict[feature_name] = float(importances[i])
    
    sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    
    return sorted_importance


def get_feature_importance_permutation(model, X_test, y_test, feature_names: List[str]) -> Dict[str, float]:
    """Calcula importância de features usando permutation importance (método universal).
    
    Aplica permutation importance nas features originais para identificar fatores causais.
    """
    perm_importance = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    
    importances = perm_importance.importances_mean
    importances = np.abs(importances)
    
    if importances.max() > 0:
        importances = (importances - importances.min()) / (importances.max() - importances.min() + 1e-10)

    importance_dict = {}
    
    num_features = len(feature_names)
    
    if len(importances) >= num_features:
        for i, feature_name in enumerate(feature_names):
            if i < len(importances):
                importance_dict[feature_name] = float(importances[i])
    else:
        avg_importance = float(importances.mean()) if len(importances) > 0 else 0.0
        for feature_name in feature_names:
            importance_dict[feature_name] = avg_importance
    
    # Ordenar por importância
    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Arquivo de dados não encontrado em '{DATA_PATH}'. "
            "Certifique-se de copiar 'hair_loss.csv' para a pasta 'data/'."
        )

    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Carregando dados...")
    df = load_data(DATA_PATH)

    print("Separando treino e teste...")
    X_train, X_test, y_train, y_test = train_test_split_data(df)
    
    # Obter nomes das features originais
    feature_names = list(X_train.columns)

    print("Construindo pré-processador e pipelines...")
    preprocessor = build_preprocessor()
    pipelines = build_pipelines(preprocessor)

    all_metrics = []
    all_feature_importances = {}
    best_model = None
    best_metrics = None
    best_model_name = None

    print("\nTreinando modelos...")
    for name, pipe in pipelines.items():
        print(f" - Treinando {name}...")
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(name, pipe, X_test, y_test)
        all_metrics.append(metrics)
        print(f"   -> Accuracy: {metrics['accuracy']:.4f} | "
              f"Precision: {metrics['precision']:.4f} | "
              f"Recall: {metrics['recall']:.4f} | "
              f"F1: {metrics['f1']:.4f}")

        print(f"   -> Analisando importância das features (fatores causais)...")
        feature_importance = get_feature_importance_permutation(pipe, X_test, y_test, feature_names)
        all_feature_importances[name] = feature_importance
        
        top_factors = list(feature_importance.items())[:3]
        print(f"   -> Top 3 fatores causais: {', '.join([f'{f[0]} ({f[1]:.3f})' for f in top_factors])}")

        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_model = pipe
            best_metrics = metrics
            best_model_name = name

    metrics_path = os.path.join(MODELS_DIR, "best_model_metrics.json")
    feature_importance_path = os.path.join(MODELS_DIR, "feature_importance.json")
    
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "all_models": all_metrics,
            "best_model": best_metrics
        }, f, indent=4)
    
    with open(feature_importance_path, "w", encoding="utf-8") as f:
        json.dump({
            "all_models_importance": all_feature_importances,
            "best_model_importance": all_feature_importances.get(best_model_name, {}),
            "top_factors_causing_hair_loss": list(all_feature_importances.get(best_model_name, {}).items())[:10]
        }, f, indent=4)

    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(best_model, model_path)

    print("\n" + "="*60)
    print("Treinamento finalizado!")
    print("="*60)
    print(f"Melhor modelo: {best_metrics['model']} (F1 = {best_metrics['f1']:.4f})")
    print(f"\nModelo salvo em: {model_path}")
    print(f"Métricas salvas em: {metrics_path}")
    print(f"Importância de features salva em: {feature_importance_path}")
    
    if best_model_name and best_model_name in all_feature_importances:
        print("\n" + "="*60)
        print("FATORES CAUSAIS IDENTIFICADOS (Top 10)")
        print("="*60)
        print("Estes são os fatores mais importantes que causam queda de cabelo:")
        print("(Valores mais altos = maior impacto na queda de cabelo)\n")
        top_factors = list(all_feature_importances[best_model_name].items())[:10]
        for i, (factor, importance) in enumerate(top_factors, 1):
            print(f"{i:2d}. {factor:25s} : {importance:.4f}")
        print("\n" + "="*60)


if __name__ == '__main__':
    main()
