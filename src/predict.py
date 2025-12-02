
import os
import json
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
FEATURE_IMPORTANCE_PATH = os.path.join(BASE_DIR, "models", "feature_importance.json")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Modelo não encontrado em '{MODEL_PATH}'. "
            "Treine o modelo executando 'python src/train.py' antes de prever."
        )
    return joblib.load(MODEL_PATH)


def load_feature_importance():
    """Carrega a importância das features (fatores causais identificados)."""
    if not os.path.exists(FEATURE_IMPORTANCE_PATH):
        return None
    with open(FEATURE_IMPORTANCE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    model = load_model()
    feature_importance_data = load_feature_importance()

    example_input = {
        "total_protein": 312,
        "total_keratine": 100,
        "hair_texture": 14,
        "vitamin": 249,
        "manganese": 87,
        "iron": 55,
        "calcium": 333,
        "body_water_content": 44,
        "stress_level": 41,
        "liver_data": 368,
    }

    if not example_input:
        print("Nenhum exemplo definido em 'example_input'.\n"
              "Abra 'src/predict.py' e preencha o dicionário com as colunas do seu dataset.")
        return

    df_input = pd.DataFrame([example_input])
    prediction = model.predict(df_input)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(df_input)[0]

    print("="*60)
    print("ANÁLISE DE QUEDA DE CABELO - EMPRESA FARMACÊUTICA")
    print("="*60)
    print("\nDados do Paciente:")
    print(df_input.to_string(index=False))
    
    print("\n" + "-"*60)
    print(f"PREVISÃO: Nível de queda de cabelo = {prediction}")
    print(f"(0 = sem queda, 5 = queda severa)")
    
    if proba is not None:
        print("\nProbabilidades por nível:")
        for i, prob in enumerate(proba):
            print(f"  Nível {i}: {prob:.4f} ({prob*100:.2f}%)")
    
    if feature_importance_data:
        print("\n" + "="*60)
        print("FATORES CAUSAIS IDENTIFICADOS")
        print("="*60)
        print("Estes são os fatores mais importantes que causam queda de cabelo:")
        print("(Baseado na análise do melhor modelo)\n")
        
        top_factors = feature_importance_data.get("top_factors_causing_hair_loss", [])
        if top_factors:
            for i, (factor, importance) in enumerate(top_factors[:5], 1):
                patient_value = example_input.get(factor, "N/A")
                print(f"{i}. {factor:25s} | Importância: {importance:.4f} | Valor do paciente: {patient_value}")
        
        print("\n" + "-"*60)
        print("RECOMENDAÇÃO PARA DESENVOLVIMENTO DE PRODUTO:")
        print("-"*60)
        print("Priorizar componentes ativos que ataquem os fatores mais importantes:")
        top_3 = [f[0] for f in top_factors[:3]]
        print(f"  • {', '.join(top_3)}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
