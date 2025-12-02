
import os
import joblib
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
FEATURE_IMPORTANCE_PATH = os.path.join(BASE_DIR, "models", "feature_importance.json")
METRICS_PATH = os.path.join(BASE_DIR, "models", "best_model_metrics.json")


def inspect_joblib_model():
    """Inspeciona o conteúdo do arquivo Joblib do modelo."""
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Arquivo não encontrado: {MODEL_PATH}")
        print("   Execute 'python src/train.py' primeiro para gerar o modelo.")
        return
    
    print("="*70)
    print("INSPEÇÃO DO MODELO JOBLIB")
    print("="*70)
    print(f"\n📁 Arquivo: {MODEL_PATH}")
    print(f"📊 Tamanho: {os.path.getsize(MODEL_PATH) / (1024*1024):.2f} MB\n")
    
    print("🔄 Carregando modelo...")
    model = joblib.load(MODEL_PATH)
    
    print("\n" + "="*70)
    print("ESTRUTURA DO PIPELINE")
    print("="*70)
    
    if hasattr(model, 'named_steps'):
        print("\n✅ É um Pipeline do scikit-learn")
        print(f"\n📋 Etapas do Pipeline ({len(model.named_steps)} etapas):")
        for i, (step_name, step_obj) in enumerate(model.named_steps.items(), 1):
            print(f"   {i}. {step_name}: {type(step_obj).__name__}")
            
            if step_name == 'preprocessor' and hasattr(step_obj, 'transformers'):
                print(f"      └─ Transformadores:")
                for trans_name, trans_obj, _ in step_obj.transformers:
                    print(f"         • {trans_name}: {type(trans_obj).__name__}")
            
            if step_name == 'model':
                print(f"      └─ Tipo: {type(step_obj).__name__}")
                if hasattr(step_obj, 'n_estimators'):
                    print(f"      └─ Número de estimadores: {step_obj.n_estimators}")
                if hasattr(step_obj, 'max_iter'):
                    print(f"      └─ Máximo de iterações: {step_obj.max_iter}")
                if hasattr(step_obj, 'n_neighbors'):
                    print(f"      └─ Número de vizinhos: {step_obj.n_neighbors}")
    else:
        print(f"\n⚠️  Tipo: {type(model).__name__}")
        print("   (Não é um Pipeline, mas pode ser um modelo direto)")
    
    print("\n" + "="*70)
    print("PARÂMETROS DO MODELO")
    print("="*70)
    
    if hasattr(model, 'named_steps') and 'model' in model.named_steps:
        model_obj = model.named_steps['model']
        if hasattr(model_obj, 'get_params'):
            params = model_obj.get_params()
            print("\n📝 Parâmetros principais:")
            for key, value in list(params.items())[:10]:
                print(f"   • {key}: {value}")
            if len(params) > 10:
                print(f"   ... e mais {len(params) - 10} parâmetros")
    
    print("\n" + "="*70)
    print("INFORMAÇÕES ADICIONAIS")
    print("="*70)
    
    if os.path.exists(METRICS_PATH):
        print("\n📊 Métricas do modelo:")
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
            best = metrics.get('best_model', {})
            print(f"   • Modelo: {best.get('model', 'N/A')}")
            print(f"   • Accuracy: {best.get('accuracy', 0):.4f}")
            print(f"   • Precision: {best.get('precision', 0):.4f}")
            print(f"   • Recall: {best.get('recall', 0):.4f}")
            print(f"   • F1-Score: {best.get('f1', 0):.4f}")
    
    if os.path.exists(FEATURE_IMPORTANCE_PATH):
        print("\n🔍 Fatores causais identificados (Top 5):")
        with open(FEATURE_IMPORTANCE_PATH, 'r', encoding='utf-8') as f:
            importance = json.load(f)
            top_factors = importance.get('top_factors_causing_hair_loss', [])[:5]
            for i, (factor, imp_value) in enumerate(top_factors, 1):
                print(f"   {i}. {factor}: {imp_value:.4f}")
    
    print("\n" + "="*70)
    print("✅ Inspeção concluída!")
    print("="*70)

if __name__ == "__main__":
    inspect_joblib_model()

