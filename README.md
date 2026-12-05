<div align="center">

# 💊 Hair Loss Prediction Pipeline

**Pipeline de machine learning para prever a severidade da queda de cabelo e apontar os fatores que mais pesam nela**

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
<img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
<img src="https://img.shields.io/badge/Joblib-555555?style=for-the-badge" alt="Joblib" />

</div>

---

## ⚡ Visão rápida

```mermaid
flowchart LR
    A[hair_loss.csv] --> B[Pré-processamento<br/>StandardScaler + OneHotEncoder]
    B --> C1[Logistic Regression]
    B --> C2[Random Forest]
    B --> C3[KNN]
    C1 & C2 & C3 --> D{Melhor F1 weighted}
    D --> E[best_model.joblib]
    D --> F[Importância das features]
```

- **Problema:** classificação multiclasse (6 níveis de queda de cabelo) a partir de 10 variáveis clínicas e fisiológicas.
- **Modelos:** Regressão Logística, Random Forest e KNN, comparados por F1 ponderado.
- **Explicabilidade:** ranking de importância das features para indicar os fatores mais determinantes.
- **Deploy:** pipeline completo (pré-processamento + modelo) serializado com Joblib e pronto para `predict.py`.

```bash
pip install -r requirements.txt
python src/train.py     # treina, compara e salva o melhor modelo
python src/predict.py   # usa o modelo salvo
```

---

## 📚 Documentação do projeto

**Disciplina:** Análise Preditiva  
**Avaliação:** N3  
**Repositório de Dados:** Data Lakehouse (arquivo `hair_loss.csv`)  
**Equipe:** Gustavo José Rosa e Thomas Taiga Martinez Nakagawa

---

## a) Domínio do Problema

### Contexto Empresarial

Somos uma **empresa farmacêutica** especializada em pesquisa e desenvolvimento de produtos para saúde capilar. Diante do crescente mercado de tratamentos para queda de cabelo, identificamos a necessidade de compreender cientificamente os **fatores causais** que levam à alopecia, a fim de desenvolver produtos farmacêuticos direcionados e eficazes.

A queda de cabelo (alopecia) afeta milhões de pessoas mundialmente e pode ter diversas causas, incluindo fatores genéticos, nutricionais, hormonais, estresse e condições médicas subjacentes. Para nossa empresa, é crucial:

- **Identificar causas raiz**: Compreender quais fatores fisiológicos e clínicos são mais determinantes para a queda de cabelo
- **Desenvolvimento de produtos**: Criar formulações farmacêuticas que ataquem diretamente os fatores causais identificados
- **Otimização de recursos**: Direcionar investimentos em P&D para os componentes mais promissores
- **Validação científica**: Ter evidências baseadas em dados para justificar a composição dos produtos

### Objetivo do Projeto

Este projeto visa construir um **pipeline completo de dados** e um **modelo preditivo de classificação multiclass** capaz de:

1. **Prever o nível de queda de cabelo** (classificado em 6 níveis: 0 a 5) com base em variáveis clínicas, comportamentais e fisiológicas
2. **Identificar os fatores mais importantes** que causam a queda de cabelo através de análise de importância de features
3. **Fornecer insights acionáveis** para o desenvolvimento de produtos farmacêuticos direcionados

O modelo não apenas prevê, mas também **explica quais variáveis são mais críticas** para a queda de cabelo, permitindo que nossa equipe de P&D priorize os componentes ativos mais relevantes na formulação de novos produtos.

### Variáveis do Dataset

O dataset contém as seguintes features:
- `total_protein`: Nível total de proteína
- `total_keratine`: Nível total de queratina
- `hair_texture`: Textura do cabelo
- `vitamin`: Níveis de vitaminas
- `manganese`: Níveis de manganês
- `iron`: Níveis de ferro
- `calcium`: Níveis de cálcio
- `body_water_content`: Conteúdo de água corporal
- `stress_level`: Nível de estresse
- `liver_data`: Dados relacionados ao fígado

**Variável alvo**: `hair_fall` (classificação multiclass: 0, 1, 2, 3, 4, 5)

---

## b) Pipeline de Dados

O pipeline de dados implementado segue um fluxo completo desde a origem dos dados até a geração do modelo final:

### 1. **Origem dos Dados (Data Lakehouse)**

**Localização**: Arquivo CSV (`data/hair_loss.csv`)  
**Descrição**: Arquivo CSV contendo dados brutos de pacientes com informações clínicas, fisiológicas e comportamentais relacionadas à queda de cabelo.

**Implementação**: A função `load_data()` em `pipelines.py` realiza a leitura do arquivo CSV utilizando pandas, validando a presença da coluna alvo (`hair_fall`).

### 2. **Ingestão e Validação**

**Função**: `load_data(csv_path: str)`  
**Descrição**: Carrega o dataset a partir do arquivo CSV e valida a estrutura dos dados, garantindo que a coluna alvo esteja presente.

**Validações**:
- Verificação da existência do arquivo
- Validação da presença da coluna alvo `hair_fall`
- Carregamento do DataFrame com pandas

### 3. **Separação de Features e Target**

**Função**: `train_test_split_data(df: pd.DataFrame)`  
**Descrição**: Separa o dataset em variáveis independentes (features - X) e variável dependente (target - y). Divide os dados em conjuntos de treino (70%) e teste (30%) utilizando estratificação.

**Parâmetros**:
- `test_size=0.3`: 30% dos dados para teste
- `random_state=42`: Semente para reprodutibilidade
- `stratify=y`: Mantém a distribuição de classes balanceada

### 4. **Pré-processamento de Dados**

**Função**: `build_preprocessor()`  
**Descrição**: Cria um transformador composto que aplica diferentes transformações conforme o tipo de variável:

#### 4.1. **Transformação de Variáveis Numéricas**
- **Técnica**: `StandardScaler` (normalização z-score)
- **Objetivo**: Padronizar as variáveis numéricas para média 0 e desvio padrão 1
- **Fórmula**: `z = (x - μ) / σ`

#### 4.2. **Transformação de Variáveis Categóricas**
- **Técnica**: `OneHotEncoder` (codificação one-hot)
- **Objetivo**: Converter variáveis categóricas em representação binária (0/1)
- **Parâmetro**: `handle_unknown="ignore"` - ignora categorias não vistas durante o treinamento

**Implementação**: Utiliza `ColumnTransformer` do scikit-learn para aplicar transformações diferentes a diferentes tipos de colunas.

### 5. **Construção dos Pipelines de Modelagem**

**Função**: `build_pipelines(preprocessor: ColumnTransformer)`  
**Descrição**: Cria três pipelines completos, cada um combinando o pré-processamento com um algoritmo de machine learning diferente.

**Pipelines implementados**:

1. **LogisticRegression**
   - Algoritmo de classificação linear
   - Parâmetro: `max_iter=1000` para garantir convergência
   - Adequado para problemas de classificação multiclass

2. **RandomForest**
   - Ensemble de árvores de decisão
   - Parâmetros: `n_estimators=300`, `random_state=42`
   - Robusto a overfitting e capaz de capturar relações não-lineares

3. **KNN (K-Nearest Neighbors)**
   - Classificador baseado em instâncias
   - Parâmetro: `n_neighbors=5`
   - Classifica baseado na similaridade com exemplos de treino

### 6. **Treinamento e Avaliação**

**Script**: `train.py`  
**Descrição**: Para cada pipeline:
1. Treina o modelo com os dados de treino
2. Avalia o desempenho no conjunto de teste
3. Calcula métricas de desempenho (Accuracy, Precision, Recall, F1-Score)
4. **Identifica fatores causais**: Calcula a importância de cada feature usando Permutation Importance para determinar quais fatores são mais críticos para a queda de cabelo
5. Compara os modelos e seleciona o melhor baseado no F1-Score

**Análise de Fatores Causais**:
- Utiliza **Permutation Importance** para identificar quais variáveis têm maior impacto na queda de cabelo
- Identifica os fatores que devem ser priorizados no desenvolvimento de produtos
- Os resultados são salvos em `models/feature_importance.json` com ranking dos fatores mais importantes

### 7. **Persistência do Modelo e Análises**

**Descrição**: 
- O melhor modelo (incluindo o pré-processamento completo) é serializado usando Joblib e salvo em `models/best_model.joblib`
- As métricas de todos os modelos são salvas em `models/best_model_metrics.json`
- **A importância das features (fatores causais) é salva em `models/feature_importance.json`**, contendo:
  - Importância de features para cada modelo
  - Top 10 fatores mais importantes que causam queda de cabelo
  - Ranking completo de todas as variáveis

O Joblib oferece serialização eficiente de objetos NumPy e preserva o pipeline completo (pré-processamento + modelo).

---

## 2. Estrutura de Pastas

```text
hair_loss_project/
├── README.md
├── requirements.txt
├── data/
│   └── hair_loss.csv          # Coloque aqui o dataset bruto (NÃO versionado neste zip)
├── models/
│   ├── best_model.joblib      # Gerado após o treinamento
│   └── best_model_metrics.json
└── src/
    ├── __init__.py
    ├── pipelines.py           # Definição dos pipelines de dados + modelos
    ├── train.py               # Script principal de treinamento e avaliação
    └── predict.py             # Script de exemplo para uso do modelo em produção
```

---

## 3. Como Executar o Projeto

### 3.1. Preparar o Ambiente

1. Crie e ative um ambiente virtual:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Copie o dataset `hair_loss.csv` para a pasta `data/`.

---

## c) Treinamento e Avaliação dos Modelos

### Técnicas de Machine Learning Utilizadas

O projeto implementa **três algoritmos diferentes** de classificação:

#### 1. **Regressão Logística (Logistic Regression)**
- **Tipo**: Modelo linear probabilístico
- Apropriado para classificação multiclass, fornece probabilidades de classe, interpretável e rápido
- Usado como baseline para comparação com modelos mais complexos

#### 2. **Random Forest**
- **Tipo**: Ensemble de árvores de decisão
- Combina múltiplas árvores (300 estimadores), reduz overfitting através de bagging, captura relações não-lineares e interações entre features, robusto a outliers

#### 3. **K-Nearest Neighbors (KNN)**
- **Tipo**: Classificador baseado em instâncias
- Classifica baseado na similaridade com k vizinhos mais próximos (k=5), não assume distribuição específica dos dados, sensível à escala das features

### Métricas de Desempenho

O projeto avalia os modelos utilizando **três métricas principais** (com cálculo weighted para classificação multiclass):

#### 1. **Accuracy (Acurácia)**
- **Definição**: Proporção de predições corretas em relação ao total de predições
- **Fórmula**: `Accuracy = (TP + TN) / (TP + TN + FP + FN)`
- Métrica intuitiva e fácil de interpretar. Pode ser enganosa em datasets desbalanceados. No contexto multiclass, calcula a proporção de classes preditas corretamente.

#### 2. **Precision (Precisão) - Weighted**
- **Definição**: Proporção de predições positivas que são realmente corretas, calculada para cada classe e depois ponderada pela frequência de cada classe
- **Fórmula (weighted)**: Média ponderada da precisão de cada classe: `Precision_weighted = Σ(Precision_i × Support_i) / Total`
- Mede a confiabilidade das predições positivas, penaliza falsos positivos. A versão weighted considera o desbalanceamento de classes. Importante quando o custo de falsos positivos é alto.

#### 3. **F1-Score (F1) - Weighted**
- **Definição**: Média harmônica entre Precision e Recall, calculada para cada classe e ponderada pela frequência
- **Fórmula**: `F1 = 2 × (Precision × Recall) / (Precision + Recall)`
- Balanceia Precision e Recall em uma única métrica. Útil quando há desbalanceamento de classes. A versão weighted considera a distribuição de classes no dataset. Valores entre 0 e 1, onde 1 é o melhor desempenho. Métrica principal para seleção do melhor modelo.

Todas as métricas são calculadas com `average='weighted'` para adequar-se à classificação multiclass, considerando o desbalanceamento potencial entre as 6 classes (0-5).

### Executando o Treinamento

Execute o script de treinamento:

```bash
python src/train.py
```

O script lê o arquivo `data/hair_loss.csv`, separa features e target, monta o pipeline de pré-processamento, treina três modelos (Regressão Logística, Random Forest e KNN), calcula as métricas de desempenho, identifica fatores causais através de análise de importância de features, e salva o melhor modelo e todas as análises em arquivos JSON.

### Exemplo de Saída

```
Treinando modelos...
 - Treinando LogisticRegression...
   -> Accuracy: 0.XXXX | Precision: 0.XXXX | Recall: 0.XXXX | F1: 0.XXXX
   -> Analisando importância das features (fatores causais)...
   -> Top 3 fatores causais: stress_level (0.XXX), iron (0.XXX), vitamin (0.XXX)
 - Treinando RandomForest...
   -> Accuracy: 0.XXXX | Precision: 0.XXXX | Recall: 0.XXXX | F1: 0.XXXX
   -> Analisando importância das features (fatores causais)...
   -> Top 3 fatores causais: stress_level (0.XXX), iron (0.XXX), vitamin (0.XXX)
 - Treinando KNN...
   -> Accuracy: 0.XXXX | Precision: 0.XXXX | Recall: 0.XXXX | F1: 0.XXXX
   -> Analisando importância das features (fatores causais)...
   -> Top 3 fatores causais: stress_level (0.XXX), iron (0.XXX), vitamin (0.XXX)

============================================================
Treinamento finalizado!
============================================================
Melhor modelo: RandomForest (F1 = 0.XXXX)

Modelo salvo em: models/best_model.joblib
Métricas salvas em: models/best_model_metrics.json
Importância de features salva em: models/feature_importance.json

============================================================
FATORES CAUSAIS IDENTIFICADOS (Top 10)
============================================================
Estes são os fatores mais importantes que causam queda de cabelo:
(Valores mais altos = maior impacto na queda de cabelo)

 1. stress_level              : 0.XXXX
 2. iron                      : 0.XXXX
 3. vitamin                   : 0.XXXX
 4. total_keratine            : 0.XXXX
 5. manganese                 : 0.XXXX
...
============================================================
```

---

## d) Deploy do Modelo

### Serialização com Joblib

O deploy do modelo é realizado através da **serialização com Joblib**, uma biblioteca Python otimizada para serialização de objetos NumPy e scikit-learn.

Joblib é otimizado para arrays NumPy, sendo mais rápido que pickle para objetos científicos. Serializa todo o pipeline (pré-processamento + modelo) em um único arquivo e mantém compatibilidade entre versões do scikit-learn.

#### Implementação do Deploy

**Salvamento do Modelo** (`train.py`):
```python
import joblib
# Salva o pipeline completo (pré-processador + modelo)
joblib.dump(best_model, "models/best_model.joblib")
```

**Carregamento do Modelo** (`predict.py`):
```python
import joblib
# Carrega o pipeline completo
model = joblib.load("models/best_model.joblib")
# O modelo já inclui o pré-processamento, pronto para uso
```

### Estrutura do Modelo Serializado

O arquivo `best_model.joblib` contém:
- **Pré-processador**: ColumnTransformer com StandardScaler e OneHotEncoder
- **Modelo treinado**: O melhor algoritmo (LogisticRegression, RandomForest ou KNN)
- **Parâmetros**: Todas as configurações e pesos aprendidos durante o treinamento

### Uso em Produção

Após o treinamento, você pode testar o deploy do modelo executando:

```bash
python src/predict.py
```

O script `predict.py` demonstra o uso do modelo em produção. Carrega o modelo e os fatores causais, prepara a entrada, faz a predição e exibe os fatores mais importantes.

### Exemplo de Uso

```python
from predict import load_model, load_feature_importance
import pandas as pd

# Carregar modelo e fatores causais
model = load_model()
feature_importance = load_feature_importance()

# Dados de entrada (novo paciente)
new_patient = {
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

# Fazer predição
df_input = pd.DataFrame([new_patient])
prediction = model.predict(df_input)[0]  # Classe predita (0-5)
probabilities = model.predict_proba(df_input)[0]  # Probabilidades por classe

# Obter fatores causais mais importantes
top_factors = feature_importance["top_factors_causing_hair_loss"][:5]
print("Fatores mais importantes para este paciente:")
for factor, importance in top_factors:
    print(f"  {factor}: {importance:.4f} (valor do paciente: {new_patient[factor]})")
```

### Exemplo de Saída do Predict

```
============================================================
ANÁLISE DE QUEDA DE CABELO - EMPRESA FARMACÊUTICA
============================================================

Dados do Paciente:
   total_protein  total_keratine  hair_texture  vitamin  manganese  iron  calcium  body_water_content  stress_level  liver_data
0            312             100            14      249         87    55      333                  44           41         368

------------------------------------------------------------
PREVISÃO: Nível de queda de cabelo = 4
(0 = sem queda, 5 = queda severa)

Probabilidades por nível:
  Nível 0: 0.XXXX (XX.XX%)
  Nível 1: 0.XXXX (XX.XX%)
  ...

============================================================
FATORES CAUSAIS IDENTIFICADOS
============================================================
Estes são os fatores mais importantes que causam queda de cabelo:
(Baseado na análise do melhor modelo)

1. stress_level              | Importância: 0.XXXX | Valor do paciente: 41
2. iron                      | Importância: 0.XXXX | Valor do paciente: 55
3. vitamin                   | Importância: 0.XXXX | Valor do paciente: 249
4. total_keratine            | Importância: 0.XXXX | Valor do paciente: 100
5. manganese                 | Importância: 0.XXXX | Valor do paciente: 87

------------------------------------------------------------
RECOMENDAÇÃO PARA DESENVOLVIMENTO DE PRODUTO:
------------------------------------------------------------
Priorizar componentes ativos que ataquem os fatores mais importantes:
  • stress_level, iron, vitamin

============================================================
```

O modelo serializado pode ser integrado em API REST (Flask ou FastAPI), interfaces web (Streamlit ou Gradio), processamento em lote, sistemas de produção ou aplicações mobile.

Vantagens do deploy com Joblib: um único arquivo contém tudo necessário, garante reprodutibilidade do pré-processamento e pode ser usado em diferentes ambientes.

---

## 6. Resumo dos Requisitos Atendidos

### a) Domínio do Problema (1,0)
- Contexto da queda de cabelo
- Relevância clínica e aplicações práticas
- Descrição das variáveis do dataset
- Objetivo do projeto

### b) Pipeline de Dados (2,0)
- Explicação de cada elemento do pipeline:
  1. Origem dos dados (Data Lakehouse)
  2. Ingestão e validação
  3. Separação de features e target
  4. Pré-processamento (StandardScaler e OneHotEncoder)
  5. Construção dos pipelines de modelagem
  6. Treinamento e avaliação
  7. Persistência do modelo

### c) Treinamento e Avaliação (5,0)
- Três técnicas diferentes:
  - Regressão Logística
  - Random Forest
  - KNN
- Três métricas de desempenho:
  - Accuracy (Acurácia)
  - Precision - Weighted (Precisão ponderada)
  - F1-Score - Weighted (F1 ponderado)
- Características das métricas documentadas com fórmulas e explicações

### d) Deploy do Modelo (2,0)
- Implementação completa com Joblib
- Explicação das vantagens do Joblib
- Exemplo prático de uso em produção
- Documentação de integrações possíveis

---

## 7. Observações para Apresentação

Na apresentação da avaliação N3, a equipe pode destacar:

- O **domínio do problema** (queda de cabelo e relevância clínica) - Seção a)
- O **pipeline de dados** completo com explicação de cada elemento - Seção b)
- As **três técnicas utilizadas** (Regressão Logística, Random Forest, KNN) - Seção c)
- As **três métricas de desempenho** escolhidas (Accuracy, Precision, F1-Score) com suas características - Seção c)
- O **deploy com Joblib** (`best_model.joblib`) e como ele seria utilizado em produção - Seção d)

---

## 8. Como Inspecionar o Arquivo Joblib

O arquivo `best_model.joblib` é um arquivo binário serializado que contém o modelo completo. Para inspecionar seu conteúdo, você pode usar o script fornecido ou carregar diretamente em Python.

### Opção 1: Usar o Script de Inspeção

Execute o script de inspeção que mostra detalhes completos do modelo:

```bash
python src/inspect_model.py
```

Este script mostra a estrutura do pipeline, parâmetros do modelo, métricas de desempenho, fatores causais identificados e informações técnicas do arquivo.

### Opção 2: Carregar e Inspecionar Manualmente em Python

```python
import joblib
import os

# Caminho do modelo
MODEL_PATH = "models/best_model.joblib"

# Carregar o modelo
model = joblib.load(MODEL_PATH)

# Verificar tipo
print(f"Tipo: {type(model)}")

# Se for um Pipeline, ver etapas
if hasattr(model, 'named_steps'):
    print("\nEtapas do Pipeline:")
    for step_name, step_obj in model.named_steps.items():
        print(f"  - {step_name}: {type(step_obj).__name__}")

# Ver parâmetros do modelo
if hasattr(model, 'named_steps') and 'model' in model.named_steps:
    model_obj = model.named_steps['model']
    print(f"\nParâmetros do modelo:")
    print(model_obj.get_params())
```

### Opção 3: Usar o Modelo para Fazer Predições

```python
from src.predict import load_model
import pandas as pd

# Carregar modelo
model = load_model()

# Dados de exemplo
dados = pd.DataFrame([{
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
}])

# Fazer predição
predicao = model.predict(dados)
print(f"Predição: {predicao[0]}")
```

O arquivo Joblib é binário e não pode ser aberto diretamente em editores de texto. Ele deve ser carregado usando a biblioteca `joblib` em Python. O arquivo contém tudo necessário (pré-processamento + modelo) em um único arquivo, facilitando o deploy.
