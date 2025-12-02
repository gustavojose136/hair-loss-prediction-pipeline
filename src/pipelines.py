
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

TARGET_COLUMN = "hair_fall"


def load_data(csv_path: str) -> pd.DataFrame:
    """Carrega o dataset a partir de um arquivo CSV."""
    df = pd.read_csv(csv_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Coluna alvo '{TARGET_COLUMN}' não encontrada no dataset.")
    return df


def train_test_split_data(df: pd.DataFrame, test_size: float = 0.3, random_state: int = 42):
    """Separa o dataset em treino e teste."""
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_preprocessor() -> ColumnTransformer:
    """Cria o pré-processador para features numéricas e categóricas.

    - Numéricas: StandardScaler
    - Categóricas: OneHotEncoder
    """
    numeric_features = make_column_selector(dtype_include=["int64", "float64"])
    categorical_features = make_column_selector(dtype_include=["object", "bool", "category"])

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def build_pipelines(preprocessor: ColumnTransformer):
    """Cria três pipelines completos (pré-processamento + modelo)."""
    pipelines = {
        "LogisticRegression": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "RandomForest": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(n_estimators=300, random_state=42))
        ]),
        "KNN": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
    }
    return pipelines
