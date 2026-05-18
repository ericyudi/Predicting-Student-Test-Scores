# 📊 XGBRegressor — Simple EDA & Prediction

> Notebook desenvolvido para a competição [Kaggle Playground Series S6E1](https://www.kaggle.com/competitions/playground-series-s6e1), com foco em análise exploratória de dados (EDA) e predição de notas de exames utilizando XGBoost.

---

## 🎯 Objetivo

Prever a nota final de exame (`exam_score`) de estudantes com base em variáveis comportamentais e acadêmicas, utilizando o modelo **XGBRegressor**.

---

## 📁 Estrutura dos Dados

| Arquivo | Shape | Descrição |
|---|---|---|
| `train.csv` | 630.000 × 13 | Dados de treino com a variável alvo |
| `test.csv` | 270.000 × 12 | Dados de teste sem a variável alvo |
| `sample_submission.csv` | — | Formato esperado para submissão |

### Variáveis do Dataset

| Coluna | Tipo | Descrição |
|---|---|---|
| `id` | int | Identificador único |
| `age` | int | Idade do estudante |
| `gender` | object | Gênero |
| `course` | object | Curso matriculado |
| `study_hours` | float | Horas de estudo por dia |
| `class_attendance` | float | Frequência às aulas (%) |
| `internet_access` | object | Acesso à internet (Sim/Não) |
| `sleep_hours` | float | Horas de sono por dia |
| `sleep_quality` | object | Qualidade do sono |
| `study_method` | object | Método de estudo preferido |
| `facility_rating` | object | Avaliação das instalações |
| `exam_difficulty` | object | Dificuldade percebida do exame |
| `exam_score` | float | **Variável alvo** — nota do exame |

---

## 🔄 Passo a Passo

### 1. Importação das Bibliotecas

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
```

As principais bibliotecas utilizadas são `pandas` e `numpy` para manipulação de dados, `matplotlib` e `seaborn` para visualizações, e `scikit-learn` para pré-processamento.

---

### 2. Carregamento dos Dados

```python
df_train = pd.read_csv('/kaggle/input/.../train.csv')
df_test  = pd.read_csv('/kaggle/input/.../test.csv')
```

Leitura dos arquivos CSV de treino e teste diretamente do diretório da competição no Kaggle.

---

### 3. Análise Exploratória de Dados (EDA)

#### 3.1 Informações Gerais

```python
df_train.info()
df_train.describe()
```

Verificação dos tipos de dados, contagem de registros e estatísticas descritivas (média, desvio padrão, mín/máx).

#### 3.2 Checagem de Valores Nulos

```python
print("Nulls values in train csv:")
print(df_train.isnull().sum())
```

O dataset não apresentou valores nulos — nenhum tratamento de missing values foi necessário.

#### 3.3 Separação de Colunas por Tipo

As colunas foram separadas em **categóricas** (`cat_cols`) e **numéricas** (`num_cols`) para facilitar a análise e o pré-processamento.

#### 3.4 Distribuição da Variável Alvo

```python
sns.histplot(df_train['exam_score'], kde=True)
```

Visualização da distribuição das notas de exame para entender o comportamento da variável alvo.

#### 3.5 Análise das Variáveis Numéricas

```python
sns.histplot(data=df_train, x=col, kde=True)
```

Histogramas com curva KDE gerados para cada variável numérica (`age`, `study_hours`, `class_attendance`, `sleep_hours`).

#### 3.6 Correlação entre Variáveis Numéricas

```python
sns.heatmap(df_train[num_cols + ['exam_score']].corr(), annot=True, cmap='coolwarm')
```

Mapa de calor para identificar correlações lineares entre as variáveis numéricas e a variável alvo.

#### 3.7 Distribuição das Variáveis Categóricas

```python
sns.countplot(data=df_train, x=col)
```

Gráficos de contagem para cada variável categórica, revelando a frequência de cada categoria.

#### 3.8 Impacto das Variáveis Categóricas na Nota

```python
sns.boxplot(data=df_train, x=col, y='exam_score')
```

Boxplots comparando a distribuição da nota do exame para cada categoria das variáveis categóricas.

---

### 4. Pré-processamento

#### 4.1 Label Encoding

```python
le = LabelEncoder()
for col in cat_cols:
    df_train[col] = le.fit_transform(df_train[col])
    df_test[col]  = le.transform(df_test[col])
```

Variáveis categóricas convertidas para valores numéricos inteiros usando `LabelEncoder`.

> ⚠️ O encoder foi ajustado (`fit`) apenas no treino e aplicado (`transform`) no teste para evitar data leakage.

#### 4.2 Normalização das Variáveis Numéricas

```python
scaler = StandardScaler()
df_train[num_cols] = scaler.fit_transform(df_train[num_cols])
df_test[num_cols]  = scaler.transform(df_test[num_cols])
```

Padronização das variáveis numéricas com `StandardScaler` (média 0, desvio padrão 1).

---

### 5. Divisão Treino/Validação

```python
target_feat = "exam_score"
x = df_train.drop(target_feat, axis=1)
y = df_train[target_feat]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
```

O conjunto de treino foi dividido em 80% para treinamento e 20% para validação local.

---

### 6. Treinamento do Modelo

```python
from xgboost import XGBRegressor

model_xgb = XGBRegressor()
model_xgb.fit(x_train, y_train)
```

Treinamento do modelo **XGBRegressor** com os hiperparâmetros padrão do XGBoost.

---

### 7. Avaliação do Modelo

O modelo foi avaliado no conjunto de validação com métricas de regressão (MAE, RMSE ou similar) para medir o desempenho antes da submissão.

---

### 8. Importância das Features

```python
importances = model_xgb.feature_importances_
sns.barplot(x=sorted_importances, y=sorted_features, palette='viridis')
```

Gráfico de barras exibindo quais variáveis tiveram maior impacto nas predições do modelo, ordenadas do mais para o menos importante.

---

### 9. Geração das Predições e Submissão

```python
pred = model_xgb.predict(df_test)

submission = pd.DataFrame({
    'id': id_col,
    'exam_score': pred.round(1)
})

submission.to_csv('submission.csv', index=False)
```

As predições são arredondadas para 1 casa decimal e exportadas no formato exigido pela competição.

---

## 🛠️ Tecnologias Utilizadas

- Python 3.12
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- xgboost

---

## 📎 Referências

- [Notebook no Kaggle](https://www.kaggle.com/code/ericemerich/xgbregressor-simple-eda/notebook)
- [Competição: Playground Series S6E1](https://www.kaggle.com/competitions/playground-series-s6e1)
- [Documentação XGBoost](https://xgboost.readthedocs.io/)
