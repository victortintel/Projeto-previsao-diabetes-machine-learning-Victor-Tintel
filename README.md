# 🩺 Previsão de Diabetes com Machine Learning – Victor Tintel

Este projeto aplica **Ciência de Dados e Machine Learning** para analisar fatores de risco e prever diabetes em pacientes com base em variáveis clínicas e de estilo de vida.  
Foi desenvolvido em **Python** com **Jupyter Notebook**, contendo todo o processo de **ETL, análise exploratória, visualização, tratamento de dados e modelagem preditiva**.

---

## 📊 Fonte de Dados
- Dataset: [Kaggle – Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset/data)  
- Total de registros: **100.000 pacientes**  
- Após tratamento (idade ≥ 7 anos): **92.780 registros**  

### Dicionário de Dados
- `gender` → Gênero do paciente (Masculino/Feminino)  
- `age` → Idade (7 a 80 anos)  
- `hypertension` → Hipertensão (0 = Não, 1 = Sim)  
- `heart_disease` → Doença cardíaca (0 = Não, 1 = Sim)  
- `smoking_history` → Histórico de tabagismo  
- `bmi` → Índice de Massa Corporal  
- `HbA1c_level` → Nível médio de glicose no sangue (HbA1c)  
- `blood_glucose_level` → Nível de glicose em jejum  
- `diabetes` → Variável alvo (0 = Não, 1 = Sim)  

---

## 🎯 Objetivo do Projeto
- Identificar **fatores de risco associados ao diabetes**.  
- Criar **modelos preditivos robustos** para prever a probabilidade de um paciente desenvolver diabetes.  
- Dividir a população em **faixas etárias** (7–13, 14–17, 18–30, 31–60, 60+).  
- Produzir **visualizações gráficas** para apoiar a análise clínica e estatística.  

---

## ⚙️ Tecnologias Utilizadas
- **Linguagem**: Python 3.x  
- **Bibliotecas**:  
  - Análise de Dados: `pandas`, `numpy`  
  - Visualização: `matplotlib`, `seaborn`  
  - Machine Learning: `scikit-learn`, `imblearn`  
  - Encoding: `OneHotEncoder`, `OrdinalEncoder`  
  - Exportação: `joblib`, `nbconvert`  

---

## 📈 Etapas do Projeto

### 1. Preparação e Limpeza dos Dados
- Remoção de inconsistências (idade < 7 anos, gênero “Other”).  
- Tradução de variáveis para português.  
- Tratamento de categorias redundantes (ex.: tabagismo).  
- Criação de variáveis derivadas: **Faixa Etária** e **Faixa de IMC (OMS)**.  

### 2. Análise Exploratória (EDA)
- Estatísticas descritivas.  
- Distribuições, histogramas e boxplots.  
- Análises cruzadas: Diabetes × Idade, Gênero, IMC, Cardiopatia e Tabagismo.  
- Identificação de potenciais outliers.  

### 3. Balanceamento da Variável Alvo
- Dataset inicial: **91.482 não diabéticos vs. 8.500 diabéticos**.  
- Técnicas aplicadas:  
  - **UnderSampling** → Redução da classe majoritária.  
  - **SMOTE** → Oversampling sintético da classe minoritária.  

### 4. Modelagem Preditiva
- Separação em treino (70%) e teste (30%).  
- Normalização com `MinMaxScaler`.  
- Modelos implementados:  
  - **SVM (Support Vector Machine)**  
    - Acurácia Teste: ~94% (com SMOTE)  
  - **KNN (K-Nearest Neighbors)**  
    - Acurácia Teste: ~95.7%  
  - **Random Forest Classifier**  
    - Acurácia Teste: ~97.9%  

### 5. Importância das Variáveis (Random Forest)
Principais variáveis preditoras:
1. Nível médio de glicose no sangue (HbA1c)  
2. Glicose em jejum  
3. Idade  
4. IMC  
5. Histórico de tabagismo  

---

## 📊 Resultados
- **Random Forest** foi o modelo mais robusto (Acurácia ≈ 98%).  
- Fatores mais determinantes: **níveis de glicose, idade e IMC**.  
- Visualizações e relatórios detalhados disponíveis no notebook.  


