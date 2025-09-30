# Projeto - Saúde Analytics - Analise de Dados e Modelo Preditivo de Diabetes - Victor Tintel

<p> Fonde de dados: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset/data

### Dicionário de dados: Descrição a que se refere cada variável do conjunto de dados

<br>gender - Gênero do paciente
<br>age - Idade do paciente
<br>hypertension - Se o paciente possui hipertensão (0 = Não, 1 = Sim)
<br>heart_disease - Se o paciente possui doença cardíaca (0 = Não, 1 = Sim)
<br>smoking_history - Histórico de tabagismo (nunca, atual, no passado, etc.)
<br>bmi - Índice de Massa Corporal
<br>HbA1c_level - Nível médio de glicose no sangue (HbA1c)
<br>blood_glucose_level - Nível de glicose no sangue em jejum
<br>diabetes - Variável alvo (0 = Não possui diabetes, 1 = Possui diabetes)

### 1º Passo - Definição do Problema de Negócio / Objetivo

<p> Realizar um estudo para avaliar fatores de risco de diabetes
<p> Considerar grupos de pessoas de 7 a 80 anos dividido em 5 grupos: 
    <br>- Infantil 7 a 13 Anos
    <br>- Adolescentes 14 a 17
    <br>- Adulto_1 18 a 30
    <br>- Adulto_2 31 a 60 
    <br>- Idosos acima de 60   
<p> Criar um modelo preditivo para prever se um paciente terá ou não diabetes com base em variáveis clínicas e de estilo de vida.
<p> Entregar toda documentação com passo a passo e código fonte dos trabalhos realizados(ipnyb e pdf), tal como os gráficos salvos em imagens

### 2º Passo - Coleta de Dados e Importação dos Pacotes


```python
## Carregando os pacotes que serão utilizados
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib
from pandas.api.types import CategoricalDtype

from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from category_encoders.one_hot import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
```


```python
# Carregando o conjunto de dados
df = pd.read_csv("C:/Users/Pichau/Desktop/CIENCIAS DE DADOS/CURSO TCD/Modulo 10 - 9 PROJETO - Previsão de Diabetes/diabetes_prediction_dataset.csv")
```


```python

```


```python

```

### 3º Passo - Analise de Dados - Tratamento de Dados - Machine Learning
<p> Vamos realizar diversas analises em nossos dados para identificar insights e situações que deverão ser tratadas.


```python
# Visualizando as primeiras linhas do nosso DataFrame
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>gender</th>
      <th>age</th>
      <th>hypertension</th>
      <th>heart_disease</th>
      <th>smoking_history</th>
      <th>bmi</th>
      <th>HbA1c_level</th>
      <th>blood_glucose_level</th>
      <th>diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Female</td>
      <td>80.0</td>
      <td>0</td>
      <td>1</td>
      <td>never</td>
      <td>25.19</td>
      <td>6.6</td>
      <td>140</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Female</td>
      <td>54.0</td>
      <td>0</td>
      <td>0</td>
      <td>No Info</td>
      <td>27.32</td>
      <td>6.6</td>
      <td>80</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Male</td>
      <td>28.0</td>
      <td>0</td>
      <td>0</td>
      <td>never</td>
      <td>27.32</td>
      <td>5.7</td>
      <td>158</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Female</td>
      <td>36.0</td>
      <td>0</td>
      <td>0</td>
      <td>current</td>
      <td>23.45</td>
      <td>5.0</td>
      <td>155</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Male</td>
      <td>76.0</td>
      <td>1</td>
      <td>1</td>
      <td>current</td>
      <td>20.14</td>
      <td>4.8</td>
      <td>155</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Visualizando as ultimas linhas do nosso DataFrame
df.tail()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>gender</th>
      <th>age</th>
      <th>hypertension</th>
      <th>heart_disease</th>
      <th>smoking_history</th>
      <th>bmi</th>
      <th>HbA1c_level</th>
      <th>blood_glucose_level</th>
      <th>diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>99995</th>
      <td>Female</td>
      <td>80.0</td>
      <td>0</td>
      <td>0</td>
      <td>No Info</td>
      <td>27.32</td>
      <td>6.2</td>
      <td>90</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99996</th>
      <td>Female</td>
      <td>2.0</td>
      <td>0</td>
      <td>0</td>
      <td>No Info</td>
      <td>17.37</td>
      <td>6.5</td>
      <td>100</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99997</th>
      <td>Male</td>
      <td>66.0</td>
      <td>0</td>
      <td>0</td>
      <td>former</td>
      <td>27.83</td>
      <td>5.7</td>
      <td>155</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99998</th>
      <td>Female</td>
      <td>24.0</td>
      <td>0</td>
      <td>0</td>
      <td>never</td>
      <td>35.42</td>
      <td>4.0</td>
      <td>100</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99999</th>
      <td>Female</td>
      <td>57.0</td>
      <td>0</td>
      <td>0</td>
      <td>current</td>
      <td>22.43</td>
      <td>6.6</td>
      <td>90</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Vamos renomear a coluna do nosso arquivo para deixar a nomenclatura mais amigável(Em Português)
df.columns = ['Genero', 
              'Idade', 
              'Hypertenso', 
              'Cardiaco', 
              'Historico_Fumante', 
              'Massa_Corporal',
              'Nivel_Medio_Glicose_Sangue',
              'Nivel_Medio_Glicose_Sangue_Jejum',
              'Diabetes']           

df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Genero</th>
      <th>Idade</th>
      <th>Hypertenso</th>
      <th>Cardiaco</th>
      <th>Historico_Fumante</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Female</td>
      <td>80.0</td>
      <td>0</td>
      <td>1</td>
      <td>never</td>
      <td>25.19</td>
      <td>6.6</td>
      <td>140</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Female</td>
      <td>54.0</td>
      <td>0</td>
      <td>0</td>
      <td>No Info</td>
      <td>27.32</td>
      <td>6.6</td>
      <td>80</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Male</td>
      <td>28.0</td>
      <td>0</td>
      <td>0</td>
      <td>never</td>
      <td>27.32</td>
      <td>5.7</td>
      <td>158</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Female</td>
      <td>36.0</td>
      <td>0</td>
      <td>0</td>
      <td>current</td>
      <td>23.45</td>
      <td>5.0</td>
      <td>155</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Male</td>
      <td>76.0</td>
      <td>1</td>
      <td>1</td>
      <td>current</td>
      <td>20.14</td>
      <td>4.8</td>
      <td>155</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python

```


```python
# Visualizando o tamanho do nosso conjunto de dados
df.shape
```




    (100000, 9)




```python
#Informações sobre tipos de variáveis
df.info(verbose=True)
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 100000 entries, 0 to 99999
    Data columns (total 9 columns):
     #   Column                            Non-Null Count   Dtype  
    ---  ------                            --------------   -----  
     0   Genero                            100000 non-null  object 
     1   Idade                             100000 non-null  float64
     2   Hypertenso                        100000 non-null  int64  
     3   Cardiaco                          100000 non-null  int64  
     4   Historico_Fumante                 100000 non-null  object 
     5   Massa_Corporal                    100000 non-null  float64
     6   Nivel_Medio_Glicose_Sangue        100000 non-null  float64
     7   Nivel_Medio_Glicose_Sangue_Jejum  100000 non-null  int64  
     8   Diabetes                          100000 non-null  int64  
    dtypes: float64(3), int64(4), object(2)
    memory usage: 6.9+ MB
    


```python
# Verificando se há valores nulos no DataFrame
df.isnull().sum()
```




    Genero                              0
    Idade                               0
    Hypertenso                          0
    Cardiaco                            0
    Historico_Fumante                   0
    Massa_Corporal                      0
    Nivel_Medio_Glicose_Sangue          0
    Nivel_Medio_Glicose_Sangue_Jejum    0
    Diabetes                            0
    dtype: int64




```python
# Vamos analisar os valores únicos de cada variável
df.nunique()
```




    Genero                                 3
    Idade                                102
    Hypertenso                             2
    Cardiaco                               2
    Historico_Fumante                      6
    Massa_Corporal                      4247
    Nivel_Medio_Glicose_Sangue            18
    Nivel_Medio_Glicose_Sangue_Jejum      18
    Diabetes                               2
    dtype: int64




```python
# Medidas estatísticas básicas sobre as variaveis numéricas
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Idade</th>
      <th>Hypertenso</th>
      <th>Cardiaco</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>100000.000000</td>
      <td>100000.00000</td>
      <td>100000.000000</td>
      <td>100000.000000</td>
      <td>100000.000000</td>
      <td>100000.000000</td>
      <td>100000.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>41.885856</td>
      <td>0.07485</td>
      <td>0.039420</td>
      <td>27.320767</td>
      <td>5.527507</td>
      <td>138.058060</td>
      <td>0.085000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>22.516840</td>
      <td>0.26315</td>
      <td>0.194593</td>
      <td>6.636783</td>
      <td>1.070672</td>
      <td>40.708136</td>
      <td>0.278883</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.080000</td>
      <td>0.00000</td>
      <td>0.000000</td>
      <td>10.010000</td>
      <td>3.500000</td>
      <td>80.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>24.000000</td>
      <td>0.00000</td>
      <td>0.000000</td>
      <td>23.630000</td>
      <td>4.800000</td>
      <td>100.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>43.000000</td>
      <td>0.00000</td>
      <td>0.000000</td>
      <td>27.320000</td>
      <td>5.800000</td>
      <td>140.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>60.000000</td>
      <td>0.00000</td>
      <td>0.000000</td>
      <td>29.580000</td>
      <td>6.200000</td>
      <td>159.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>80.000000</td>
      <td>1.00000</td>
      <td>1.000000</td>
      <td>95.690000</td>
      <td>9.000000</td>
      <td>300.000000</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python

```


```python
# Vamos avaliar os valores únicos das variáveis gender, hypertension, heart_disease, smoking_history e diabetes

# Agrupando por genero
df.groupby(['Genero']).size()
```




    Genero
    Female    58552
    Male      41430
    Other        18
    dtype: int64




```python
# Vamos remover as linhas que estão como Outros, pois o volume é super pequeno e não causará impacto
# Aqui vou fazer um slice, pegando tudo o que for diferente de OTHER
# Podemos remover dessa forma
df = df[df['Genero'] != 'Other']

# Ou dessa forma
# df = df[~df['Genero'].isin(['Other'])]
```


```python
# Aqui vamos alterar a nomenclatura para ficar em Português
# Aqui vamos criar um dicionário que é composto por chave e valor
df = df.replace({
    "Female": "Feminino",
    "Male": "Masculino"})

# Em seguida agrupamos para ver novamente
df.groupby(['Genero']).size()
```




    Genero
    Feminino     58552
    Masculino    41430
    dtype: int64




```python
# Agrupando por hypertensão
df.groupby(['Hypertenso']).size()
```




    Hypertenso
    0    92497
    1     7485
    dtype: int64




```python
# Agrupando por doença cardiaca
df.groupby(['Cardiaco']).size()
```




    Cardiaco
    0    96040
    1     3942
    dtype: int64




```python
# Agrupando por historico de tabagismo
df.groupby(['Historico_Fumante']).size()
```




    Historico_Fumante
    No Info        35810
    current         9286
    ever            4003
    former          9352
    never          35092
    not current     6439
    dtype: int64




```python
# Vamos traduzir para o Português
df = df.replace({
    "No Info": "Sem informação",
    "current": "Atualmente fuma",
    "ever": "Já fumou",
    "former": "Ex-fumante",
    "never": "Nunca fumou",
    "not current": "Não fuma atualmente"
})
```


```python
# Agrupando por historico de tabagismo
df.groupby(['Historico_Fumante']).size()
```




    Historico_Fumante
    Atualmente fuma         9286
    Ex-fumante              9352
    Já fumou                4003
    Nunca fumou            35092
    Não fuma atualmente     6439
    Sem informação         35810
    dtype: int64




```python
# Agora também temos uma outra situações para resolver...
# “Ex Fumante” e “Não Fuma Atualmente” podem se sobrepor.

# Ex Fumante → pessoa que já fumou regularmente e parou.
# Não Fuma Atualmente → pode incluir tanto quem nunca fumou quanto ex-fumantes.

# Como já temos categorias “Nunca Fumou” e “Ex Fumante”, essa categoria “Não Fuma Atualmente” provavelmente é redundante/confusa.
# Vamos simplificar para 4 categorias claras e mutuamente exclusivas:
# - Sem Informação
# - Atualmente Fuma
# - Ex Fumante (absorvando também “Já Fumou” e “Não Fuma Atualmente”)
# - Nunca Fumou

df['Historico_Fumante'] = df['Historico_Fumante'].replace({
    "Sem Informação": "Sem Informação",
    "Atualmente fuma": "Atualmente Fuma",
    "Já fumou": "Ex-fumante",
    "Ex-fumante": "Ex-fumante",
    "Não fuma atualmente": "Ex-fumante",
    "Nunca fumou": "Nunca Fumou"
})

df.groupby(['Historico_Fumante']).size()
```




    Historico_Fumante
    Atualmente Fuma     9286
    Ex-fumante         19794
    Nunca Fumou        35092
    Sem informação     35810
    dtype: int64




```python
# Agrupando pela variável alvo
df.groupby(['Diabetes']).size()
```




    Diabetes
    0    91482
    1     8500
    dtype: int64




```python

```


```python
# Verificando informações de Idade em Ordem Crescente
df['Idade'].sort_values()
```




    94556     0.08
    94604     0.08
    63095     0.08
    29551     0.08
    53946     0.08
             ...  
    91766    80.00
    42897    80.00
    42935    80.00
    42946    80.00
    0        80.00
    Name: Idade, Length: 99982, dtype: float64




```python
# Vamos verificar algumas medidas estatísticas básicas
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Idade</th>
      <th>Hypertenso</th>
      <th>Cardiaco</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>99982.000000</td>
      <td>99982.000000</td>
      <td>99982.000000</td>
      <td>99982.000000</td>
      <td>99982.000000</td>
      <td>99982.000000</td>
      <td>99982.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>41.888076</td>
      <td>0.074863</td>
      <td>0.039427</td>
      <td>27.320757</td>
      <td>5.527529</td>
      <td>138.057810</td>
      <td>0.085015</td>
    </tr>
    <tr>
      <th>std</th>
      <td>22.517206</td>
      <td>0.263172</td>
      <td>0.194610</td>
      <td>6.636853</td>
      <td>1.070665</td>
      <td>40.709469</td>
      <td>0.278906</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.080000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>10.010000</td>
      <td>3.500000</td>
      <td>80.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>24.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>23.630000</td>
      <td>4.800000</td>
      <td>100.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>43.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>27.320000</td>
      <td>5.800000</td>
      <td>140.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>60.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>29.580000</td>
      <td>6.200000</td>
      <td>159.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>80.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>95.690000</td>
      <td>9.000000</td>
      <td>300.000000</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.query('Idade < 7')
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Genero</th>
      <th>Idade</th>
      <th>Hypertenso</th>
      <th>Cardiaco</th>
      <th>Historico_Fumante</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>21</th>
      <td>Masculino</td>
      <td>5.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>18.80</td>
      <td>6.2</td>
      <td>85</td>
      <td>0</td>
    </tr>
    <tr>
      <th>24</th>
      <td>Feminino</td>
      <td>4.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>13.99</td>
      <td>4.0</td>
      <td>140</td>
      <td>0</td>
    </tr>
    <tr>
      <th>35</th>
      <td>Masculino</td>
      <td>5.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>15.10</td>
      <td>5.8</td>
      <td>85</td>
      <td>0</td>
    </tr>
    <tr>
      <th>41</th>
      <td>Masculino</td>
      <td>5.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>27.32</td>
      <td>6.6</td>
      <td>130</td>
      <td>0</td>
    </tr>
    <tr>
      <th>49</th>
      <td>Feminino</td>
      <td>3.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>19.27</td>
      <td>6.5</td>
      <td>100</td>
      <td>0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>99911</th>
      <td>Feminino</td>
      <td>0.32</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>18.37</td>
      <td>3.5</td>
      <td>80</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99916</th>
      <td>Feminino</td>
      <td>1.48</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>27.32</td>
      <td>4.5</td>
      <td>140</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99933</th>
      <td>Feminino</td>
      <td>5.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>13.34</td>
      <td>6.5</td>
      <td>155</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99940</th>
      <td>Masculino</td>
      <td>2.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>16.86</td>
      <td>6.1</td>
      <td>145</td>
      <td>0</td>
    </tr>
    <tr>
      <th>99996</th>
      <td>Feminino</td>
      <td>2.00</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>17.37</td>
      <td>6.5</td>
      <td>100</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>7202 rows × 9 columns</p>
</div>




```python
df.query('Idade < 7').groupby('Idade')
```




    <pandas.core.groupby.generic.DataFrameGroupBy object at 0x000001615F681220>




```python
df.query('Idade < 7').groupby('Idade').size()
```




    Idade
    0.08      36
    0.16      59
    0.24      87
    0.32      89
    0.40      66
    0.48      83
    0.56      96
    0.64      99
    0.72     104
    0.80     102
    0.88      90
    1.00      83
    1.08      95
    1.16      89
    1.24      90
    1.32     103
    1.40     101
    1.48     107
    1.56     113
    1.64     118
    1.72      97
    1.80     108
    1.88      86
    2.00    1186
    3.00    1038
    4.00     953
    5.00     993
    6.00     931
    dtype: int64




```python
# Listando e agrupando idade menor que 7 anos
df.query('Idade < 7').groupby('Idade').size().sum()
```




    7202




```python
# Ajustar a idade para trabalharmos com o publico de acordo com o objetivo do projeto
# LOC é o localizador
df = df.loc[df['Idade'] >= 7]
```


```python
df['Idade'].min()
```




    7.0




```python
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Idade</th>
      <th>Hypertenso</th>
      <th>Cardiaco</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>44.901865</td>
      <td>0.080664</td>
      <td>0.042466</td>
      <td>27.988331</td>
      <td>5.536536</td>
      <td>138.478627</td>
      <td>0.091485</td>
    </tr>
    <tr>
      <th>std</th>
      <td>20.494856</td>
      <td>0.272320</td>
      <td>0.201651</td>
      <td>6.300949</td>
      <td>1.077455</td>
      <td>41.135243</td>
      <td>0.288299</td>
    </tr>
    <tr>
      <th>min</th>
      <td>7.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>10.010000</td>
      <td>3.500000</td>
      <td>80.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>28.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>24.620000</td>
      <td>4.800000</td>
      <td>100.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>45.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>27.320000</td>
      <td>5.800000</td>
      <td>140.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>61.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>30.090000</td>
      <td>6.200000</td>
      <td>159.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>80.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>95.690000</td>
      <td>9.000000</td>
      <td>300.000000</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Vamos analisar as informações novamente das variaveis
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    Index: 92780 entries, 0 to 99999
    Data columns (total 9 columns):
     #   Column                            Non-Null Count  Dtype  
    ---  ------                            --------------  -----  
     0   Genero                            92780 non-null  object 
     1   Idade                             92780 non-null  float64
     2   Hypertenso                        92780 non-null  int64  
     3   Cardiaco                          92780 non-null  int64  
     4   Historico_Fumante                 92780 non-null  object 
     5   Massa_Corporal                    92780 non-null  float64
     6   Nivel_Medio_Glicose_Sangue        92780 non-null  float64
     7   Nivel_Medio_Glicose_Sangue_Jejum  92780 non-null  int64  
     8   Diabetes                          92780 non-null  int64  
    dtypes: float64(3), int64(4), object(2)
    memory usage: 7.1+ MB
    


```python
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Genero</th>
      <th>Idade</th>
      <th>Hypertenso</th>
      <th>Cardiaco</th>
      <th>Historico_Fumante</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Feminino</td>
      <td>80.0</td>
      <td>0</td>
      <td>1</td>
      <td>Nunca Fumou</td>
      <td>25.19</td>
      <td>6.6</td>
      <td>140</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Feminino</td>
      <td>54.0</td>
      <td>0</td>
      <td>0</td>
      <td>Sem informação</td>
      <td>27.32</td>
      <td>6.6</td>
      <td>80</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Masculino</td>
      <td>28.0</td>
      <td>0</td>
      <td>0</td>
      <td>Nunca Fumou</td>
      <td>27.32</td>
      <td>5.7</td>
      <td>158</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Feminino</td>
      <td>36.0</td>
      <td>0</td>
      <td>0</td>
      <td>Atualmente Fuma</td>
      <td>23.45</td>
      <td>5.0</td>
      <td>155</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Masculino</td>
      <td>76.0</td>
      <td>1</td>
      <td>1</td>
      <td>Atualmente Fuma</td>
      <td>20.14</td>
      <td>4.8</td>
      <td>155</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.nunique()
```




    Genero                                 2
    Idade                                 74
    Hypertenso                             2
    Cardiaco                               2
    Historico_Fumante                      4
    Massa_Corporal                      4132
    Nivel_Medio_Glicose_Sangue            18
    Nivel_Medio_Glicose_Sangue_Jejum      18
    Diabetes                               2
    dtype: int64




```python
# Convertendo algumas variáveis
df['Idade'] = df['Idade'].astype(int)
df['Hypertenso'] = df['Hypertenso'].astype('category')
df['Cardiaco'] = df['Cardiaco'].astype('category')
df['Diabetes'] = df['Diabetes'].astype('category')
```

- Como todas as variáveis categoricas já estão como 0 ou 1, então nesse caso não vamos precisar fazer o one hot encoding.


```python
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    Index: 92780 entries, 0 to 99999
    Data columns (total 9 columns):
     #   Column                            Non-Null Count  Dtype   
    ---  ------                            --------------  -----   
     0   Genero                            92780 non-null  object  
     1   Idade                             92780 non-null  int32   
     2   Hypertenso                        92780 non-null  category
     3   Cardiaco                          92780 non-null  category
     4   Historico_Fumante                 92780 non-null  object  
     5   Massa_Corporal                    92780 non-null  float64 
     6   Nivel_Medio_Glicose_Sangue        92780 non-null  float64 
     7   Nivel_Medio_Glicose_Sangue_Jejum  92780 non-null  int64   
     8   Diabetes                          92780 non-null  category
    dtypes: category(3), float64(2), int32(1), int64(1), object(2)
    memory usage: 4.9+ MB
    


```python
# Vamos visualizar novamente as medidas estatísticas
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Idade</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
      <td>92780.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>44.901865</td>
      <td>27.988331</td>
      <td>5.536536</td>
      <td>138.478627</td>
    </tr>
    <tr>
      <th>std</th>
      <td>20.494856</td>
      <td>6.300949</td>
      <td>1.077455</td>
      <td>41.135243</td>
    </tr>
    <tr>
      <th>min</th>
      <td>7.000000</td>
      <td>10.010000</td>
      <td>3.500000</td>
      <td>80.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>28.000000</td>
      <td>24.620000</td>
      <td>4.800000</td>
      <td>100.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>45.000000</td>
      <td>27.320000</td>
      <td>5.800000</td>
      <td>140.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>61.000000</td>
      <td>30.090000</td>
      <td>6.200000</td>
      <td>159.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>80.000000</td>
      <td>95.690000</td>
      <td>9.000000</td>
      <td>300.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
#carregar variaveis númericas para plot
variaveis_numericas = []
for i in df.columns[0:9].tolist():
        if df.dtypes[i] == 'int64' or df.dtypes[i] == 'int32' or df.dtypes[i] == 'float64':                        
            variaveis_numericas.append(i)  
```


```python
# Visualizando as variaveis_numericas
variaveis_numericas
```




    ['Idade',
     'Massa_Corporal',
     'Nivel_Medio_Glicose_Sangue',
     'Nivel_Medio_Glicose_Sangue_Jejum']




```python
#carregar variaveis categoricas para plot
variaveis_categoricas = []
for i in df.columns[0:9].tolist():
        if df.dtypes[i] == 'object' or df.dtypes[i] == 'category':                        
            variaveis_categoricas.append(i) 
```


```python
# Visualizando as variaveis_categoricas
variaveis_categoricas
```




    ['Genero', 'Hypertenso', 'Cardiaco', 'Historico_Fumante', 'Diabetes']




```python

```


```python
# Vamos analisar os boxplot para podermos avaliar se há "possíveis outliers"
#Precisamos avaliar cada uma dessas variaveis dentro do contexto dos dados para saber se realmente iremos trata-las como outlier

plt.rcParams["figure.figsize"] = [14.00, 16.00]
plt.rcParams["figure.autolayout"] = True
f, axes = plt.subplots(2, 2) #2 linhas e 2 colunas

linha = 0
coluna = 0
for i in variaveis_numericas:
    sns.boxplot(data = df, y=i, ax=axes[linha][coluna])
    coluna += 1
    if coluna == 2:
        linha += 1
        coluna = 0            

plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_51_0.png)
    



```python
# Vamos avaliar o histograma para analisarmos como os dados estão distribuídos.

plt.rcParams["figure.figsize"] = [14.00, 12.00]
plt.rcParams["figure.autolayout"] = True
f, axes = plt.subplots(2, 2) #2 linhas e 2 colunas

linha = 0
coluna = 0
for i in variaveis_numericas:
    sns.histplot(data = df, x=i, bins = 30 ,ax=axes[linha][coluna])
    coluna += 1
    if coluna == 2:
        linha += 1
        coluna = 0            

plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_52_0.png)
    



```python

```


```python

```


```python
# Gerando um novo DataFrame para contagem dos casos com Nivel_Medio_Glicose_Sangue acima de 8
df_contagem = df.loc[(df['Nivel_Medio_Glicose_Sangue'] > 8)]

# Exibindo a informação
print('Quantidade de observações: ', df_contagem.shape[0])

# Excluindo o DataFrame porque não iremos mais utiliza-lo, criamos apenas para contagem e pra demonstração.
del df_contagem
```

    Quantidade de observações:  1973
    


```python
# Gerando um novo DataFrame para contagem dos casos com Nivel_Medio_Glicose_Sangue_Jejum acima de 250
df_contagem = df.loc[(df['Nivel_Medio_Glicose_Sangue_Jejum'] > 250)]

# Exibindo a informação
print('Quantidade de observações: ', df_contagem.shape[0])

# Excluindo o DataFrame porque não iremos mais utiliza-lo, criamos apenas para contagem e pra demonstração.
del df_contagem
```

    Quantidade de observações:  2035
    


```python
# Gerando um novo DataFrame para contagem dos casos com Massa_Corporal acima de 40
df_contagem = df.loc[(df['Massa_Corporal'] > 40)]

# Exibindo a informação
print('Quantidade de observações: ', df_contagem.shape[0])

# Excluindo o DataFrame porque não iremos mais utiliza-lo, criamos apenas para contagem e pra demonstração.
del df_contagem
```

    Quantidade de observações:  4585
    


```python
# Nesse caso não iremos remover nenhum dos supostos outliers
# Mas caso haja necessecidade de remover, fariamos dessa forma

#df = df.loc[df['Massa_Corporal'] <= 40]
#df = df.loc[df['Nivel_Medio_Glicose_Sangue_Jejum'] <= 250]
#df = df.loc[df['Nivel_Medio_Glicose_Sangue'] <= 8]
```


```python

```


```python
# Vamos analisar as variáveis categóricas para entendermos como os valores estão distribuídos

plt.rcParams["figure.figsize"] = [18.00, 16.00]
plt.rcParams["figure.autolayout"] = True
f, axes = plt.subplots(3, 2)  # 3 linhas e 2 colunas

linha = 0
coluna = 0
for i in variaveis_categoricas:
    ax = axes[linha][coluna]
    
    # Cria o countplot
    sns.countplot(data=df, x=i, ax=ax, hue=i, palette="Set2", legend = False)
    
    # Nomeia o eixo Y
    ax.set_ylabel("Quantidade")
    
    # Total de registros para cálculo de percentual
    total = len(df[i])
    
    # Adiciona contagem e percentual em cada barra
    # Obs.: O atributo patches é uma lista de objetos gráficos que o Matplotlib/Seaborn cria quando desenhamos algo em um gráfico. 
    # No caso de um countplot, cada barra é um retângulo (Rectangle) desenhado pelo Matplotlib. 
    # Esses retângulos são armazenados dentro do eixo (ax) na propriedade ax.patches.
    
    for p in ax.patches:
        height = p.get_height()  # obtem o tamanho da barra de acordo com os dados que são representados nela
        percent = 100 * height / total # Faz o calculo para obter o percentual
        ax.annotate(f'{height} ({percent:.1f}%)', #formata o texto do rótulo, mostrando: 10,000 por exemplo | 1,234 (12.3%)
                    (p.get_x() + p.get_width() / 2., height), # Define a posição do texto p.get_x() = posição inicial da barra no eixo X
                                                              # p.get_width()/2. = centraliza no meio da barra  
                    ha='center', va='bottom') # ha = 'Center' centraliza o texto horizontalmente
                                              # va = posiciona o texto logo acima da barra.
    
    # Atualiza posição no grid
    coluna += 1
    if coluna == 2:
        linha += 1
        coluna = 0            

plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_60_0.png)
    



```python

```


```python
# Vamos Criar faixas etárias

# Definição dos intervalos (bins)
intervalos = [7, 13, 17, 30, 60, 80]

# Definição dos rótulos
rotulos = ['Infantil (7-13)', 
          'Adolescente (14-17)', 
          'Adulto_1 (18-30)', 
          'Adulto_2 (31-60)', 
          'Idoso (60+)']

# Criar nova coluna categorizada
df['Faixa_Idade'] = pd.cut(df['Idade'], bins=intervalos, labels=rotulos, right=True, include_lowest=True) 

# right=True --> inclui o limite direito (ex.: 13 entra em Infantil)
# include_lowest=True --> Menor valor possível (o limite inferior do primeiro intervalo) deve ser incluído na primeira categoria.

# Visualizando o agrupamento da nova variavel
df['Faixa_Idade'].value_counts()
```




    Faixa_Idade
    Adulto_2 (31-60)       42628
    Idoso (60+)            23632
    Adulto_1 (18-30)       16507
    Infantil (7-13)         6099
    Adolescente (14-17)     3914
    Name: count, dtype: int64




```python
# Podemos ver também pela ordem das categorias
df['Faixa_Idade'].value_counts().reindex(df['Faixa_Idade'].cat.categories, fill_value=0)
```




    Infantil (7-13)         6099
    Adolescente (14-17)     3914
    Adulto_1 (18-30)       16507
    Adulto_2 (31-60)       42628
    Idoso (60+)            23632
    Name: count, dtype: int64




```python
# Vamos visulizar o gráfico usando a ordem das categorias do pd.cut
ordem = df['Faixa_Idade'].cat.categories
total = len(df)

plt.figure(figsize=(10, 6))
ax = sns.countplot(
    data=df,
    x='Faixa_Idade',
    hue='Faixa_Idade',     # <- aplica paleta por categoria sem warning
    order=ordem,
    palette='Set2',
    legend=False
)

ax.set_xlabel("Faixa etária")
ax.set_ylabel("Quantidade")
ax.set_title("Distribuição por Faixa Etária")


# rótulos: quantidade + percentual
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        pct = 100 * h / total
        ax.annotate(f'{h:,} ({pct:.1f}%)',
                    (p.get_x() + p.get_width()/2., h),
                    ha='center', va='bottom', fontsize=9)

# melhora leitura dos rótulos longos
plt.setp(ax.get_xticklabels(), rotation=0)

plt.tight_layout()
plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_64_0.png)
    



```python

```


```python
# Vamos visualizar um Gráfico de Diabeticos de acordo com pessoas que são cardiacas

cat = 'Cardiaco'
target = 'Diabetes'

order = df[cat].cat.categories if isinstance(df[cat].dtype, CategoricalDtype) else sorted(df[cat].dropna().unique())
hue_order = df[target].cat.categories if isinstance(df[target].dtype, CategoricalDtype) else sorted(df[target].dropna().unique())

plt.figure(figsize=(9,5))
ax = sns.countplot(
    data=df,
    x=cat, hue=target,
    order=order, hue_order=hue_order,
    palette="Set2", legend=True
)
ax.set_ylabel("Quantidade")
ax.set_title(f"Distribuição de {target} por {cat}")

# Denominador: total por categoria de x (Cardiaco)
denoms = (df.groupby(cat, observed=True).size()
            .reindex(order, fill_value=0)
            .to_numpy())

H = len(hue_order)
for i, _x in enumerate(order):
    for j, _h in enumerate(hue_order):
        idx = i*H + j  # patch correspondente (sequência: para cada x, percorre todos os hue)
        if idx >= len(ax.patches): 
            continue
        p = ax.patches[idx]
        h = p.get_height()
        denom = len(df)
        if denom > 0 and h > 0:
            pct = 100 * h / denom
            ax.annotate(f'{int(h)} ({pct:.1f}%)',
                        (p.get_x() + p.get_width()/2., h),
                        ha='center', va='bottom', fontsize=9)


plt.tight_layout()
plt.show()

```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_66_0.png)
    



```python
# Vamos gerar um gráfico de Distribuição percentual de Diabetes por Cardiaco(Percentual)
ct = pd.crosstab(df['Cardiaco'], df['Diabetes'])
ct_perc = ct.div(ct.sum(axis=1), axis=0) * 100

ax = ct_perc.plot(
    kind='bar', stacked=True, figsize=(8,5),
    colormap="Set2", legend=True
)
ax.set_ylabel("% dentro da categoria")
ax.set_title("Distribuição percentual de Diabetes por Cardiaco")

# rótulos dentro de cada segmento
for c in ax.containers:
    labels = [f"{v.get_height():.1f}%" if v.get_height() > 0 else "" for v in c]
    ax.bar_label(c, labels=labels, label_type='center', fontsize=9)

plt.tight_layout()
plt.show()

```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_67_0.png)
    



```python
# Vamos gerar um gráfico para a Distribuição percentual de Diabetes por Faixa Etaria
ct = pd.crosstab(df['Faixa_Idade'], df['Diabetes']) # Cria uma tabela de frequencia dos valores
ct_perc = ct.div(ct.sum(axis=1), axis=0) * 100  # ct.sum(axis=1) → soma por linha (quantidade total por faixa etária).
                                                # ct.div(..., axis=0) → divide cada célula da linha pelo total daquela linha.
                                                # * 100 → transforma em percentual.

ax = ct_perc.plot(
    kind='bar', stacked=True, figsize=(10,5),
    colormap="Set2", legend=True
)
ax.set_ylabel("% dentro da categoria")
ax.set_title("Distribuição percentual de Diabetes por Faixa Etaria")

# rótulos dentro de cada segmento
for c in ax.containers: #cada container representa um grupo de barras (por exemplo, uma cor em um gráfico empilhado ou agrupado).
    labels = [f"{v.get_height():.1f}%" if v.get_height() > 0 else "" for v in c]  #v.get_height() → pega a altura da barra (o valor representado).
                                                                                  #Se a altura for maior que 0 cria um texto com 1 casa decimal + símbolo de % (ex.: "23.5%").  
                                                                                  #Se for 0 coloca string vazia (""), para não exibir rótulo  
    ax.bar_label(c, labels=labels, label_type='center', fontsize=9)

plt.setp(ax.get_xticklabels(), rotation=45)
plt.tight_layout()
plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_68_0.png)
    



```python
# Vamos gerar um gráfico para avaliar a Distribuição percentual de Diabetes por Histórico Tabagismo
ct = pd.crosstab(df['Historico_Fumante'], df['Diabetes'])
ct_perc = ct.div(ct.sum(axis=1), axis=0) * 100

ax = ct_perc.plot(
    kind='bar', stacked=True, figsize=(10,5),
    colormap="Set2", legend=True
)
ax.set_ylabel("% dentro da categoria")
ax.set_title("Distribuição percentual de Diabetes por Histórico Tabagismo")

# rótulos dentro de cada segmento
for c in ax.containers:
    labels = [f"{v.get_height():.1f}%" if v.get_height() > 0 else "" for v in c]
    ax.bar_label(c, labels=labels, label_type='center', fontsize=9)

plt.setp(ax.get_xticklabels(), rotation=45)
plt.tight_layout()
plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_69_0.png)
    



```python

```


```python

```


```python
# Distribuição geral por Faixa Etária (contagem + %)
sns.set_theme()
plt.rcParams["figure.autolayout"] = True

def get_order(s):
    return list(s.cat.categories) if isinstance(s.dtype, CategoricalDtype) else sorted(s.dropna().unique())


ordem = get_order(df['Faixa_Idade'])
tot = len(df)

plt.figure(figsize=(9,5))
ax = sns.countplot(
    data=df, x='Faixa_Idade',
    hue='Faixa_Idade', legend=False,  # evita deprecation de palette
    order=ordem, palette='Set2'
)
ax.set_xlabel('Faixa etária'); ax.set_ylabel('Quantidade'); ax.set_title('Distribuição por Faixa Etária')


for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f'{h:,} ({100*h/tot:.1f}%)',
                    (p.get_x()+p.get_width()/2., h), ha='center', va='bottom', fontsize=9)
plt.show()

```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_72_0.png)
    



```python
#Genero × Faixa Etária – barras agrupadas (contagem + % dentro do sexo)

x, hue = 'Genero', 'Faixa_Idade'
order_x, order_h = get_order(df[x]), get_order(df[hue])

plt.figure(figsize=(10,5))
ax = sns.countplot(data=df, x=x, hue=hue, order=order_x, hue_order=order_h, palette='Set2')
ax.set_ylabel('Quantidade'); ax.set_title(f'{hue} por {x}')

# denominadores por sexo
den = (df.groupby(x, observed=True).size().reindex(order_x, fill_value=0).to_numpy())
H = len(order_h)

for i, _ in enumerate(order_x):
    for j, _ in enumerate(order_h):
        idx = i*H + j
        if idx >= len(ax.patches): continue
        p = ax.patches[idx]; h = p.get_height(); d = den[i]
        if d>0 and h>0:
            ax.annotate(f'{h} ({100*h/d:.1f}%)',
                        (p.get_x()+p.get_width()/2., h), ha='center', va='bottom', fontsize=9)
plt.show()

```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_73_0.png)
    



```python
# Gráfico de Cardiaco x Diabetes
x, hue = 'Cardiaco', 'Diabetes'
order_x, order_h = get_order(df[x]), get_order(df[hue])

plt.figure(figsize=(9,5))
ax = sns.countplot(data=df, x=x, hue=hue, order=order_x, hue_order=order_h, palette='Set2')
ax.set_ylabel('Quantidade'); ax.set_title(f'{hue} por {x}')

den = (df.groupby(x, observed=True).size().reindex(order_x, fill_value=0).to_numpy())
H = len(order_h)
for i, _ in enumerate(order_x):
    for j, _ in enumerate(order_h):
        idx = i*H + j
        if idx >= len(ax.patches): continue
        p = ax.patches[idx]; h = p.get_height(); d = den[i]
        if d>0 and h>0:
            ax.annotate(f'{h} ({100*h/d:.1f}%)',
                        (p.get_x()+p.get_width()/2., h), ha='center', va='bottom', fontsize=9)
plt.show()

```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_74_0.png)
    



```python
df.columns
```




    Index(['Genero', 'Idade', 'Hypertenso', 'Cardiaco', 'Historico_Fumante',
           'Massa_Corporal', 'Nivel_Medio_Glicose_Sangue',
           'Nivel_Medio_Glicose_Sangue_Jejum', 'Diabetes', 'Faixa_Idade'],
          dtype='object')




```python
if 'Massa_Corporal' in df.columns:

    # Define as cores para cada valor de Diabetes
    cores = {
        0: "green",   # Não Diabetes
        1: "red"      # Diabetes
    }
    
    # categoriza IMC (OMS) para composição percentual
    bins = [0, 18.5, 25, 30, 35, np.inf]
    labels = ['Abaixo', 'Normal', 'Sobrepeso', 'Obesidade I', 'Obesidade II+']
    df['Faixa_IMC'] = pd.cut(df['Massa_Corporal'], bins=bins, labels=labels, include_lowest=True)
    ord_imc, ord_dm = get_order(df['Faixa_IMC']), get_order(df['Diabetes'])

    # crosstab
    ct = pd.crosstab(df['Faixa_IMC'], df['Diabetes'])
    ct = ct.reindex(index=ord_imc, columns=ord_dm, fill_value=0)
    ct_perc = (ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)*100).fillna(0)

    # aplica as cores na ordem das colunas
    ax = ct_perc.plot(
        kind='bar',
        stacked=True,
        figsize=(10,5),
        color=[cores[col] for col in ct_perc.columns]  # garante 0=verde, 1=vermelho
    )

    ax.set_xlabel('Faixa de IMC')
    ax.set_ylabel('% dentro da categoria')
    ax.set_title('Composição de Diabetes por Faixa de IMC')

    # rótulos dentro das barras
    for c in ax.containers:
        labels = [f'{v.get_height():.1f}%' if v.get_height()>=5 else '' for v in c]
        ax.bar_label(c, labels=labels, label_type='center', fontsize=9)

    plt.setp(ax.get_xticklabels(), rotation=0)    
    plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_76_0.png)
    



```python

```


```python
# Vamos visualizar como ficou o tipo das nossas variaveis e quantas colunas temos após a transformação
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    Index: 92780 entries, 0 to 99999
    Data columns (total 11 columns):
     #   Column                            Non-Null Count  Dtype   
    ---  ------                            --------------  -----   
     0   Genero                            92780 non-null  object  
     1   Idade                             92780 non-null  int32   
     2   Hypertenso                        92780 non-null  category
     3   Cardiaco                          92780 non-null  category
     4   Historico_Fumante                 92780 non-null  object  
     5   Massa_Corporal                    92780 non-null  float64 
     6   Nivel_Medio_Glicose_Sangue        92780 non-null  float64 
     7   Nivel_Medio_Glicose_Sangue_Jejum  92780 non-null  int64   
     8   Diabetes                          92780 non-null  category
     9   Faixa_Idade                       92780 non-null  category
     10  Faixa_IMC                         92780 non-null  category
    dtypes: category(5), float64(2), int32(1), int64(1), object(2)
    memory usage: 5.0+ MB
    


```python
# Fazendo um Backup do DataFrame
df_bkp = df.copy()
```


```python
df = df.drop(['Faixa_IMC','Faixa_Idade'], axis = 1)
df.reset_index(drop=True, inplace=True)
```


```python
# Vamos visualizar como ficou o tipo das nossas variaveis e quantas colunas temos após a transformação
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 92780 entries, 0 to 92779
    Data columns (total 9 columns):
     #   Column                            Non-Null Count  Dtype   
    ---  ------                            --------------  -----   
     0   Genero                            92780 non-null  object  
     1   Idade                             92780 non-null  int32   
     2   Hypertenso                        92780 non-null  category
     3   Cardiaco                          92780 non-null  category
     4   Historico_Fumante                 92780 non-null  object  
     5   Massa_Corporal                    92780 non-null  float64 
     6   Nivel_Medio_Glicose_Sangue        92780 non-null  float64 
     7   Nivel_Medio_Glicose_Sangue_Jejum  92780 non-null  int64   
     8   Diabetes                          92780 non-null  category
    dtypes: category(3), float64(2), int32(1), int64(1), object(2)
    memory usage: 4.2+ MB
    


```python

```


```python
# Verificando se existem valores nulos após os tratamentos no DataFrame
df.isnull().sum()
```




    Genero                              0
    Idade                               0
    Hypertenso                          0
    Cardiaco                            0
    Historico_Fumante                   0
    Massa_Corporal                      0
    Nivel_Medio_Glicose_Sangue          0
    Nivel_Medio_Glicose_Sangue_Jejum    0
    Diabetes                            0
    dtype: int64




```python
# Carregando as variaveis categoricas ordinais (OrdinalEncoding)
# variaveis_categoricas_ordinais = ['Hypertenso','Cardiaco']
# variaveis_categoricas_ordinais
```


```python
# Realizando o ordinal encoder das variaveis categoricas ordinais
# encoder = OrdinalEncoder()
# for var in variaveis_categoricas_ordinais:
    #df[var] = encoder.fit_transform(df[var])

#df.head()
```


```python

```


```python

```


```python
# Carregando as variaveis categoricas nominais (OneHotEncoding)
variaveis_categoricas_nominais = ['Genero','Historico_Fumante','Hypertenso','Cardiaco']
variaveis_categoricas_nominais
```




    ['Genero', 'Historico_Fumante', 'Hypertenso', 'Cardiaco']




```python
# One Hot Encoder das variaveis categoricas nominais
encoder = OneHotEncoder(sparse_output=False)
one_hot_encoded = encoder.fit_transform(df[variaveis_categoricas_nominais])
one_hot_df = pd.DataFrame(one_hot_encoded, columns=encoder.get_feature_names_out(variaveis_categoricas_nominais))
df = pd.concat([df, one_hot_df], axis=1)
df = df.drop(variaveis_categoricas_nominais, axis=1)

df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Idade</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Diabetes</th>
      <th>Genero_Feminino</th>
      <th>Genero_Masculino</th>
      <th>Historico_Fumante_Atualmente Fuma</th>
      <th>Historico_Fumante_Ex-fumante</th>
      <th>Historico_Fumante_Nunca Fumou</th>
      <th>Historico_Fumante_Sem informação</th>
      <th>Hypertenso_0</th>
      <th>Hypertenso_1</th>
      <th>Cardiaco_0</th>
      <th>Cardiaco_1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>80</td>
      <td>25.19</td>
      <td>6.6</td>
      <td>140</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>54</td>
      <td>27.32</td>
      <td>6.6</td>
      <td>80</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>28</td>
      <td>27.32</td>
      <td>5.7</td>
      <td>158</td>
      <td>0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>36</td>
      <td>23.45</td>
      <td>5.0</td>
      <td>155</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>76</td>
      <td>20.14</td>
      <td>4.8</td>
      <td>155</td>
      <td>0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>




```python

```


```python
# Separar variaveis preditoras e target
PREDITORAS = df.drop(['Diabetes'], axis = 1)
TARGET = df['Diabetes'].copy()
```


```python
# Visualizando as variáveis preditoras
PREDITORAS.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Idade</th>
      <th>Massa_Corporal</th>
      <th>Nivel_Medio_Glicose_Sangue</th>
      <th>Nivel_Medio_Glicose_Sangue_Jejum</th>
      <th>Genero_Feminino</th>
      <th>Genero_Masculino</th>
      <th>Historico_Fumante_Atualmente Fuma</th>
      <th>Historico_Fumante_Ex-fumante</th>
      <th>Historico_Fumante_Nunca Fumou</th>
      <th>Historico_Fumante_Sem informação</th>
      <th>Hypertenso_0</th>
      <th>Hypertenso_1</th>
      <th>Cardiaco_0</th>
      <th>Cardiaco_1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>80</td>
      <td>25.19</td>
      <td>6.6</td>
      <td>140</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>54</td>
      <td>27.32</td>
      <td>6.6</td>
      <td>80</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>28</td>
      <td>27.32</td>
      <td>5.7</td>
      <td>158</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>36</td>
      <td>23.45</td>
      <td>5.0</td>
      <td>155</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>76</td>
      <td>20.14</td>
      <td>4.8</td>
      <td>155</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Visualizando variavel alvo
TARGET.head()
```




    0    0
    1    0
    2    0
    3    0
    4    0
    Name: Diabetes, dtype: category
    Categories (2, int64): [0, 1]




```python
# Verificando o balanceamento da variável alvo
# 84.292 Não Possuem Diabetes
# 8.488 Possuem Diabetes
df['Diabetes'].value_counts()
```




    Diabetes
    0    84292
    1     8488
    Name: count, dtype: int64




```python

```


```python
# Atualizar a versão do pacote
#!pip install -U scikit-learn imbalanced-learn
```


```python
# Agora vamos balancear nossa variável alvo
# O Under Sampling reduz os dados da variavel com maior número de observações para igualar os dados

# Criando o objeto do balanceador
balanceador = RandomUnderSampler(random_state=42, sampling_strategy = 'majority')

# Aplicando o balanceador nas variáveis
PREDITORAS_BAL, TARGET_BAL = balanceador.fit_resample(PREDITORAS, TARGET)
```


```python

```


```python

```


```python
# Vamos avaliar se a alteração foi bem sucedida...
TARGET_BAL.value_counts()
```




    Diabetes
    0    8488
    1    8488
    Name: count, dtype: int64




```python
# Agora vamos separar os dados em Dados de Treino e Dados de Teste
# Utilizaremos 30% para dados de teste e 70% para dados de treino
X_treino, X_teste, Y_treino, Y_teste = train_test_split(PREDITORAS_BAL, TARGET_BAL, test_size = 0.3, random_state = 42)
```


```python
# Vamos aplicar a normalização dos dados
# Obs.: Não há necessidade de aplicar a normalização dos dados na variável target !!!

# Vamos criar o objeto Normalizados utilizando o MinMaxScaler do Scikit Learn
Normalizador = MinMaxScaler()

# Aplicamos o normalizador aos dados de treino. Aqui o algoritmo MinMaxScaler irá avaliar o conjunto de dados e transforma-los
X_treino_normalizados = Normalizador.fit_transform(X_treino)

# Aplicamos o padronizador aos dados de teste, como já foi treinado nos dados de treino aqui só aplicamos a transformação
X_teste_normalizados = Normalizador.transform(X_teste)
```


```python
# Construtor do Modelo
svm = SVC()

# Construção e treino do modelo
svm = svm.fit(X_treino_normalizados, Y_treino)
```


```python
# Previsões e Acuracia - Treino
previsoes = svm.predict(X_treino_normalizados)
accuracy_score(previsoes, Y_treino)
```




    0.881848018177228




```python
# Previsões e Acuracia - Teste
previsoes = svm.predict(X_teste_normalizados)
accuracy_score(previsoes, Y_teste)
```




    0.8816021990967995




```python

```


```python

```


```python

```


```python
# Construção do modelo
knn = KNeighborsClassifier()

# Construção e treino do modelo
knn = knn.fit(X_treino_normalizados, Y_treino)
```


```python
# Previsões e Acuracia - Treino
previsoes = knn.predict(X_treino_normalizados)
accuracy_score(previsoes, Y_treino)
```




    0.914668013127998




```python
# Previsões e Acuracia - Teste
previsoes = knn.predict(X_teste_normalizados)
accuracy_score(previsoes, Y_teste)
```




    0.8772825446691538




```python
  
```


```python

```


```python

```


```python
# Construtor do Modelo
clf = RandomForestClassifier()

# Construção e treino do modelo
clf = clf.fit(X_treino_normalizados, Y_treino)
```


```python
# Previsões e Acuracia - Treino
previsoes = clf.predict(X_treino_normalizados)
accuracy_score(previsoes, Y_treino)
```




    0.9994950770007573




```python
# Previsões e Acuracia - Teste
previsoes = clf.predict(X_teste_normalizados)
accuracy_score(previsoes, Y_teste)
```




    0.9022187315923818




```python

```


```python

```


```python

```


```python
# Cria o balanceador SMOTE
# Lá em cima, nós diminuimos os dados. Agora com SMOTE, nós vamos aumentar os dados
balanceador = SMOTE(random_state = 100)

# Aplica o balanceador
PREDITORAS_BAL, TARGET_BAL = balanceador.fit_resample(PREDITORAS, TARGET)
```


```python
# Vamos avaliar se a alteração foi bem sucedida...
TARGET_BAL.value_counts()
```




    Diabetes
    0    84292
    1    84292
    Name: count, dtype: int64




```python
# Agora vamos separar os dados em Dados de Treino e Dados de Teste
# Utilizaremos 30% para dados de teste e 70% para dados de treino
X_treino, X_teste, Y_treino, Y_teste = train_test_split(PREDITORAS_BAL, TARGET_BAL, test_size = 0.3, random_state = 42)
```


```python
# Vamos aplicar a normalização dos dados
# Obs.: Não há necessidade de aplicar a normalização dos dados na variável target !!!

# Vamos criar o objeto Normalizados utilizando o MinMaxScaler do Scikit Learn
Normalizador = MinMaxScaler()

# Aplicamos o normalizador aos dados de treino. Aqui o algoritmo MinMaxScaler irá avaliar o conjunto de dados e transforma-los
X_treino_normalizados = Normalizador.fit_transform(X_treino)

# Aplicamos o padronizador aos dados de teste, como já foi treinado nos dados de treino aqui só aplicamos a transformação
X_teste_normalizados = Normalizador.transform(X_teste)
```


```python
# Construtor do Modelo
svm = SVC()

# Construção e treino do modelo
svm = svm.fit(X_treino_normalizados, Y_treino)
```


```python
# Previsões e Acuracia - Treino
previsoes = svm.predict(X_treino_normalizados)
accuracy_score(previsoes, Y_treino)
```




    0.9408514676971053




```python
# Previsões e Acuracia - Teste
previsoes = svm.predict(X_teste_normalizados)
accuracy_score(previsoes, Y_teste)
```




    0.9409996836444163




```python

```


```python
# Construção do modelo
knn = KNeighborsClassifier()

# Construção e treino do modelo
knn = knn.fit(X_treino_normalizados, Y_treino)
```


```python
# Previsões e Acuracia - Treino
previsoes = knn.predict(X_treino_normalizados)
accuracy_score(previsoes, Y_treino)
```




    0.9723239102433733




```python
# Previsões e Acuracia - Teste
previsoes = knn.predict(X_teste_normalizados)
accuracy_score(previsoes, Y_teste)
```




    0.9570151850680164




```python

```


```python
# Construtor do Modelo
clf = RandomForestClassifier()

# Construção e treino do modelo
clf = clf.fit(X_treino_normalizados, Y_treino)
```


```python
# Previsões e Acuracia - Treino
previsoes = clf.predict(X_treino_normalizados)
accuracy_score(previsoes, Y_treino)
```




    0.9995593519083452




```python
# Previsões e Acuracia - Teste
previsoes = clf.predict(X_teste_normalizados)
accuracy_score(previsoes, Y_teste)
```




    0.9792787092692186




```python
# Importâncias das features
importancias = clf.feature_importances_

# Se você tem os nomes das colunas em X_treino_normalizados:
colunas = PREDITORAS.columns

# Cria DataFrame com ranking
df_importancia = pd.DataFrame({
    'Variavel': colunas,
    'Importancia': importancias
}).sort_values(by='Importancia', ascending=False)

df_importancia
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Variavel</th>
      <th>Importancia</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>Nivel_Medio_Glicose_Sangue</td>
      <td>0.316017</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Nivel_Medio_Glicose_Sangue_Jejum</td>
      <td>0.213098</td>
    </tr>
    <tr>
      <th>0</th>
      <td>Idade</td>
      <td>0.114061</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Historico_Fumante_Sem informação</td>
      <td>0.058652</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Massa_Corporal</td>
      <td>0.055120</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Hypertenso_1</td>
      <td>0.044995</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Hypertenso_0</td>
      <td>0.035155</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Historico_Fumante_Ex-fumante</td>
      <td>0.031664</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Genero_Feminino</td>
      <td>0.029731</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Historico_Fumante_Nunca Fumou</td>
      <td>0.029365</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Genero_Masculino</td>
      <td>0.028623</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Cardiaco_0</td>
      <td>0.017303</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Cardiaco_1</td>
      <td>0.013535</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Historico_Fumante_Atualmente Fuma</td>
      <td>0.012681</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(10,6))
plt.barh(df_importancia['Variavel'], df_importancia['Importancia'])
plt.gca().invert_yaxis()  # maior em cima
plt.xlabel("Importância")
plt.title("Importância das Variáveis – Random Forest")
plt.show()
```


    
![png](Projeto-previsao-diabetes-Victor-Tintel_files/Projeto-previsao-diabetes-Victor-Tintel_137_0.png)
    



```python
# Instalar esse pacote para geração do MarkDown
#!pip install nbconvert
```


```python
#!jupyter nbconvert --to markdown diabetes.ipynb
```


```python

```
