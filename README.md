# 🌲 Modelagem Hipsométrica para Espécies Florestais do Mato Grosso usando IA

## 📖 Descrição
Este projeto apresenta um pipeline completo de ciência de dados para o desenvolvimento de um modelo preditivo de altura de árvores a partir de dados do Inventário Florestal Nacional (IFN) para o estado de Mato Grosso. O estudo foca nas 10 espécies florestais mais frequentes, utilizando uma Rede Neural Artificial (RNA) para modelar as relações hipsométricas complexas, que são fundamentais para o manejo florestal.

O fluxo de trabalho abrange desde a seleção e filtragem inicial dos dados, passando por uma análise exploratória detalhada, pré-processamento (incluindo *one-hot encoding* e normalização) até a otimização de hiperparâmetros, treinamento e avaliação do modelo final.

## 🧠 Objetivos
* **Filtragem e Seleção:** Processar dados brutos do IFN para isolar variáveis dendrométricas e taxonômicas relevantes das 10 espécies de maior ocorrência.
* **Análise Exploratória (AED):** Investigar a distribuição dos dados, identificar correlações entre variáveis e visualizar padrões para guiar a etapa de modelagem.
* **Pré-processamento de Dados:** Preparar o conjunto de dados para a modelagem, aplicando técnicas de normalização e codificação de variáveis categóricas para garantir a performance do modelo.
* **Desenvolvimento de Modelo Preditivo:** Implementar, treinar e otimizar uma Rede Neural Artificial para estimar a altura totalmdas árvores com alta acurácia.
* **Avaliação de Desempenho:** Mensurar a precisão do modelo final utilizando métricas estatísticas padrão (R², RMSE, MAE) na escala real (metros).

## ⚙️ Tecnologias Utilizadas
Este projeto utiliza um ecossistema de ferramentas tanto em R quanto em Python, aproveitando o melhor de cada ambiente para diferentes etapas do pipeline.

* **Linguagem:** R e Python
* **Análise e Pré-processamento (R):**
    * `dplyr`: Manipulação e transformação de dados.
    * `caret`: Funções para pré-processamento, como normalização e *one-hot encoding*.
    * `openxlsx` / `readxl`: Leitura e escrita de arquivos Excel.
    * `ggplot2`: Criação de visualizações de dados estáticas e de alta qualidade.
    * `corrplot`: Visualização de matrizes de correlação.
* **Modelagem (Python):**
    * `TensorFlow` / `Keras`: Construção e treinamento da Rede Neural Artificial.
    * `Optuna`: Framework para otimização automática de hiperparâmetros.
    * `Scikit-learn`: Divisão de dados e cálculo de métricas de avaliação.
    * `Pandas` / `NumPy`: Manipulação de dados e operações numéricas.
    * `Matplotlib`: Geração de gráficos de aprendizado e dispersão.
* **Modelagem Alternativa (R):**
    * `h2o`: Framework de Machine Learning escalável para treinamento do modelo.

## 📂 Estrutura do Repositório
O projeto é organizado em scripts sequenciais, onde a saída de um passo serve como entrada para o seguinte.

```bash
/
├── data/                             # Contém os datasets brutos, intermediários e processados
│   ├── ifn_MTteste.xlsx              # Dados brutos do IFN (input inicial)
│   ├── ifn_MT_top10_especiesteste.xlsx # Dados filtrados com as 10 espécies
│   ├── ifn_MT_top10_especies_limposteste.xlsx # Dados após limpeza na AED
│   ├── dados_processados_para_rnateste.xlsx # Dataset final, normalizado e pronto para modelagem
│   └── norm_params.csv               # Parâmetros (min/max) da normalização para a variável alvo
├── img/                              # Gráficos e visualizações gerados na Análise Exploratória
├── results/                          # Saídas do modelo (métricas, plots, hiperparâmetros)
│   ├── metrics/                      # Métricas de desempenho salvas em .xlsx
│   ├── params/                       # Melhores hiperparâmetros salvos em .xlsx
│   └── plots/                        # Gráficos de aprendizado e dispersão do modelo final
├── 01_selecao_variaveis_filtragem_especies.r # Script 1: Filtragem inicial de dados e espécies
├── 02_analise_exploratoria_dados.r   # Script 2: Análise exploratória e visualização
├── 03_pre_processamento_dados.r      # Script 3: Preparação final dos dados para modelagem
├── 04_modelagem_otimizacao_treinamento.py # Script 4: Otimização (Optuna) e treinamento da RNA (TensorFlow)
└── 04_modelagem_otimizacao_treinamento.r  # Script 4 (Alternativa): Treinamento da RNA com H2O
```



## 🚀 Como Executar o Projeto

**1. Pré-requisitos:**

* Ter R e RStudio (ou outro IDE) instalados.
* Ter Python 3.8+ e `pip` instalados.

**2. Clone o repositório:**

git clone https://github.com/Ewerton-Florestal/Trabalho-RNA---Ewerton

cd Trabalho-RNA---Ewerton


**3. Configure o ambiente R:**

Abra um console R e instale as bibliotecas necessárias:

install.packages(c("openxlsx", "readxl", "dplyr", "caret", "ggplot2", "corrplot", "vcd", "h2o", "Metrics", "tidyr"))


**4. Configure o ambiente Python:**

É recomendado usar um ambiente virtual.

# Crie e ative o ambiente virtual

python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate

# Instale as dependência

pip install tensorflow pandas numpy scikit-learn matplotlib optuna openpyxl


**5. Execute os scripts em ordem:**

Execute os scripts na sequência numérica para reproduzir todo o pipeline:

R - script 01_selecao_variaveis_filtragem_especies.r

R - script 02_analise_exploratoria_dados.r

R - script 03_pre_processamento_dados.r

python - 04_modelagem_otimizacao_treinamento.py (para a versão com TensorFlow e Optuna)

OU R - script 04_modelagem_otimizacao_treinamento.r (para a versão com H2O)

## 📊 Resultados

O resultado final é um modelo de rede neural otimizado, capaz de prever a altura das árvores com base em suas características. O desempenho do modelo é avaliado na escala real (metros), e as principais métricas de saída são:

**Coeficiente de Determinação (R²):** Indica a proporção da variância na altura que é previsível a partir das variáveis independentes.

**Raiz do Erro Quadrático Médio (RMSE):** Representa o desvio padrão dos resíduos (erros de predição) em metros.

**Erro Absoluto Médio (MAE):** Representa a média da magnitude dos erros de predição, também em metros.

O script de treinamento em Python salva os resultados detalhados, incluindo as métricas de treino/teste, gráficos de aprendizado e os melhores hiperparâmetros encontrados, na pasta results/.

## 📚 Referências

Fonte de Dados: Os dados utilizados neste projeto são derivados do Inventário Florestal Nacional (IFN) - Brasil.

## 👨‍💻 Autor

Ewerton Pinheiro 

Engenheiro Florestal | Mestrando em Melhoramento Florestal e Inteligência Artificial

## 📧 Contato: 

**Email:** (ewertonsoutopinheiro@gmail.com)

## 🪪 Licença

Este projeto é distribuído sob a licença MIT.
