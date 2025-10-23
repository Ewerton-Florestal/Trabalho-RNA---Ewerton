# ==========================================================================
# PASSO 2: ANÁLISE EXPLORATÓRIA DE DADOS (AED)
# Autor: Ewerton Pinheiro
# Objetivo: Entender as características, padrões e relações nos dados.
# ==========================================================================

# ---- Seção 0: Carregamento de Pacotes ----
# Cada pacote cumpre um papel específico na análise
library(ggplot2)    # Criação de gráficos e visualizações
library(corrplot)   # Gráficos de correlação entre variáveis numéricas
library(dplyr)      # Manipulação e filtragem de dados
library(openxlsx)   # Leitura e escrita de arquivos Excel
library(vcd)        # Análises de associação entre variáveis categóricas

# Garante que os resultados sejam reprodutíveis
set.seed(123)

# ---- Seção 1: Carregamento e Inspeção Inicial dos Dados ----
cat("📂 Carregando e inspecionando os dados...\n")

# Lê o arquivo Excel (ajuste o caminho se necessário)
dados <- read.xlsx("data/ifn_MT_top10_especiesteste.xlsx")

# Visualiza as primeiras linhas
cat("\n📋 Primeiras linhas dos dados:\n")
print(head(dados))

# Resumo estatístico geral
cat("\n📊 Resumo estatístico:\n")
print(summary(dados))

# Estrutura do dataset (tipos de variáveis)
cat("\n🧩 Estrutura dos dados:\n")
str(dados)

# ---- Seção 2: Análise da Variável Resposta (Altura) ----
cat("\n📈 Analisando a distribuição da variável resposta (Altura)...\n")

# Histograma da variável de interesse (HT)
grafico_hist_altura <- ggplot(dados, aes(x = HT)) +
  geom_histogram(bins = 30, fill = "#006400", color = "white", alpha = 0.8) +
  labs(
    title = "Distribuição de Frequência das Alturas",
    x = "Altura (m)",
    y = "Frequência"
  ) +
  theme_minimal()
  ggsave(
  filename = "img/histograma_altura.png",  # nome do arquivo
  plot = grafico_hist_altura,          # objeto do gráfico
  width = 8,                           # largura em polegadas
  height = 6,                          # altura em polegadas
  dpi = 300,                            # resolução
  bg= "white"                           # fundo branco
)
print(grafico_hist_altura)

# Boxplot para identificação visual de outliers
grafico_boxplot_ht <- ggplot(dados, aes(y = HT)) +
  geom_boxplot(fill = "#4682B4", alpha = 0.7) +
  labs(
    title = "Boxplot da Altura (HT) - Identificação de Outliers",
    y = "Altura (m)"
  ) +
  theme_minimal()
  ggsave(
  filename = "img/boxplot_altura.png",  # nome do arquivo
  plot = grafico_boxplot_ht,          # objeto do gráfico
  width = 8,                           # largura em polegadas
  height = 6,                          # altura em polegadas
  dpi = 300,                            # resolução
  bg= "white"                           # fundo branco
)
print(grafico_boxplot_ht)

# ---- Seção 3: Relações entre Variáveis Numéricas ----
cat("\n🔗 Calculando e visualizando correlações entre variáveis numéricas...\n")

# Seleciona apenas as colunas numéricas
dados_numericos <- select_if(dados, is.numeric)

# Calcula a matriz de correlação (ignorando valores ausentes)
matriz_cor <- cor(dados_numericos, use = "complete.obs")

# Exibe matriz arredondada
cat("\n📉 Matriz de Correlação:\n")
print(round(matriz_cor, 2))

# Visualiza graficamente a matriz de correlação
corrplot(
  matriz_cor, method = "color", type = "upper", order = "hclust",
  addCoef.col = "black", tl.col = "black", tl.srt = 45,
  sig.level = 0.01, insig = "blank"
)

# Dispersão entre DAP e HT para observar tendência linear
grafico_dispersao <- ggplot(dados, aes(x = DAP, y = HT)) +
  geom_point(aes(color = scientificName), alpha = 0.6) +
  geom_smooth(method = "lm", color = "black", se = FALSE) +
  labs(
    title = "Relação entre Altura e DAP",
    x = "DAP (cm)",
    y = "Altura (m)"
  ) +
  theme_minimal()
  ggsave(
  filename = "img/dispersao.png",  # nome do arquivo
  plot = grafico_dispersao,          # objeto do gráfico
  width = 8,                           # largura em polegadas
  height = 6,                          # altura em polegadas
  dpi = 300,                            # resolução
  bg= "white"                           # fundo branco
)
print(grafico_dispersao)

# ---- Seção 4: Relações entre Variáveis Categóricas ----
cat("\n📊 Analisando associações entre variáveis categóricas e a variável resposta...\n")

# Boxplot da altura por espécie
grafico_boxplot_especie <- ggplot(
  dados,
  aes(x = reorder(scientificName, HT, median), y = HT, fill = scientificName)
) +
  geom_boxplot() +
  labs(
    title = "Distribuição da Altura por Espécie",
    x = "Espécie",
    y = "Altura (m)"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "none"
  )
  ggsave(
  filename = "img/boxplot_especie.png",  # nome do arquivo
  plot = grafico_boxplot_especie,          # objeto do gráfico
  width = 8,                           # largura em polegadas
  height = 6,                          # altura em polegadas
  dpi = 300,                            # resolução
  bg= "white"                           # fundo branco
)
print(grafico_boxplot_especie)

# ---- Cálculo de associação entre variáveis categóricas ----
dados_categoricos <- select_if(dados, is.character)

if (ncol(dados_categoricos) > 1) {
  cat("\n🧮 Calculando Cramér's V entre variáveis categóricas...\n")
  
  categorias <- names(dados_categoricos)
  matriz_cramer <- matrix(NA, nrow = length(categorias), ncol = length(categorias),
                          dimnames = list(categorias, categorias))
  
  for (i in seq_along(categorias)) {
    for (j in seq_along(categorias)) {
      if (i != j) {
        tabela <- table(dados_categoricos[[i]], dados_categoricos[[j]])
        matriz_cramer[i, j] <- assocstats(tabela)$cramer
      } else {
        matriz_cramer[i, j] <- 1
      }
    }
  }
  
  cat("\n🔢 Matriz de Associação (Cramér's V):\n")
  print(round(matriz_cramer, 2))
  
} else {
  cat("⚠️ Não há variáveis categóricas suficientes para calcular associação.\n")
}

# ---- Seção 5: Limpeza e Exportação dos Dados ----
cat("\n🧹 Removendo variáveis altamente correlacionadas e salvando dados limpos...\n")

# Remove variáveis redundantes
dados_limpos <- dados %>%
  select(-family, -genus, -id_FFB)

# Visualiza os dados finais
cat("\n📄 Primeiras linhas dos dados limpos:\n")
print(head(dados_limpos))

# Salva o arquivo limpo para modelagem futura
write.xlsx(dados_limpos, "data/ifn_MT_top10_especies_limposteste.xlsx")

cat("\n✅ Análise Exploratória finalizada com sucesso!\n")

# ---- Fim do Script ----
