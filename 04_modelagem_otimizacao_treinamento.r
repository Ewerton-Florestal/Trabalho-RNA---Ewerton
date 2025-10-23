# ==========================================================================
# Passo 4: RNA ÚNICA COM H2O
# Autor: werton Pinheiro
# --------------------------------------------------------------------------
# Objetivo: Treinar uma única Rede Neural Artificial (RNA) no H2O, 
#           com parâmetros robustos, regularização adequada e early stopping.
# ==========================================================================

# ---- Seção 0: Carregamento de Pacotes ----
suppressMessages({
  library(h2o)       # Framework de aprendizado de máquina de alta performance
  library(readxl)    # Leitura de planilhas Excel
  library(dplyr)     # Manipulação de dados
  library(Metrics)   # Cálculo de MAE, RMSE, etc.
  library(ggplot2)   # Visualização profissional
  library(tidyr)     # Transformação de dados para formato longo
})

# ---- Seção 1: Inicialização do Cluster H2O ----
cat("🚀 Inicializando cluster H2O...\n")
h2o.init(nthreads = -1, max_mem_size = "4g")
h2o.no_progress()
set.seed(123)

# ---- Seção 2: Carregamento dos Dados e Parâmetros ----
cat("\n📂 Carregando dados pré-processados...\n")
if (!file.exists("data/dados_processados_para_rnateste.xlsx")) {
  stop("❌ Arquivo 'data/dados_processados_para_rna.xlsx' não encontrado. Execute o pré-processamento primeiro.")
}

dados_df <- read_excel("data/dados_processados_para_rnateste.xlsx") %>% as.data.frame()

View(dados_df)

# --- Parâmetros de normalização da variável HT ---
cat("🧠 Carregando parâmetros de normalização de 'HT'...\n")
if (!file.exists("models/norm_params.csv")) {
  stop("❌ Parâmetros de normalização não encontrados em 'models/norm_params.csv'.")
}

params_df <- read.csv("models/norm_params.csv", row.names = 1)
min_ht_real <- params_df["1", "HT"]
max_ht_real <- params_df["2", "HT"]
cat(sprintf("✅ HT - Min: %.2f | Max: %.2f\n", min_ht_real, max_ht_real))

# ---- Seção 3: Conversão e Divisão dos Dados ----
cat("\n🔄 Convertendo dados para H2OFrame e dividindo conjuntos...\n")

dados_h2o <- as.h2o(dados_df)
splits <- h2o.splitFrame(dados_h2o, ratios = c(0.7, 0.15), seed = 123)

treino_h2o    <- splits[[1]]
validacao_h2o <- splits[[2]]
teste_h2o     <- splits[[3]]

cat(sprintf("📊 Tamanho dos conjuntos -> Treino: %d | Validação: %d | Teste: %d\n",
            nrow(treino_h2o), nrow(validacao_h2o), nrow(teste_h2o)))

y <- "HT"
x <- setdiff(names(dados_h2o), y)

# ---- Seção 4: Treinamento do Modelo ----
cat("\n🧩 Iniciando treinamento do modelo otimizado...\n")

inicio_tempo <- Sys.time()

modelo_h2o <- h2o.deeplearning(
  x = x, y = y,
  training_frame = treino_h2o,
  validation_frame = validacao_h2o,
  nfolds = 10,
  activation = "RectifierWithDropout",
  hidden = c(8, 8),
  epochs = 200,
  stopping_rounds = 20,
  stopping_metric = "MAE",
  stopping_tolerance = 1e-4,
  l2 = 7.666e-06,
  l1 = 2.880e-06,
  input_dropout_ratio = 0.10,
  hidden_dropout_ratios = c(0.10, 0.10),
  mini_batch_size = 32,
  momentum_start = 0.5,
  momentum_ramp = 1e6,
  momentum_stable = 0.99,
  reproducible = TRUE,
  seed = 123
)

cat("✅ Modelo treinado com sucesso!\n")
print(modelo_h2o)

# ---- Seção 4.5: Curva de Aprendizado ----
cat("\n📈 Gerando curva de aprendizado...\n")

scoring_history <- as.data.frame(h2o.scoreHistory(modelo_h2o)) %>%
  select(epochs, training_mae, validation_mae) %>%
  rename(Treino = training_mae, Validação = validation_mae) %>%
  pivot_longer(cols = c("Treino", "Validação"), names_to = "Conjunto", values_to = "MAE")

ggplot(scoring_history, aes(x = epochs, y = MAE, color = Conjunto)) +
  geom_line(size = 1.2) +
  geom_point(size = 2) +
  scale_color_manual(values = c("Treino" = "#1E88E5", "Validação" = "#FFA726")) +
  labs(title = "Curva de Aprendizado da RNA (H2O)", x = "Época", y = "MAE") +
  theme_minimal(base_size = 14) +
  theme(legend.position = "top")

# ---- Seção 5: Avaliação e Transformação Inversa ----
cat("\n🔍 Avaliando modelo nos conjuntos de treino e teste...\n")

# Função para retornar à escala original
converter_real <- function(y_norm, min, max) (y_norm * (max - min)) + min

# Predições (em escala normalizada)
pred_treino <- as.data.frame(h2o.predict(modelo_h2o, treino_h2o))
pred_teste  <- as.data.frame(h2o.predict(modelo_h2o, teste_h2o))

# Extrair as variáveis-alvo dos conjuntos de treino e teste
y_treino_norm <- as.data.frame(treino_h2o[, y])[[1]]
y_teste_norm  <- as.data.frame(teste_h2o[, y])[[1]]

# Converter para escala real
y_treino_real    <- converter_real(y_treino_norm, min_ht_real, max_ht_real)
y_teste_real     <- converter_real(y_teste_norm,  min_ht_real, max_ht_real)
pred_treino_real <- converter_real(pred_treino$predict, min_ht_real, max_ht_real)
pred_teste_real  <- converter_real(pred_teste$predict,  min_ht_real, max_ht_real)

# Remover possíveis NA (segurança extra)
valido_treino <- complete.cases(y_treino_real, pred_treino_real)
valido_teste  <- complete.cases(y_teste_real, pred_teste_real)

y_treino_real <- y_treino_real[valido_treino]
pred_treino_real <- pred_treino_real[valido_treino]

y_teste_real <- y_teste_real[valido_teste]
pred_teste_real <- pred_teste_real[valido_teste]

cat("✅ Predições revertidas para a escala real com sucesso.\n")

# ---- Seção 6: Métricas de Desempenho ----
metricas <- function(y, yhat) {
  y <- as.numeric(y)
  yhat <- as.numeric(yhat)
  list(
    MAE  = mae(y, yhat),
    RMSE = rmse(y, yhat),
    R2   = 1 - sum((y - yhat)^2) / sum((y - mean(y))^2)
  )
}

m_treino <- metricas(y_treino_real, pred_treino_real)
m_teste  <- metricas(y_teste_real,  pred_teste_real)

cat("\n📊 MÉTRICAS NA ESCALA REAL\n")
cat("---------------------------------------------------------\n")
cat(sprintf("MAE   | Treino: %.3f m | Teste: %.3f m\n", m_treino$MAE, m_teste$MAE))
cat(sprintf("RMSE  | Treino: %.3f m | Teste: %.3f m\n", m_treino$RMSE, m_teste$RMSE))
cat(sprintf("R²    | Treino: %.4f   | Teste: %.4f\n", m_treino$R2, m_teste$R2))
cat("---------------------------------------------------------\n")

# ---- Seção 8: Importância das Variáveis ----
cat("\n🌿 Importância das variáveis no modelo:\n")
importancia_vars <- h2o.varimp(modelo_h2o)
print(head(importancia_vars, 15))
print(h2o.varimp_plot(modelo_h2o, num_of_features = 20))

# ---- Seção 8: Finalização ----
tempo_execucao <- Sys.time() - inicio_tempo
cat(sprintf("\n⏱️ Tempo total de execução: %.2f minutos\n", as.numeric(tempo_execucao, units = "mins")))

cat("\n🧹 Encerrando sessão H2O e liberando memória...\n")
h2o.shutdown(prompt = FALSE)

cat("\n✅ Fim do Script - Execução concluída com sucesso!\n")
'