# ==========================================================================
# PASSO 3: PRÉ-PROCESSAMENTO E PREPARAÇÃO DOS DADOS 
# Autor: Ewerton Pinheiro
# Objetivo: Ler dados, aplicar codificação e normalização, e salvar
#           parâmetros de pré-processamento para uso futuro.
# ==========================================================================

# ---- Seção 0: Carregamento de Pacotes ----
cat("🚀 Iniciando o processo de pré-processamento...\n")

suppressPackageStartupMessages({
  library(readxl)   # Leitura de arquivos Excel (.xlsx)
  library(dplyr)    # Manipulação e transformação de dados
  library(caret)    # Pré-processamento (normalização, dummyVars)
  library(openxlsx) # Escrita de arquivos Excel (.xlsx)
})

set.seed(123) # Reprodutibilidade

# ---- Seção 1: Carregamento dos Dados ----
cat("📂 Lendo arquivo de dados...\n")

arquivo_entrada <- "data/ifn_MT_top10_especies_limposteste.xlsx"
stopifnot(file.exists(arquivo_entrada)) # Verifica se o arquivo existe

dados_originais <- read_excel(arquivo_entrada, sheet = 1)
dados_proc <- as.data.frame(dados_originais)

cat("✅ Dados carregados com sucesso!\n")
cat("\n🧩 Estrutura do dataset:\n")
str(dados_proc)

# ---- Seção 2: Tratamento de Valores Ausentes ----
cat("\n🧹 Verificando valores ausentes...\n")
total_na <- sum(is.na(dados_proc))
if (total_na > 0) {
  cat(paste0("⚠️ Foram encontrados ", total_na, " valores ausentes. Linhas removidas.\n"))
  dados_proc <- na.omit(dados_proc)
} else {
  cat("✅ Nenhum valor ausente encontrado.\n")
}

# ---- Seção 3: Identificação Automática dos Tipos de Variáveis ----
cat("\n🔍 Identificando tipos de variáveis...\n")
stopifnot("HT" %in% names(dados_proc)) # Garante que a variável alvo existe

altura_alvo <- dados_proc$HT
preditoras <- select(dados_proc, -HT)

colunas_numericas <- names(select_if(preditoras, is.numeric))
colunas_categoricas <- names(select_if(preditoras, function(x) is.character(x) || is.factor(x)))

cat("📊 Numéricas detectadas:", paste(colunas_numericas, collapse = ", "), "\n")
cat("🔤 Categóricas detectadas:", paste(colunas_categoricas, collapse = ", "), "\n")

# ---- Seção 4: One-Hot Encoding ----
cat("\n🎯 Aplicando One-Hot Encoding...\n")

if (length(colunas_categoricas) > 0) {
  preditoras_categoricas <- preditoras[, colunas_categoricas, drop = FALSE] %>% 
    mutate(across(where(is.character), as.factor))
  
  modelo_dummies <- dummyVars(~ ., data = preditoras_categoricas)
  preditoras_dummy <- as.data.frame(predict(modelo_dummies, newdata = preditoras_categoricas))
  cat("✅ One-Hot Encoding concluído (", ncol(preditoras_dummy), " novas colunas geradas).\n")
} else {
  cat("⚠️ Nenhuma variável categórica encontrada.\n")
  preditoras_dummy <- data.frame()
}

# ---- Seção 5: Normalização ----
cat("\n⚙️ Aplicando normalização (escala 0–1)...\n")

dados_para_normalizar <- cbind(preditoras[, colunas_numericas, drop = FALSE], HT = altura_alvo)
if (ncol(dados_para_normalizar) > 0) {
  modelo_norm <- preProcess(dados_para_normalizar, method = c("range"))
  dados_normalizados <- predict(modelo_norm, dados_para_normalizar)
  preditoras_norm <- dados_normalizados[, setdiff(names(dados_normalizados), "HT"), drop = FALSE]
  HT_norm <- dados_normalizados$HT
  cat("✅ Normalização concluída.\n")
} else {
  cat("⚠️ Nenhuma variável numérica disponível para normalização.\n")
  modelo_norm <- NULL
  preditoras_norm <- data.frame()
  HT_norm <- altura_alvo
}

# ---- Seção 6: Montagem do Dataset Final ----
cat("\n📦 Combinando preditoras e variável alvo...\n")

dados_final <- cbind(HT = HT_norm, preditoras_norm, preditoras_dummy)
cat("📏 Dimensões finais:", paste(dim(dados_final), collapse = " x "), "\n")

# ---- Seção 7: Salvando Dataset Final ----
cat("\n💾 Salvando conjunto de dados pré-processado...\n")

if (!dir.exists("data")) dir.create("data")
arquivo_saida <- "data/dados_processados_para_rnateste.xlsx"
write.xlsx(dados_final, arquivo_saida, rowNames = FALSE)
cat("✅ Dataset salvo em:", arquivo_saida, "\n")

# ---- Seção 8: Salvando Parâmetros de Normalização ----
cat("\n🧠 Salvando parâmetros de normalização...\n")

if (!dir.exists("data")) dir.create("data")

if (!is.null(modelo_norm)) {
  parametros_normalizacao <- as.data.frame(modelo_norm$ranges)
  write.csv(parametros_normalizacao, file = "data/norm_params.csv", row.names = TRUE)
  cat("  - Parâmetros salvos em 'data/norm_params.csv'\n")
} else {
  cat("⚠️ Nenhum modelo de normalização foi gerado.\n")
}

cat("\n✅ Pré-processamento concluído com sucesso!\n")
cat("📁 Arquivos salvos em: /data \n")

# ---- Fim do Script ----
