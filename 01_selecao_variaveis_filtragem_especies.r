# ==========================================================================
# PASSO 1: Seleção Inicial de Features e Filtragem das Espécies mais Frequentes
# Autor: Ewerton Pinheiro
# Objetivo: Ler planilha Excel, selecionar variáveis relevantes e filtrar
#           as 10 espécies mais frequentes
# ==========================================================================

# ---- Seção 0: Carregamento de Pacotes ----
library(openxlsx)  # Leitura e escrita de arquivos Excel (.xlsx)

# ---- Seção 1: Carregamento dos Dados ----
cat("📂 Carregando dados do arquivo Excel...\n")

dados <- read.xlsx("data/ifn_MTteste.xlsx")  # Carrega arquivo Excel para data frame

cat("\n🧩 Nomes das colunas disponíveis no dataset:\n")
print(colnames(dados))

# ---- Seção 2: Seleção das Variáveis de Interesse ----
cat("\n🎯 Selecionando variáveis relevantes...\n")

colunas_selecionadas <- c(
  "mun",           # Município
  "lon_pc",        # Longitude
  "lat_pc",        # Latitude
  "DAP",           # Diâmetro à altura do peito
  "SA",            # Sanidade do indivíduo
  "QF",            # Qualidade do fuste
  "PS",            # Posição sociológica
  "AFF",           # Árvore fora da floresta
  "HT",            # Altura total
  "PL",            # Presença de Lianas
  "id_FFB",        # Identificador do táxon
  "family",        # Família
  "genus",         # Gênero
  "scientificName" # Nome científico da espécie
)

# Seleciona apenas as colunas escolhidas
dados_selecionados <- dados[, colunas_selecionadas]

# View(dados_selecionados) # Apenas para conferência interativa

# ---- Seção 3: Filtragem das 10 Espécies Mais Frequentes ----
cat("\n🔍 Identificando as 10 espécies mais frequentes...\n")

# Calcula frequência das espécies
frequencia_especies <- table(dados_selecionados$scientificName)

# Seleciona top 10 espécies
top_10_especies <- names(sort(frequencia_especies, decreasing = TRUE)[1:10])

# Filtra dataset apenas com as 10 espécies mais frequentes
dados_filtrados <- subset(dados_selecionados, scientificName %in% top_10_especies)

# Mostra contagem de cada espécie filtrada
cat("\n📊 Contagem das espécies selecionadas:\n")
print(table(dados_filtrados$scientificName))

# ---- Seção 4: Exportação dos Dados Filtrados ----
cat("\n💾 Salvando dataset filtrado para Excel...\n")

write.xlsx(dados_filtrados, "data/ifn_MT_top10_especiesteste.xlsx", row.names = FALSE)

cat("\n✅ Dataset filtrado salvo com sucesso!\n")

# ---- Fim do Script ----
