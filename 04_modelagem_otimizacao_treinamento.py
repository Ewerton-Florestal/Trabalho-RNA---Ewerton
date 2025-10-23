# --------------------------------------------------------------------------
# Passo 4: Treinar RNA RNA
# Autor original: Ewerton Souto Pinheiro
# Refatorado e comentado: Engenheiro de Software Sênior (IA)
# Objetivo: Treinar RNA para previsão de HT, com Optuna, validação cruzada,
#           visualização e métricas na escala real, salvando resultados.
# --------------------------------------------------------------------------

import sys
import traceback
from typing import Any, Dict
import os
import datetime

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -----------------------------
# CONFIGURAÇÃO E CONSTANTES
# -----------------------------

DATA_PATH = "data/dados_processados_para_rnateste.xlsx"
NORM_PARAMS_PATH = "data/norm_params.csv"
TARGET_COLUMN = "HT"

RANDOM_STATE = 123
TEST_SIZE = 0.3
VALIDATION_SPLIT_OF_TEMP = 0.5
K_FOLD = 5

OPTUNA_N_TRIALS = 50
OPTUNA_DIRECTION = "minimize"

TRIAL_EPOCHS = 150
FINAL_EPOCHS = 300
EARLY_STOPPING_PATIENCE = 15
FINAL_EARLY_STOPPING_PATIENCE = 25
BATCH_SIZE_OPTIONS = [32, 64, 128]

# -----------------------------
# MÉTRICAS
# -----------------------------

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).flatten(), np.asarray(y_pred).flatten()
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# -----------------------------
# FUNÇÕES DE PLOTAGEM
# -----------------------------

def plot_learning_curve(history, title: str, save_path: str = None):
    hist_df = pd.DataFrame(history.history)
    hist_df["epoch"] = history.epoch
    plt.figure(figsize=(12, 8))
    plt.plot(hist_df["epoch"], hist_df["loss"], label="Erro de Treino")
    plt.plot(hist_df["epoch"], hist_df["val_loss"], label="Erro de Validação")
    plt.title(title, fontsize=16)
    plt.xlabel("Época", fontsize=12)
    plt.ylabel("Erro (loss)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()

def plot_real_vs_predicted(y_real, y_pred, title: str):
    y_real, y_pred = np.asarray(y_real).flatten(), np.asarray(y_pred).flatten()
    plt.figure(figsize=(10, 6))
    plt.scatter(y_real, y_pred, alpha=0.6, label="Predições")
    min_val, max_val = min(y_real.min(), y_pred.min()), max(y_real.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", lw=2, label="y=x")
    plt.title(title, fontsize=16)
    plt.xlabel("Real", fontsize=12)
    plt.ylabel("Predito", fontsize=12)
    plt.legend()
    plt.grid(True)
    save_path = os.path.join("results/plots", f"{title.replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

# -----------------------------
# CARREGAMENTO DE DADOS
# -----------------------------

def load_data(path):
    try:
        return pd.read_excel(path)
    except Exception as e:
        print(f"❌ Erro ao carregar '{path}': {e}")
        raise

def load_normalization_params(path):
    try:
        df = pd.read_csv(path, index_col=0)
        return float(df["HT"].iloc[0]), float(df["HT"].iloc[1])
    except Exception as e:
        print(f"❌ Erro ao carregar parâmetros de normalização: {e}")
        raise

def split_features_target(df, target_column):
    X, y = df.drop(target_column, axis=1), df[target_column]
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=VALIDATION_SPLIT_OF_TEMP, random_state=RANDOM_STATE)
    return X_train, y_train, X_val, y_val, X_test, y_test

# -----------------------------
# CONSTRUÇÃO DO MODELO
# -----------------------------

def build_sequential_model(input_dim, params):
    model = keras.Sequential([layers.Input(shape=(input_dim,))])
    n_layers = int(params["n_layers"])
    activation = params["activation"]
    l1, l2 = float(params["l1"]), float(params["l2"])
    dropout_rate = float(params["dropout_rate"])
    for i in range(n_layers):
        units = int(params[f"n_units_l{i}"])
        model.add(layers.Dense(units, activation=activation, kernel_regularizer=regularizers.l1_l2(l1=l1, l2=l2)))
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1))
    return model

def get_optimizer_by_name(name, learning_rate):
    if name == "Adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    return tf.keras.optimizers.RMSprop(learning_rate=learning_rate)

# -----------------------------
# FUNÇÃO OBJECTIVE COM K-FOLD
# -----------------------------

def objective_factory(X_train, y_train):
    def objective(trial):
        try:
            keras.backend.clear_session()
            n_layers = trial.suggest_int("n_layers", 3, 5)
            activation = trial.suggest_categorical("activation", ["relu","elu","tanh","swish","gelu"])
            l1_reg = trial.suggest_float("l1", 1e-6, 1e-4, log=True)
            l2_reg = trial.suggest_float("l2", 1e-6, 1e-4, log=True)
            dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
            params = {"n_layers": n_layers, "activation": activation, "l1": l1_reg, "l2": l2_reg, "dropout_rate": dropout_rate}
            for i in range(n_layers):
                params[f"n_units_l{i}"] = trial.suggest_int(f"n_units_l{i}", 8, 15, log=True)
            learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
            optimizer_name = trial.suggest_categorical("optimizer", ["Adam"])
            batch_size = trial.suggest_categorical("batch_size", BATCH_SIZE_OPTIONS)

            kf = KFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
            val_losses = []
            for train_idx, val_idx in kf.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                model = build_sequential_model(X_train.shape[1], params)
                optimizer = get_optimizer_by_name(optimizer_name, learning_rate)
                model.compile(loss="mean_absolute_error", optimizer=optimizer)
                early_stopping = EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True, verbose=0)
                reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-6)
                history = model.fit(X_tr, y_tr, epochs=TRIAL_EPOCHS, batch_size=batch_size, validation_data=(X_val, y_val), verbose=0, callbacks=[early_stopping, reduce_lr])
                val_losses.append(min(history.history["val_loss"]))

            return np.mean(val_losses)
        except Exception:
            traceback.print_exc()
            raise optuna.exceptions.TrialPruned()
    return objective

# -----------------------------
# FLUXO PRINCIPAL
# -----------------------------

def main():
    os.makedirs("data/results/metrics", exist_ok=True)
    os.makedirs("data/results/params", exist_ok=True)
    os.makedirs("data/results/plots", exist_ok=True)

    df = load_data(DATA_PATH)
    X_train, y_train, X_val, y_val, X_test, y_test = split_features_target(df, TARGET_COLUMN)
    min_ht_real, max_ht_real = load_normalization_params(NORM_PARAMS_PATH)

    study = optuna.create_study(direction=OPTUNA_DIRECTION)
    study.optimize(objective_factory(X_train, y_train), n_trials=OPTUNA_N_TRIALS)
    best_params = study.best_params
    print("\n✅ Melhor conjunto de hiperparâmetros:")
    print(best_params)

    modelo_final = build_sequential_model(X_train.shape[1], best_params)
    optimizer_final = get_optimizer_by_name(best_params["optimizer"], best_params["learning_rate"])
    modelo_final.compile(loss="mean_absolute_error", optimizer=optimizer_final)

    final_early = EarlyStopping(monitor="val_loss", patience=FINAL_EARLY_STOPPING_PATIENCE, restore_best_weights=True, verbose=1)
    final_reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=10, min_lr=1e-7, verbose=1)
    batch_size_final = best_params.get("batch_size", 64)

    history_final = modelo_final.fit(X_train, y_train, epochs=FINAL_EPOCHS, batch_size=batch_size_final, validation_data=(X_val, y_val), verbose=1, callbacks=[final_early, final_reduce_lr])

    # Salvar curva de aprendizado
    param_str = "_".join([f"{k}-{v}" for k,v in best_params.items()])
    plot_path = os.path.join("data/results/plots", f"learning_curve_{param_str}.png")
    plot_learning_curve(history_final, title="Curva de Aprendizado Final Otimizada", save_path=plot_path)

    # Predições e desnormalização
    preds_train_real = modelo_final.predict(X_train).flatten() * (max_ht_real - min_ht_real) + min_ht_real
    preds_test_real = modelo_final.predict(X_test).flatten() * (max_ht_real - min_ht_real) + min_ht_real
    y_train_real = y_train * (max_ht_real - min_ht_real) + min_ht_real
    y_test_real = y_test * (max_ht_real - min_ht_real) + min_ht_real

    # Métricas
    metrics_dict = {
        "Treino": {
            "MAE": mean_absolute_error(y_train_real, preds_train_real),
            "RMSE": np.sqrt(mean_squared_error(y_train_real, preds_train_real)),
            "R2": r2_score(y_train_real, preds_train_real),
            "MAPE": mean_absolute_percentage_error(y_train_real, preds_train_real)
        },
        "Teste": {
            "MAE": mean_absolute_error(y_test_real, preds_test_real),
            "RMSE": np.sqrt(mean_squared_error(y_test_real, preds_test_real)),
            "R2": r2_score(y_test_real, preds_test_real),
            "MAPE": mean_absolute_percentage_error(y_test_real, preds_test_real)
        }
    }
    metrics_df = pd.DataFrame(metrics_dict)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_df.to_excel(f"data/results/metrics/metrics_{timestamp}.xlsx", index=True)
    
    # Salvar melhores hiperparâmetros em XLSX
    pd.DataFrame([best_params]).to_excel(f"data/results/params/best_params_{timestamp}.xlsx", index=False)

    print("\n✅ Métricas e hiperparâmetros salvos com timestamp:", timestamp)
    plot_real_vs_predicted(y_test_real, preds_test_real, title=f"Reais_vs_Preditos_{timestamp}")

if __name__ == "__main__":
    main()
