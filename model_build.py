# %% Kütüphaneler ve Ön Ayarlar
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
plt.style.use("fivethirtyeight")

SAVE_DIR   = "saved_models"
PICKLE_DIR = "tokenized_data"
PLOT_DIR   = "plots"

for d in [SAVE_DIR, PICKLE_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)


# %% PART 1 ─  BiLSTM + Attention
print("\n" + "═"*70)
print("  PART 1 ─  BiLSTM + Attention")
print("═"*70)

import tensorflow as tf
from keras.datasets import imdb
from keras.preprocessing.sequence import pad_sequences
from keras.models import Model
from keras.layers import (
    Input, Embedding, Bidirectional, LSTM, Dense, Dropout,
    SpatialDropout1D, LayerNormalization, Layer
)
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from keras.optimizers import Adam



from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import torch
import lightgbm as lgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split as sk_split

MAX_FEATURES = 20_000
MAXLEN       = 150       
EMBED_DIM    = 64       
LSTM_UNITS   = 32        
DROPOUT_RATE = 0.3
LR           = 3e-4
BATCH_SIZE   = 128       
EPOCHS       = 15


# %% Veri Seti
print("\n[1/5] IMDB verisi yükleniyor…")
(x_train_raw, y_train), (x_test_raw, y_test) = imdb.load_data(num_words=MAX_FEATURES)

x_train_p = pad_sequences(x_train_raw, maxlen=MAXLEN, padding="pre", truncating="pre")
x_test_p  = pad_sequences(x_test_raw,  maxlen=MAXLEN, padding="pre", truncating="pre")
print(f"  Train: {x_train_p.shape} | Test: {x_test_p.shape}")


# %% Attention Katmanı
class BahdanauAttention(Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.W = Dense(units)
        self.V = Dense(1)

    def call(self, enc_out):
        score   = self.V(tf.nn.tanh(self.W(enc_out)))
        weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(weights * enc_out, axis=1)
        return context

    def get_config(self):
        return super().get_config()


# %% Model —  BiLSTM, recurrent_dropout=0
def build_fast_bilstm(vocab_size=MAX_FEATURES, embed_dim=EMBED_DIM,
                      maxlen=MAXLEN, units=LSTM_UNITS, dropout=DROPOUT_RATE):
    inp = Input(shape=(maxlen,))
    x   = Embedding(vocab_size, embed_dim, input_length=maxlen)(inp)
    x   = SpatialDropout1D(dropout)(x)
    x   = LayerNormalization()(x)
    x   = Bidirectional(LSTM(units, return_sequences=True))(x)
    x   = Dropout(dropout)(x)
    ctx = BahdanauAttention(units=32)(x)
    x   = Dense(32, activation="relu")(ctx)
    x   = Dropout(dropout)(x)
    out = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(LR), loss="binary_crossentropy", metrics=["accuracy"])
    return model

print("[2/5] Model oluşturuluyor…")
model_p1 = build_fast_bilstm()
model_p1.summary()

ckpt_path_p1 = os.path.join(SAVE_DIR, "bilstm_attention_best.keras")
callbacks_p1 = [
    EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ModelCheckpoint(ckpt_path_p1, monitor="val_accuracy", save_best_only=True, verbose=1)
]

print("[3/5] Eğitim…")
history_p1 = model_p1.fit(
    x_train_p, y_train,
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    validation_split=0.2, callbacks=callbacks_p1, verbose=1
)

print("[4/5] Değerlendirme…")
test_loss_p1, test_acc_p1 = model_p1.evaluate(x_test_p, y_test, verbose=0)
print(f"\n🎯 [Part 1] Test Loss: {test_loss_p1:.4f} | Test Accuracy: {test_acc_p1*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history_p1.history["loss"],         label="Eğitim")
axes[0].plot(history_p1.history["val_loss"],     label="Doğrulama")
axes[0].set_title("BiLSTM+Attention — Loss");    axes[0].legend()
axes[1].plot(history_p1.history["accuracy"],     label="Eğitim")
axes[1].plot(history_p1.history["val_accuracy"], label="Doğrulama")
axes[1].set_title("BiLSTM+Attention — Accuracy"); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "part1_bilstm_attention.png"), dpi=150)
plt.show()
print(f"  → Model kaydedildi : {ckpt_path_p1}")


# %% PART 2 ─ Harrier Tokenizasyon + BiLSTM + LightGBM / Optuna
print("\n" + "═"*70)
print("  PART 2 ─ Tokenizasyon + BiLSTM + LightGBM/Optuna")
print("═"*70)



HARRIER_MODEL   = "microsoft/harrier-oss-v1-0.6b"
HARRIER_MAXLEN  = 128    
EMBED_DIM_H     = 32     
LSTM_H          = 32     
N_OPTUNA_TRIALS = 30
BATCH_EMBED     = 64


# %% 2a. Ham IMDB Metinleri
print("\n[2a] Ham IMDB metinleri yükleniyor…")
raw_ds       = load_dataset("imdb")
train_texts  = list(raw_ds["train"]["text"])
train_labels = np.array(raw_ds["train"]["label"])
test_texts   = list(raw_ds["test"]["text"])
test_labels  = np.array(raw_ds["test"]["label"])
print(f"  Train: {len(train_texts)} | Test: {len(test_texts)}")


# %% 2b. Harrier Tokenizer
print(f"\n[2b] Tokenizer yükleniyor: {HARRIER_MODEL}…")
tokenizer_h = AutoTokenizer.from_pretrained(HARRIER_MODEL)
if tokenizer_h.pad_token is None:
    tokenizer_h.pad_token = tokenizer_h.eos_token

def tokenize_batch(texts, tokenizer, maxlen=HARRIER_MAXLEN):
    enc = tokenizer(texts, max_length=maxlen, padding="max_length",
                    truncation=True, return_tensors="np")
    return enc["input_ids"]

PICKLE_TRAIN = os.path.join(PICKLE_DIR, "harrier_train_tokens.pkl")
PICKLE_TEST  = os.path.join(PICKLE_DIR, "harrier_test_tokens.pkl")

if os.path.exists(PICKLE_TRAIN) and os.path.exists(PICKLE_TEST):
    print("  Pickle bulundu, yükleniyor…")
    with open(PICKLE_TRAIN, "rb") as f: data_train = pickle.load(f)
    with open(PICKLE_TEST,  "rb") as f: data_test  = pickle.load(f)
    x_train_h = data_train["input_ids"]
    x_test_h  = data_test["input_ids"]
else:
    print("  Tokenize ediliyor…")
    x_train_h  = tokenize_batch(train_texts, tokenizer_h)
    x_test_h   = tokenize_batch(test_texts,  tokenizer_h)
    data_train = {"input_ids": x_train_h, "labels": train_labels}
    data_test  = {"input_ids": x_test_h,  "labels": test_labels}
    with open(PICKLE_TRAIN, "wb") as f: pickle.dump(data_train, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(PICKLE_TEST,  "wb") as f: pickle.dump(data_test,  f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Pickle kaydedildi → {PICKLE_TRAIN} | {PICKLE_TEST}")

print(f"  x_train_h: {x_train_h.shape} | x_test_h: {x_test_h.shape}")
HARRIER_VOCAB = tokenizer_h.vocab_size
print(f"  Harrier vocab_size: {HARRIER_VOCAB}")


# %% 2c. Harrier Hidden States (LightGBM için)
print("\n[2c] Harrier hidden state'leri çıkarılıyor…")

PICKLE_TRAIN_EMB = os.path.join(PICKLE_DIR, "harrier_train_embeddings.pkl")
PICKLE_TEST_EMB  = os.path.join(PICKLE_DIR, "harrier_test_embeddings.pkl")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Cihaz: {device}")

def extract_embeddings(input_ids, model_h, batch_size=BATCH_EMBED):
    all_embs = []
    model_h.eval()
    pad_id = tokenizer_h.pad_token_id
    with torch.no_grad():
        for i in range(0, len(input_ids), batch_size):
            batch = torch.tensor(input_ids[i:i+batch_size], dtype=torch.long).to(device)
            mask  = (batch != pad_id).long()
            out   = model_h(input_ids=batch, attention_mask=mask)
            last  = out.last_hidden_state
            m_exp = mask.unsqueeze(-1).float()
            emb   = ((last * m_exp).sum(1) / m_exp.sum(1).clamp(min=1e-9)).cpu().numpy()
            all_embs.append(emb)


            if (i // batch_size) % 50 == 0:
                print(f"    batch {i//batch_size+1}/{len(input_ids)//batch_size+1}", flush=True)
    return np.vstack(all_embs)

if os.path.exists(PICKLE_TRAIN_EMB) and os.path.exists(PICKLE_TEST_EMB):
    print("  Embedding pickle bulundu, yükleniyor…")
    with open(PICKLE_TRAIN_EMB, "rb") as f: train_embs = pickle.load(f)
    with open(PICKLE_TEST_EMB,  "rb") as f: test_embs  = pickle.load(f)
else:
    print("  Harrier modeli yükleniyor…")
    harrier_model = AutoModel.from_pretrained(HARRIER_MODEL, dtype=torch.float16).to(device)
    train_embs    = extract_embeddings(x_train_h, harrier_model)
    test_embs     = extract_embeddings(x_test_h,  harrier_model)
    del harrier_model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    with open(PICKLE_TRAIN_EMB, "wb") as f: pickle.dump(train_embs, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(PICKLE_TEST_EMB,  "wb") as f: pickle.dump(test_embs,  f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n  Embedding pickle kaydedildi → {PICKLE_TRAIN_EMB} | {PICKLE_TEST_EMB}")

print(f"  train_embs: {train_embs.shape} | test_embs: {test_embs.shape}")


# %% 2d. BiLSTM (Harrier token ID'leri)
print("\n[2d] Harrier token ID'leri üzerinden hafif BiLSTM…")

def build_harrier_lstm(vocab_size=HARRIER_VOCAB, embed_dim=EMBED_DIM_H,
                       maxlen=HARRIER_MAXLEN, units=LSTM_H):
    inp = Input(shape=(maxlen,))
    x   = Embedding(vocab_size, embed_dim, input_length=maxlen)(inp)
    x   = SpatialDropout1D(0.3)(x)
    x   = Bidirectional(LSTM(units, return_sequences=True))(x)
    x   = Dropout(0.3)(x)
    ctx = BahdanauAttention(units=32)(x)
    x   = Dense(32, activation="relu")(ctx)
    x   = Dropout(0.3)(x)
    out = Dense(1, activation="sigmoid")(x)
    m   = Model(inputs=inp, outputs=out)
    m.compile(optimizer=Adam(3e-4), loss="binary_crossentropy", metrics=["accuracy"])
    return m

model_h_lstm    = build_harrier_lstm()
ckpt_path_hlstm = os.path.join(SAVE_DIR, "harrier_bilstm_best.keras")
callbacks_hlstm = [
    EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ModelCheckpoint(ckpt_path_hlstm, monitor="val_accuracy", save_best_only=True, verbose=1)
]

history_hlstm = model_h_lstm.fit(
    x_train_h, train_labels,
    epochs=15, batch_size=128,
    validation_split=0.2, callbacks=callbacks_hlstm, verbose=1
)

hlstm_loss, hlstm_acc = model_h_lstm.evaluate(x_test_h, test_labels, verbose=0)
print(f"\n🎯 [Harrier BiLSTM] Test Loss: {hlstm_loss:.4f} | Test Accuracy: {hlstm_acc*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history_hlstm.history["loss"],         label="Eğitim")
axes[0].plot(history_hlstm.history["val_loss"],     label="Doğrulama")
axes[0].set_title("Harrier BiLSTM — Loss");          axes[0].legend()
axes[1].plot(history_hlstm.history["accuracy"],     label="Eğitim")
axes[1].plot(history_hlstm.history["val_accuracy"], label="Doğrulama")
axes[1].set_title("Harrier BiLSTM — Accuracy");      axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "part2_harrier_bilstm.png"), dpi=150)
plt.show()
print(f"  → Model kaydedildi : {ckpt_path_hlstm}")


# %% 2e. LightGBM + Optuna
print(f"\n[2e] LightGBM + Optuna ({N_OPTUNA_TRIALS} deneme)…")

X_tr, X_val, y_tr, y_val = sk_split(
    train_embs, train_labels, test_size=0.2, random_state=42, stratify=train_labels
)

def lgbm_objective(trial):
    params = {
        "objective"        : "binary",
        "metric"           : "binary_error",
        "verbosity"        : -1,
        "boosting_type"    : trial.suggest_categorical("boosting_type", ["gbdt", "dart", "goss"]),
        "num_leaves"       : trial.suggest_int("num_leaves", 20, 300),
        "max_depth"        : trial.suggest_int("max_depth", 3, 12),
        "learning_rate"    : trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "n_estimators"     : trial.suggest_int("n_estimators", 100, 1000),
        "subsample"        : trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha"        : trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda"       : trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
    }
    m = lgb.LGBMClassifier(**params, n_jobs=-1, random_state=42)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    return accuracy_score(y_val, m.predict(X_val))

study = optuna.create_study(direction="maximize", study_name="lgbm_imdb_harrier",
                             sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(lgbm_objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=True)

best_params  = study.best_params
best_val_acc = study.best_value
print(f"\n✅ Optuna tamamlandı! Val Accuracy: {best_val_acc*100:.2f}%")
print(f"   En iyi parametreler: {best_params}")

print("\n  Final LightGBM tüm train verisiyle eğitiliyor…")
best_lgbm = lgb.LGBMClassifier(**best_params, n_jobs=-1, random_state=42)
best_lgbm.fit(train_embs, train_labels, eval_set=[(test_embs, test_labels)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])

lgbm_preds = best_lgbm.predict(test_embs)
lgbm_acc   = accuracy_score(test_labels, lgbm_preds)
print(f"\n🎯 [Harrier + LightGBM] Test Accuracy: {lgbm_acc*100:.2f}%")

lgbm_save_path   = os.path.join(SAVE_DIR, "harrier_lgbm_best.pkl")
optuna_save_path = os.path.join(SAVE_DIR, "optuna_study.pkl")
with open(lgbm_save_path,   "wb") as f: pickle.dump(best_lgbm, f)
with open(optuna_save_path, "wb") as f: pickle.dump(study,     f)
print(f"  → LightGBM : {lgbm_save_path}")
print(f"  → Optuna   : {optuna_save_path}")

try:
    import optuna.visualization.matplotlib as optuna_plt
    optuna_plt.plot_param_importances(study)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "optuna_param_importances.png"), dpi=150)
    plt.show()
except Exception:
    pass

lgb.plot_importance(best_lgbm, max_num_features=20, figsize=(10, 6),
                    title="LightGBM Feature Importance (Harrier Embeddings)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "lgbm_feature_importance.png"), dpi=150)
plt.show()


# %% Sonuç Özeti
print("\n" + "═"*70)
print("  SONUÇ ÖZETİ")
print("═"*70)
print(f"  [Part 1]  BiLSTM+Attention      → Test Accuracy: {test_acc_p1*100:.2f}%  |  {ckpt_path_p1}")
print(f"  [Part 2a] Harrier BiLSTM        → Test Accuracy: {hlstm_acc*100:.2f}%  |  {ckpt_path_hlstm}")
print(f"  [Part 2b] Harrier LightGBM      → Test Accuracy: {lgbm_acc*100:.2f}%  |  {lgbm_save_path}")
print(f"\n  Pickle Dosyaları:")
print(f"    {PICKLE_TRAIN}  |  {PICKLE_TEST}")
print(f"    {PICKLE_TRAIN_EMB}  |  {PICKLE_TEST_EMB}")
print(f"\n  Grafikler : {PLOT_DIR}/")
print("═"*70)