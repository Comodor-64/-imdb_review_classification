# 🎬 IMDB Duygu Analizi / Sentiment Analysis

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.14-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-22C55E?style=for-the-badge)

**[🇹🇷 Türkçe](#-türkçe-dokümantasyon) · [🇬🇧 English](#-english-documentation)**

</div>

---

## 🇹🇷 Türkçe Dokümantasyon

### 📌 Proje Hakkında

Bu proje, **IMDB film yorumları** üzerinde eğitilmiş üç farklı duygu analizi modelini **Streamlit** tabanlı iki dilli bir arayüzle sunar. Uygulama CPU üzerinde çalışacak şekilde hazırlanmıştır ve varsayılan olarak **dark mode** ile açılır.

Model çıktısı ikili sınıflandırmadır:

| Sınıf | Etiket |
|-------|--------|
| 0 | Negatif |
| 1 | Pozitif |

---

### 🧪 Kullanılan Modeller

| Model | Girdi | Test Accuracy |
|-------|-------|---------------|
| BiLSTM + Attention | Keras IMDB token ID | %86.95 |
| Harrier BiLSTM | Harrier tokenizer token ID | %80.60 |
| Harrier + LightGBM | Harrier hidden-state embedding | %88.90 |

LightGBM modeli Optuna ile optimize edilmiştir. En iyi Optuna validation accuracy değeri yaklaşık **%90.20** olarak elde edilmiştir.

---

### 🏗️ Proje Yapısı

```text
imdb_comment_classification/
│
├── app.py                                  # Ana Streamlit uygulaması
├── model_build.py                          # Colab eğitim ve kayıt kodu
├── requirements.txt                        # Python bağımlılıkları
├── README.md                               # Bu dosya
├── .gitignore                              # Büyük dosya ve cache hariç tutma
│
├── .streamlit/
│   └── config.toml                         # Varsayılan dark tema
│
├── saved_models/
│   ├── bilstm_attention_best.keras         # BiLSTM + Attention modeli
│   ├── harrier_bilstm_best.keras           # Harrier token ID BiLSTM modeli
│   ├── harrier_lgbm_best.pkl               # Harrier embedding + LightGBM modeli
│   └── optuna_study.pkl                    # Optuna çalışma çıktısı
│
├── tokenized_data/
│   ├── harrier_train_tokens.pkl
│   ├── harrier_test_tokens.pkl
│   ├── harrier_train_embeddings.pkl
│   └── harrier_test_embeddings.pkl
│
└── plots/
    ├── part1_bilstm_attention.png
    ├── part2_harrier_bilstm.png
    ├── optuna_param_importances.png
    └── lgbm_feature_importance.png
```

---

### ⚙️ Model Mimarileri

#### 1. BiLSTM + Attention

```text
Keras IMDB tokenleri
  └── Embedding(20000, 64)
  └── SpatialDropout1D
  └── LayerNormalization
  └── Bidirectional LSTM(32, return_sequences=True)
  └── Bahdanau Attention
  └── Dense(32, relu)
  └── Dropout
  └── Dense(1, sigmoid)
```

#### 2. Harrier BiLSTM

```text
Harrier tokenizer token ID
  └── Embedding(vocab_size, 32)
  └── SpatialDropout1D
  └── Bidirectional LSTM(32, return_sequences=True)
  └── Bahdanau Attention
  └── Dense(32, relu)
  └── Dropout
  └── Dense(1, sigmoid)
```

#### 3. Harrier + LightGBM

```text
Ham IMDB metni
  └── microsoft/harrier-oss-v1-0.6b tokenizer
  └── Harrier AutoModel hidden states
  └── Attention-mask mean pooling
  └── LightGBM binary classifier
```

---

### 🚀 Kurulum ve Çalıştırma

#### 1. Sanal ortam oluşturun

```powershell
python -m venv venv
.\venv\Scripts\activate
```

#### 2. Bağımlılıkları yükleyin

```powershell
pip install -r requirements.txt
```

#### 3. Model dosyalarını yerleştirin

Aşağıdaki dosyaların proje içinde bulunması gerekir:

```text
saved_models/
  bilstm_attention_best.keras
  harrier_bilstm_best.keras
  harrier_lgbm_best.pkl

tokenized_data/
  harrier_test_tokens.pkl
  harrier_test_embeddings.pkl
```

#### 4. Uygulamayı başlatın

```powershell
streamlit run app.py
```

Tarayıcıda varsayılan olarak `http://localhost:8501` açılır. Port doluysa Streamlit farklı bir port önerebilir.

---

### 🖥️ Uygulama Özellikleri

| Özellik | Detay |
|---------|-------|
| Dil Desteği | Türkçe / İngilizce |
| Dark Mode | `.streamlit/config.toml` ile varsayılan koyu tema |
| Genel Bakış | Model dosyaları, Colab sonuçları ve eğitim grafikleri |
| Test Seti Tahmini | Üç modelle CPU üzerinde test seti predict |
| Metrikler | Accuracy, Precision, Recall, F1, AUC, Confusion Matrix |
| Dengeli Alt Örneklem | 1.000 / 5.000 / 10.000 seçimlerinde negatif-pozitif dengesi |
| Yorum Tahmini | Kullanıcı metnini üç modele sokup olasılıkları gösterme |
| CSV İndir | Test tahmin tablolarını CSV olarak indirme |

---

### 📦 Tokenizasyon ve Ön İşleme

#### BiLSTM + Attention

```python
MAX_FEATURES = 20_000
MAXLEN = 150

# Keras IMDB word_index kullanılır.
# Token ID'ler Keras IMDB formatına göre +3 kaydırılır.
# Bilinmeyen kelime OOV tokenına düşer.
```

#### Harrier BiLSTM

```python
HARRIER_MODEL = "microsoft/harrier-oss-v1-0.6b"
HARRIER_MAXLEN = 128

# Harrier tokenizer ile max_length=128, padding="max_length",
# truncation=True ayarları kullanılır.
```

Not: Harrier tokenizer bazı özel tokenlar için `151643` ID'si üretebilir. Kaydedilmiş Harrier BiLSTM embedding tablosu `0..151642` aralığını kabul ettiği için uygulama tahmin öncesinde token ID'lerini güvenli aralığa kırpar.

#### Harrier + LightGBM

```python
# Test setinde hazır pickle embeddingleri kullanılır.
# Kullanıcı yorumu için Harrier encoder CPU üzerinde yeni embedding çıkarır.
```

---

### 📊 Test Seti Notu

`BiLSTM + Attention` Keras IMDB test setiyle, Harrier tabanlı modeller ise HuggingFace IMDB pickle çıktılarıyla değerlendirilir. Bu iki kaynağın test sıralaması aynı değildir. Bu nedenle uygulamadaki örnek tahmin tabloları ayrı sekmelerde gösterilir:

- `Keras IMDB / BiLSTM`
- `HuggingFace IMDB / Harrier`

---

### 📋 requirements.txt

```text
streamlit==1.57.0
tensorflow==2.21.0
keras==3.14.0
torch==2.11.0
transformers==5.7.0
huggingface_hub==1.12.2
tokenizers==0.22.2
safetensors==0.7.0
lightgbm==4.6.0
scikit-learn==1.8.0
numpy==2.4.4
pandas==3.0.2
matplotlib==3.10.9
datasets==4.8.5
optuna==4.8.0
tqdm==4.67.3
pyarrow==24.0.0
requests==2.33.1
protobuf==7.34.1
```

---

### 🔒 .gitignore

```gitignore
# Büyük model ve cache dosyaları
saved_models/
tokenized_data/
*.keras
*.h5
*.pkl
*.joblib

# Python
__pycache__/
*.pyc
.env
venv/
.venv/

# Streamlit
.streamlit/secrets.toml
```

---

### 📄 Lisans

Bu proje eğitim amaçlı hazırlanmıştır. İsterseniz MIT lisansı ile yayımlayabilirsiniz.

---
---

## 🇬🇧 English Documentation

### 📌 About the Project

This project provides a bilingual **Streamlit** interface for three sentiment-analysis models trained on **IMDB movie reviews**. The app is configured for CPU inference and opens in **dark mode** by default.

The task is binary classification:

| Class | Label |
|-------|-------|
| 0 | Negative |
| 1 | Positive |

---

### 🧪 Models

| Model | Input | Test Accuracy |
|-------|-------|---------------|
| BiLSTM + Attention | Keras IMDB token IDs | 86.95% |
| Harrier BiLSTM | Harrier tokenizer token IDs | 80.60% |
| Harrier + LightGBM | Harrier hidden-state embeddings | 88.90% |

The LightGBM model was optimized with Optuna. The best validation accuracy was approximately **90.20%**.

---

### 🏗️ Project Structure

```text
imdb_comment_classification/
│
├── app.py                                  # Main Streamlit application
├── model_build.py                          # Colab training and saving script
├── requirements.txt                        # Python dependencies
├── README.md                               # This file
├── .gitignore                              # Large-file and cache exclusions
│
├── .streamlit/
│   └── config.toml                         # Default dark theme
│
├── saved_models/
│   ├── bilstm_attention_best.keras
│   ├── harrier_bilstm_best.keras
│   ├── harrier_lgbm_best.pkl
│   └── optuna_study.pkl
│
├── tokenized_data/
│   ├── harrier_train_tokens.pkl
│   ├── harrier_test_tokens.pkl
│   ├── harrier_train_embeddings.pkl
│   └── harrier_test_embeddings.pkl
│
└── plots/
    ├── part1_bilstm_attention.png
    ├── part2_harrier_bilstm.png
    ├── optuna_param_importances.png
    └── lgbm_feature_importance.png
```

---

### ⚙️ Model Architectures

#### 1. BiLSTM + Attention

```text
Keras IMDB tokens
  └── Embedding(20000, 64)
  └── SpatialDropout1D
  └── LayerNormalization
  └── Bidirectional LSTM(32, return_sequences=True)
  └── Bahdanau Attention
  └── Dense(32, relu)
  └── Dropout
  └── Dense(1, sigmoid)
```

#### 2. Harrier BiLSTM

```text
Harrier tokenizer token IDs
  └── Embedding(vocab_size, 32)
  └── SpatialDropout1D
  └── Bidirectional LSTM(32, return_sequences=True)
  └── Bahdanau Attention
  └── Dense(32, relu)
  └── Dropout
  └── Dense(1, sigmoid)
```

#### 3. Harrier + LightGBM

```text
Raw IMDB text
  └── microsoft/harrier-oss-v1-0.6b tokenizer
  └── Harrier AutoModel hidden states
  └── Attention-mask mean pooling
  └── LightGBM binary classifier
```

---

### 🚀 Installation & Running

#### 1. Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\activate
```

#### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

#### 3. Place model artifacts

The following files must exist in the project:

```text
saved_models/
  bilstm_attention_best.keras
  harrier_bilstm_best.keras
  harrier_lgbm_best.pkl

tokenized_data/
  harrier_test_tokens.pkl
  harrier_test_embeddings.pkl
```

#### 4. Launch the app

```powershell
streamlit run app.py
```

The browser usually opens `http://localhost:8501`. If the port is busy, Streamlit may choose another one.

---

### 🖥️ Application Features

| Feature | Detail |
|---------|--------|
| Language Support | Turkish / English |
| Dark Mode | Default dark theme via `.streamlit/config.toml` |
| Overview | Artifact status, Colab results, and training plots |
| Test-Set Prediction | CPU prediction with all three models |
| Metrics | Accuracy, Precision, Recall, F1, AUC, Confusion Matrix |
| Balanced Subsampling | Negative-positive balance for 1,000 / 5,000 / 10,000 samples |
| Single Review | Runs one user review through all three models |
| CSV Export | Download prediction tables as CSV |

---

### 📦 Tokenization and Preprocessing

#### BiLSTM + Attention

```python
MAX_FEATURES = 20_000
MAXLEN = 150

# Uses Keras IMDB word_index.
# Token IDs are shifted by +3 according to the Keras IMDB convention.
# Unknown words are mapped to the OOV token.
```

#### Harrier BiLSTM

```python
HARRIER_MODEL = "microsoft/harrier-oss-v1-0.6b"
HARRIER_MAXLEN = 128

# Uses max_length=128, padding="max_length", truncation=True.
```

Note: The Harrier tokenizer may produce special token ID `151643`. The saved Harrier BiLSTM embedding table accepts `0..151642`, so the app clips token IDs to the valid range before prediction.

#### Harrier + LightGBM

```python
# Test-set embeddings are loaded from pickle files.
# For a new user review, the Harrier encoder creates a fresh CPU embedding.
```

---

### 📊 Test-Set Note

`BiLSTM + Attention` is evaluated with the Keras IMDB test set. Harrier-based models are evaluated with the HuggingFace IMDB pickle outputs. These two sources do not share the same test ordering, so the app displays preview tables in separate tabs:

- `Keras IMDB / BiLSTM`
- `HuggingFace IMDB / Harrier`

---

### 📋 requirements.txt

```text
streamlit==1.57.0
tensorflow==2.21.0
keras==3.14.0
torch==2.11.0
transformers==5.7.0
huggingface_hub==1.12.2
tokenizers==0.22.2
safetensors==0.7.0
lightgbm==4.6.0
scikit-learn==1.8.0
numpy==2.4.4
pandas==3.0.2
matplotlib==3.10.9
datasets==4.8.5
optuna==4.8.0
tqdm==4.67.3
pyarrow==24.0.0
requests==2.33.1
protobuf==7.34.1
```

---

### 📄 License

This project was prepared for educational use. You can publish it under the MIT License if desired.
