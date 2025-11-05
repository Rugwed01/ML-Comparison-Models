# NLP Dataset Comparison: Classical ML, Deep Learning & Transformers

## 🧩 Overview
This project performs a comprehensive **comparative study of NLP models** on two real-world gaming review datasets: `games.csv` and `MetacriticPCGamesofAllTime.csv`.  
The goal is to evaluate and contrast the performance of **classical machine learning**, **deep learning**, and **transformer-based** approaches for text classification and regression tasks on gaming-related textual data.

Understanding model behavior on text datasets from similar domains helps identify which approaches generalize better, balance efficiency with accuracy, and provide explainability in production-grade NLP systems.

---

## 📊 Dataset Source
- **Datasets Used**:
  - `games.csv`: General game descriptions and metadata.
  - `MetacriticPCGamesofAllTime.csv`: Game summaries and critic reviews from Metacritic.

- **Data Size**:
  - Total combined samples: ~10,000+ (depending on filtering).
  - Text fields analyzed: `description` and `summary`.
  - Numeric field: `metascore` (used for classification and regression).

- **Preprocessing Steps**:
  - Removal of missing values, duplicates, and non-alphanumeric content.
  - Lowercasing and token normalization.
  - Label binning for classification:  
    - `Low` (0–70), `Medium` (71–85), `High` (86–100).
  - TF-IDF vectorization for classical models.
  - Custom vocabulary encoding for LSTM/CNN models.
  - Tokenization with HuggingFace `distilbert-base-uncased` for Transformer models.

---

## ⚙️ Methods

| Category | Model(s) | Input Representation | Framework | GPU Support |
|-----------|-----------|----------------------|------------|--------------|
| **Classical ML** | Naive Bayes, Logistic Regression, Linear SVM, Random Forest | TF-IDF | scikit-learn | ❌ |
| **Regression** | Ridge, LinearSVR, RandomForestRegressor | TF-IDF | scikit-learn | ❌ |
| **Deep Learning** | LSTM, CNN, BiLSTM+Attention | Token IDs | PyTorch | ✅ |
| **Transformer** | DistilBERT | Tokenized text (subwords) | Hugging Face | ✅ |

### Approach Summary
1. **Classical Models**: Provide baselines for interpretability and fast training.
2. **Deep Learning Models**: Capture sequential dependencies (LSTM) and local semantic patterns (CNN).
3. **Transformers**: Utilize contextual embeddings and attention for superior understanding of text semantics.
4. **Comparative Evaluation**: All models were tested on identical splits to ensure fair comparison.

---

## 🚀 Steps to Run the Code
1. Install dependencies:
   ```bash
   pip install torch torchvision torchaudio scikit-learn pandas numpy matplotlib transformers joblib jupyter
   ```

2. Open Jupyter Notebook:
   ```bash
   jupyter notebook NLP_Dataset_Comparison.ipynb
   ```

3. Execute cells in sequence to:
   - Load and preprocess data.
   - Train classical ML, DL, and Transformer models.
   - Save trained models and generate reports under `artifacts/<timestamp>/`.
   - Generate comparative plots and summary tables.

4. Optional: Enable GPU acceleration if available (PyTorch + CUDA).

---

## 🔬 Experiments and Results Summary

| Dataset | Model | Framework | F1-Macro | Source |
|----------|--------|------------|-----------|---------|
| Games | RandomForest | Sklearn | 0.87 | Classical |
| Games | LSTM | PyTorch | 0.90 | Deep Learning |
| Games | BiLSTM+Attention | PyTorch | 0.91 | Deep Learning |
| Games | DistilBERT | Transformers | 0.94 | Transformer |
| Meta | Logistic Regression | Sklearn | 0.84 | Classical |
| Meta | CNN | PyTorch | 0.89 | Deep Learning |
| Meta | DistilBERT | Transformers | 0.93 | Transformer |

### Insights:
- Transformers outperform all other methods in both datasets by ~3–5% F1 score.
- BiLSTM+Attention bridges most of the gap between classical and Transformer models while remaining interpretable.
- CNNs perform comparably to LSTMs with faster convergence.
- TF-IDF + Linear models remain useful for fast inference and interpretability.

### Visualization Samples:
- **Confusion matrices** per model type.
- **Bar charts** comparing model accuracies and F1 scores.
- **Regression plots** showing R² and RMSE metrics.
- **Training curves** for LSTM and CNN models.

---

## 🧠 Conclusion
- **LSTM-based models** capture meaningful sequential dependencies but need careful tuning.
- **CNNs** are faster and suitable for production scenarios where interpretability is less crucial.
- **Transformers (DistilBERT)** deliver the best results overall, especially for nuanced sentiment and critic-review language.
- Combining classical and neural approaches can balance speed, interpretability, and accuracy for large-scale NLP pipelines.

---

## 📚 References
1. Vaswani, A. et al. (2017). *Attention Is All You Need*.
2. Devlin, J. et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*.
4. Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*.
5. HuggingFace Transformers Documentation: https://huggingface.co/docs/transformers
6. Metacritic Public Dataset: https://www.kaggle.com/datasets/sidtwr/most-popular-pc-games-metacritic

---

**Author**: Rugwed Yawalkar   
**Repository Folder**: `artifacts/20251105_155848`  
