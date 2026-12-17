# GPU-Accelerated IMDb Sentiment Classification

DistilBERT fine-tuning with PyTorch, Hugging Face Transformers and a Streamlit inference interface. CUDA is used when available, otherwise CPU.

## Historical experiment
The committed `training_log.txt` reports 85.15% test accuracy and macro F1 0.85 over 2,000 IMDb test examples. The original experiment used 4,000 training and 1,000 validation examples, three epochs, batch size 8 and learning rate 2e-5. These are historical results, not a fresh benchmark of the updated code.

## Setup and usage
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
Training downloads IMDb and DistilBERT from Hugging Face. Install a compatible CUDA PyTorch build for GPU training. The updated trainer seeds randomness, restores the checkpoint with minimum validation loss and supports early stopping (patience 2). New results are written to `training_log_latest.txt`; the historical log is preserved. The saved model is generated locally. Training and inference both truncate to 128 tokens. Results may vary and the updated pipeline has not been retrained.

## Limitations
English movie-review sentiment only; softmax scores are not calibrated probabilities. No production deployment or out-of-domain evaluation is claimed.

Author: Salih Bağcı.
