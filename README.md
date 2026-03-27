#  GPU Hızlandırmalı Duygu Analizi (IMDb)

Bu proje, **PyTorch**, **Hugging Face Transformers** ve **CUDA GPU hızlandırması** kullanılarak geliştirilmiş yüksek performanslı bir duygu analizi (sentiment analysis) sistemidir.

Model, İngilizce metinleri (özellikle film yorumlarını) **pozitif** veya **negatif** olarak sınıflandırmaktadır.

---

##  Özellikler

-  Önceden eğitilmiş Transformer modeli (DistilBERT)
-  CUDA ile GPU hızlandırmalı eğitim
-  PyTorch ile tam eğitim pipeline'ı
-  Tokenizasyon ve DataLoader yapısı
-  Classification report (Precision, Recall, F1-score)
-  Gerçek zamanlı tahmin (inference)
-  Streamlit web arayüzü

---

##  Model Detayları

- **Model:** distilbert-base-uncased  
- **Görev:** Duygu Analizi (Sentiment Classification)  
- **Veri Seti:** IMDb Film Yorumları  
- **Doğruluk (Accuracy):** ~%84  
- **Eğitim:** 3 epoch  
- **Kütüphaneler:** PyTorch + Transformers  

---

##  Kurulum

Projeyi klonladıktan sonra gerekli kütüphaneleri yükleyin:

```bash
## 🏋️ Eğitim

```bash
python train.py
```

Bu işlem:
- Modeli 3 epoch eğitir  
- Validation ve test sonuçlarını üretir  
- Sonuçları `training_log.txt` dosyasına yazar  
- Eğitilmiş modeli `saved_model/` klasörüne kaydeder  

---

## 🌐 Arayüz (Streamlit)

```bash
streamlit run app.py
```

Tarayıcıda açılan arayüzde:
- Metin gir  
- "Predict" butonuna bas  
- Sonucu gör  

---

## 💬 Örnek Kullanım

**Input:**
```text
This movie was amazing and I loved every second of it.
```

**Output:**
```text
positive
```

---

## 📊 Sonuçlar

- Test doğruluğu: ~%84  
- Precision / Recall / F1-score hesaplandı  
- Model dengeli performans göstermektedir  

---

## 📁 Proje Yapısı

```
gpu_text_classification_homework/
│
├── train.py
├── app.py
├── requirements.txt
├── training_log.txt
├── inference_examples.pdf
└── saved_model/
```

---

##  Not

- Model IMDb veri seti ile eğitildiği için en iyi performansı **film yorumlarında** gösterir  
- GPU kullanımı eğitim süresini ciddi şekilde azaltır  


##  Geliştirici
Salih Bağcı
