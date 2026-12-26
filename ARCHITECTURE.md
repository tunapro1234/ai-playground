# ARCHITECTURE.md — Mimari Kararlar (`ai-playground`)

## Amaç ve Yığın (Stack)
- **Hedef:** 2020'de başlayan `ai-playground` reposunu kişisel, yalın ve modüler bir AI/LLM deney kütüphanesine dönüştürmek: nanoGPT tabanından başlayıp farklı mimari, optimizer, loss, sparse, looped ve beyin-ilhamlı mekanizmaları kontrollü *delta-loss* deneyleriyle kıyaslamak ve iç mekanikleri çarpımlarına kadar görerek öğrenmek.
- **Yığın:** Python + PyTorch (kara kutu `nn.Transformer` / `transformers` modülleri yerine çıplak tensör işlemleri). İleride performans darboğazı veya özel seyrek/plastik operatör gerekirse seçili yerlere Triton/CUDA kernel eklenebilir.
- **Compute:** Hızlı geliştirme ve smoke testler yerel **RTX 3070 (8 GB)** üzerinde; büyük karşılaştırma koşuları **Colab (H100 / A100)** üzerinde (checkpoint/log kaydı kalıcı depoya).

## Klasör Yapısı (Tak-Çıkar / Baharat Karıştırma Düzeni)

```text
ai-playground/
├── AGENTS.md                  # Ajan davranış kuralları
├── ARCHITECTURE.md            # Mimari kararlar (bu dosya)
├── LICENSE                    # MIT + NO CLAUDE License (MITNC-1.0)
├── Makefile                   # Hızlı komutlar
├── pyproject.toml
├── legacy/2020/               # Ekim 2020 ilk Pygame/NN prototipi (tarihçe)
├── data/                      # Tokenize edilmiş veri dosyaları (git-ignored)
├── runs/                      # Checkpoint ve metrik logları (git-ignored)
├── experiments/               # Deney tarifleri: lib'den parçaları seçip birleştirip koşturur
├── tests/                     # Birim ve parite testleri
└── src/ai_playground/
    ├── lib/                   # Tak-çıkar bileşen havuzu (sabit ince interface + implementasyonlar)
    │   ├── tokenizers/        # encode / decode (base.py -> char, bpe, ...)
    │   ├── embeddings/        # token + pozisyon / RoPE vb.
    │   ├── norms/             # LayerNorm, RMSNorm vb.
    │   ├── attention/         # Causal MHA, GQA, Linear/DeltaNet vb.
    │   ├── mlp/               # GELU MLP, SwiGLU, MoE, TopK, Memory Layer vb.
    │   ├── losses/            # Cross-Entropy vb.
    │   └── optimizers/        # AdamW, Muon vb.
    ├── models/                # lib bileşenlerini alıp final modeli kuran sınıflar (ör. GPT)
    ├── data.py                # Veri indirme ve batch yükleyici
    ├── train.py               # Ortak eğitim & değerlendirme döngüsü
    └── sample.py              # Metin üretimi
```

## Interface Yaklaşımı: Yumuşak (`Protocol`) Sözleşmeler — Avantaj ve Dezavantajlar

Her `lib/<parca>/` klasöründe **yumuşak** bir temel sözleşme (`base.py`, Python `@runtime_checkable Protocol`) ve onun somut implementasyonları yer alır. Katı kalıtım (`ABC`) yerine yapısal eşleşme (*duck typing*) kullanılır — böylece hem kendi yazdığımız sınıflar hem de doğrudan yerleşik PyTorch katmanları (ör. `nn.RMSNorm`, `nn.LayerNorm`) ekstra sarmalayıcı (wrapper) yazmadan takılabilir. `models/` içindeki final modeller bu parçaları dışarıdan alır; `experiments/` içindeki dosyalar ise hangi parçaların birleştirileceğini seçer.

- **Avantajları:**
  - Tek satır değiştirerek (`CharTokenizer` $\leftrightarrow$ `BPETokenizer`, `LayerNorm` $\leftrightarrow$ `RMSNorm`, `GELU` $\leftrightarrow$ `SwiGLU`) kontrollü *delta-loss* deneyi yapmak çok temiz.
  - Her yapı kendi küçük dosyasında göz önünde durur; okuması, değiştirmesi ve üzerine soru sorması kolay.
- **Dezavantajları:**
  - Bazı modern/beyin-ilhamlı mimariler (ör. RoPE'un attention içine girmesi, Looped Transformer'ın katman paylaşımı veya BDH'nin sinaptik durum akışı) katı tek-girdi/tek-çıktı blok arayüzlerine zor sığabilir.
  - **Çözüm ilkesi:** Interface'leri şişirip aşırı soyutlama yapmak yerine ince tut; standart blok kalıbına oturmayan radikal bir mimari gelirse `models/` altına kendi bağımsız dosyası olarak ekle.
