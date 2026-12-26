# AGENTS.md — Ajan Çalışma Kuralları

## Temel İlkeler
- **İzinsiz özellik ekleme:** Kullanıcı açıkça istemeden yeni özellik, dosya veya soyutlama ekleme. Önce sor veya seçenek sun.
- **Öğrenme odaklı yaklaşım:** Bu proje öğrenme alanıdır. Bir seçeneği doğrudan dayatmak yerine **avantaj ve dezavantajlarını** açıkça göstererek karar verdir.
- **Şeffaflık ve yalınlık:** Yapıları olabildiğince açık ve göz önünde tut. Kara kutu kütüphaneler yerine okunabilir, incelenebilir ve değiştirilebilir kod yaz. Gereksiz şişkinlikten kaçın.
- **Kod yazımı:** Kodları ajan yazar; kullanıcı okuyup inceleyerek, soru sorarak ve değişiklik isteyerek ilerler.

## Test, Commit ve Push Akışı
- **Önce test et:** Eklenen veya değiştirilen her şeyi çalıştırıp doğrula (import, birim testi, smoke test vb.).
- **Sorun yoksa commit + push:** Her anlamlı değişiklik testten geçtikten sonra commit'lenir ve `origin/master` dalına push'lanır (`tunapro1234/ai-playground`, public).
- **Geçmişi koru:** 2020'den gelen eski commit geçmişi (`156a5dc` .. `0c0e1be`) bozulmaz, force-push / history rewrite yapılmaz.
- **Lisans:** `MIT + NO CLAUDE License (MITNC-1.0)` (`LICENSE`) değiştirilmeden korunur.
- Büyük veri dosyaları (`data/*`) ve eğitim çıktıları (`runs/*`, `*.pt`, `*.bin`) git'e eklenmez.
- Not: Bu ortamda `HOME` alt dizine yönlendirilmiş olabileceğinden `git`/`gh` komutlarında gerektiğinde `HOME=/home/tuna` kullanılır.

## Compute & Ortam Kuralları
- **AWS:** Kullanıcı açıkça istemedikçe yeni makine açma veya durdurulmuş makine başlatma.
- Tüm sık kullanılan komutlar `Makefile` üzerinden hızlıca çalıştırılabilir olmalı.

## Kimlik & Bakım
- Mimari kararlar `ARCHITECTURE.md` dosyasında tutulur; bu dosya yalnızca ajan davranış kurallarını içerir.
- Kullanıcı yeni bir kural söylediğinde bu dosya güncellenir, doğrulanır, commit + push yapılır.
