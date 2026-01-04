# Proje Mimarisi

Proje, her biri belirli bir sorumluluğa sahip birkaç ana modüle ayrılmıştır.

```
drl_routing_simulation/
├── src/
│   ├── agent/         # DRL ajan mantığını içerir (DQN)
│   ├── core/          # Temel ayarlar ve yapılandırma
│   ├── environment/   # Simülasyon ortamı (ağ, düğümler)
│   └── utils/         # Yardımcı fonksiyonlar (örn. loglama)
├── main.py            # Simülasyonu çalıştırmak için ana betik
└── reports/           # Loglar, grafikler ve özetler için çıktılar
```

## Modül Açıklamaları

### `src/agent`

Burası operasyonun "beynidir".

*   **`dqn_agent.py`**: Deep Q-Network ajanını uygular. Karar verme (eylem seçimi), deneyimlerinden öğrenme ve sinir ağı modelini güncellemekten sorumludur.
*   **`replay_buffer.py`**: Öğrenme sürecini stabilize etmek için kritik bir bileşendir. Ajanın çeşitli ve ardışık olmayan veri noktalarından öğrenebilmesi için geçmiş deneyimleri (durum, eylem, ödül, sonraki durum) saklar.

### `src/core`

*   **`settings.py`**: Ağ topolojisinden DRL hiper-parametrelerine kadar simülasyon için tüm yapılandırılabilir parametreleri içerir. İnce ayar yapmak için değiştirilecek birincil dosyadır.

### `src/environment`

Bu modül, ajanın yaşadığı ve öğrendiği dünyayı tanımlar.

*   **`network.py`**: Tüm ağ grafiğini temsil eder. Düğümleri, bağlantıları ve simülasyonun genel durumunu yönetir. Ajana gözlemlerini sunar ve ajanın eylemlerini yürütür.
*   **`node.py`**: Ağdaki tek bir düğümü (veya yönlendiriciyi) temsil eder. Her düğümün konumu ve işlem kapasitesi gibi özellikleri vardır.

### `src/utils`

*   **`logger.py`**: Analiz için ayrıntılı çıktı sağlayan simülasyon için loglamayı yönetir.

### `main.py`

Bu, simülasyonun giriş noktasıdır. Ortamı, ajanı başlatır ve ana eğitim döngüsünü çalıştırır. Ajan ve çevre arasındaki tüm etkileşim sürecini yönetir ve son raporları kaydeder.
