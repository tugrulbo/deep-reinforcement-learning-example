# Yapılandırma & Parametreler

Bu sayfa, `src/core/settings.py` dosyasındaki tüm yapılandırılabilir parametrelerin ayrıntılı bir açıklamasını sunar. Bu parametreleri anlamak ve ayarlamak, simülasyonu özelleştirmenin ve ajan performansını optimize etmenin anahtarıdır.

### Genel Simülasyon Ayarları

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `SIMULATION_EPISODES` | 2000 | Ajanın eğitileceği toplam bölüm sayısıdır. Bir bölüm, paketin hedefe ulaşması veya bir başarısızlık koşuluyla sona ermesidir. |
| `MAX_STEPS_PER_EPISODE`| 100 | Bir bölümde ajanın atabileceği maksimum adım (hop) sayısıdır. Bu, ajanın sıkışıp kalması durumunda sonsuz döngüleri önlemek için bir güvencedir. |

---

### DRL Ajanı (DQN) Hiper-parametreleri

Bu parametreler, ajanın öğrenme sürecini doğrudan kontrol eder.

| Parametre | Değer | Etkileri |
|---|---|---|
| **`GAMMA`** | 0.99 | **İndirim Faktörü.** Gelecekteki ödüllerin şimdiki değerini belirler. <br> **Artırılırsa (+):** Ajanı daha "vizyoner" yapar. Daha büyük bir uzun vadeli kazanç için kısa vadeli cezalara katlanmaya daha istekli hale gelir. <br> **Azaltılırsa (-):** Ajanı daha "fırsatçı" veya "kısa görüşlü" yapar. Uzun vadeli hedefler yerine anlık ödülleri önceliklendirir. |
| **`EPSILON_START`** | 1.0 | **Başlangıç Epsilon'u.** Keşif oranının başlangıç değeridir. 1.0 değeri, ajanın ortamı keşfetmek için tamamen rastgele kararlar vererek başlaması anlamına gelir. <br> **Artırılırsa (+):** Daha fazla keşifle başlar (zaten maksimumda). <br> **Azaltılırsa (-):** Ajan, en başından itibaren (var olmayan) bilgisini kullanmaya çalışır. Genellikle 1.0'da bırakılır. |
| **`EPSILON_END`** | 0.01 | **Son Epsilon.** Keşif oranının minimum değeridir. <br> **Artırılırsa (+):** Ajan, eğitimin sonlarında bile her zaman daha yüksek bir rastgele keşif seviyesini koruyacaktır. Bu, en iyi olmayan bir politikada takılıp kalmayı önleyebilir ancak istikrarlı yakınsamayı engelleyebilir. <br> **Azaltılırsa (-):** Ajan daha deterministik hale gelir ve öğrendiği politikayı neredeyse tamamen sömürür. Bu, istikrarlı sonuçlara yol açar ancak yeni, görülmemiş durumlara uyarlanabilirliği azaltır. |
| **`EPSILON_DECAY`** | 10000 | **Epsilon Azalma Oranı.** Ajanın keşiften sömürüye ne kadar hızlı geçtiğini belirler. <br> **Artırılırsa (+):** Ajan, keşif aşamasında daha uzun süre kalır. <br> **Azaltılırsa (-):** Ajan, keşfetmeyi çabucak bırakır ve bilgisini kullanmaya başlar. Bu, daha iyi yolları keşfetmeden en iyi yerel çözüme (local optimum) razı olma riski taşır. |
| **`BATCH_SIZE`** | 64 | **Örneklem Küme Boyutu.** Her öğrenme adımında sinir ağını eğitmek için Tekrar Belleğinden alınan deneyim sayısıdır. <br> **Artırılırsa (+):** Öğrenme, daha genel bir deneyim setine dayandığı için daha kararlı hale gelir. Ancak, her adım daha fazla hesaplama gerektirir ve eğitimi yavaşlatır. <br> **Azaltılırsa (-):** Öğrenme daha "gürültülü" ve daha az kararlıdır, ancak her adım daha hızlıdır. |
| **`LEARNING_RATE`** | 1e-4 | **Öğrenme Oranı.** Sinir ağının ağırlıklarını güncellerken atılan adımın boyutunu kontrol eder. <br> **Artırılırsa (+):** Ajan daha hızlı öğreniyor gibi görünebilir, ancak en uygun çözümü "aşma" ve kararsız hale gelme riski artar. <br> **Azaltılırsa (-):** Ajan daha yavaş ama daha kararlı bir şekilde öğrenir. Bu, yakınsamaya yol açma olasılığı daha yüksektir ancak eğitim süresini uzatır. |
| **`SOFT_UPDATE_TAU`**| 0.01 | **Yumuşak Güncelleme Tau'su.** Ana "politika ağının" ağırlıklarının "hedef ağa" ne kadar hızlı kopyalandığını kontrol eder. <br> **Artırılırsa (+):** Hedef ağ, politika ağına daha çok benzer. Bu, öğrenmeyi hızlandırabilir ancak kararlılığı azaltır. <br> **Azaltılırsa (-):** Hedef ağ daha yavaş güncellenir, bu da öğrenme sürecine önemli bir kararlılık sağlar ve genellikle tercih edilir. |

---

### Öncelikli Deneyim Tekrarı (PER) Ayarları

| Parametre | Değer | Etkileri |
|---|---|---|
| **`PER_ALPHA`** | 0.6 | **Önceliklendirme Üssü.** Ajan için "şaşırtıcı" olan (yani yüksek hataya sahip) deneyimlerin ne kadar önceliklendirileceğini kontrol eder. `0` önceliklendirme olmaması (tekdüze rastgele örnekleme), `1` ise tam önceliklendirme anlamına gelir. <br> **Artırılırsa (+):** Ajan, küçük bir "şaşırtıcı" deneyim grubuna aşırı odaklanır, bu da aşırı öğrenmeye (overfitting) ve dengesiz bir öğrenme sürecine yol açabilir. <br> **Azaltılırsa (-):** Seçim süreci daha rastgele hale gelir ve önceliklendirmenin faydaları azalır. |
| **`PER_BETA_START`**| 0.4 | **Önem Örneklemesi Beta'sı.** Öncelikli örneklemeden kaynaklanan yanlılığı düzeltmek için kullanılır. <br> **Artırılırsa (+):** Yanlılık düzeltmesi başlangıçta daha güçlüdür. <br> **Azaltılırsa (-):** Yanlılık düzeltmesi başlangıçta daha zayıftır. Genellikle 0.4 gibi bir değerden başlar ve eğitim süresince 1.0'a doğru tavlanır. |

---

### Özel Mekanizma & Ödül Parametreleri

| Parametre | Değer | Açıklama ve Etkileri |
|---|---|---|
| **`PENALTY_BASE`** | 1.0 | **Dinamik Ceza Tabanı.** Ajan sömürü yaparken (düşük epsilon) daha yüksek, keşif yaparken (yüksek epsilon) daha düşük olan bir cezanın taban değeridir. <br> **Artırılırsa (+):** Tüm cezaların büyüklüğünü artırır. <br> **Azaltılırsa (-):** Tüm cezaların büyüklüğünü azaltır. |
| **`REWARD_TARGET`** | 100.0 | **Hedefe Ulaşma Ödülü.** Paketi başarıyla teslim etmek için verilen büyük pozitif ödüldür. <br> **Artırılırsa (+):** Ajanın hedefe ulaşma motivasyonunu artırır. <br> **Azaltılırsa (-):** Hedefe ulaşmanın önemini diğer cezalara (atlama, gecikme) göre azaltır. |
| **`HOP_PENALTY`** | -0.1 | **Atlama Cezası.** Ajanın geçtiği her düğüm (atlama) için küçük bir cezadır. <br> **Artırılırsa (daha negatif, örn: -0.5):** Ajan, en az atlama sayısına sahip yolları bulmaya daha güçlü bir şekilde teşvik edilir. <br> **Azaltılırsa (sıfıra yakın, örn: -0.01):** Yolun uzunluğu ajan için daha az endişe verici hale gelir. |
| **`LATENCY_PENALTY`** | -0.05 | **Gecikme Cezası.** Seçilen bağlantının gecikmesiyle orantılı bir cezadır. <br> **Artırılırsa (daha negatif):** Ajan, en düşük toplam gecikmeye sahip yolları bulmaya daha fazla odaklanacaktır. <br> **Azaltılırsa (sıfıra yakın):** Gecikme daha az endişe verici hale gelir ve ajan daha kısa (daha az atlama) ancak daha yavaş yolları tercih edebilir. |
| **`FAILURE_PENALTY`**| -25.0 | **Başarısızlık Cezası.** Paket düşürülürse veya hedefe ulaşamazsa verilen büyük bir cezadır. <br> **Artırılırsa (daha negatif):** Ajan daha riskten kaçınır hale gelir ve ne pahasına olursa olsun başarısızlıktan (örneğin, kötü niyetli bir düğüm üzerinden yönlendirme yapmaktan) kaçınmaya çalışır. <br> **Azaltılırsa (sıfıra yakın):** Başarısızlık için caydırıcılık azalır. |
