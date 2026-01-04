# Ana Bileşenler

Bu bölüm, DRL simülasyonunun kalbini oluşturan ana sınıfları detaylandırmaktadır.

## Ajan

### `DQNAgent` (`src/agent/dqn_agent.py`)

`DQNAgent`, simülasyonun "beynidir". Hedefe verimli bir şekilde ulaşmak için herhangi bir düğümde en iyi sonraki adımı seçmek üzere bir politika öğrenen bir Derin Q-Ağıdır.

**Ana Metotlar:**

*   **`__init__(...)`**: Ajanı başlatır, dahil olanlar:
    *   **Politika Ağı (Policy Network)**: Bu, ajanın karar vermek için kullandığı ana sinir ağıdır. Aktif olarak eğitilmektedir.
    *   **Hedef Ağı (Target Network)**: Politika ağının bir kopyasıdır, ancak ağırlıkları daha yavaş güncellenir ("yumuşak güncelleme" kullanılarak). Bu, öğrenme süreci sırasında kararlı bir hedef sağlayarak salınımları ve ıraksamayı önlemek için çok önemlidir.
    *   **İyileştirici (Optimizer)**: Adam iyileştirici, hesaplanan kayba dayalı olarak politika ağının ağırlıklarını güncellemek için kullanılır.
    *   **Tekrar Belleği (Replay Buffer)**: Deneyimleri saklamak için bir `ReplayBuffer` örneği.

*   **`act(state, available_actions)`**: Bu, karar verme fonksiyonudur. Mevcut `state` ve `available_actions` (sonraki olası adımlar) listesi verildiğinde, bir **epsilon-greedy** stratejisi kullanır:
    *   **epsilon (ε)** olasılığıyla, rastgele bir eylem seçer (keşif).
    *   **1-epsilon** olasılığıyla, politika ağını tüm mevcut eylemlerin Q-değerleri için sorgular ve en yüksek Q-değerine sahip eylemi seçer (sömürü).

*   **`learn()`**: Eğitimin gerçekleştiği yerdir. Ajan, `ReplayBuffer`'dan bir `BATCH_SIZE` kadar deneyim örnekler. Her deneyim için, **Geçici Fark (TD) Hatasını** hesaplar—*beklediği* Q-değeri ile *aldığı* Q-değeri arasındaki fark. Bu hata daha sonra geri yayılım yoluyla politika ağının ağırlıklarını güncellemek için kullanılır.

*   **`update_target_network()`**: Bu metot "yumuşak güncellemeyi" gerçekleştirir. Ağırlıkları yavaşça politika ağından hedef ağına kopyalar, bu işlem `SOFT_UPDATE_TAU` parametresi ile kontrol edilir.

### `ReplayBuffer` (`src/agent/replay_buffer.py`)

`ReplayBuffer`, ajanın `(durum, eylem, ödül, sonraki_durum, bitti)` demetleri olan deneyimlerini saklar. İki ana amaca hizmet eder:

1.  **Korelasyonları Kırma:** Bellekten rastgele deneyimler örnekleyerek, ardışık deneyimler arasındaki zamansal korelasyonu kırar, aksi takdirde bu durum birçok makine öğrenmesi algoritmasının I.I.D (Bağımsız ve Özdeş Dağılmış) varsayımını ihlal ederdi.
2.  **Deneyim Yeniden Kullanımı:** Ajanın aynı deneyimden birden çok kez öğrenmesini sağlar, bu da veri açısından çok daha verimlidir.

Bu proje, bir **Öncelikli Deneyim Tekrarı (PER)** belleği kullanır. Tekdüze örnekleme yerine, ajan için "şaşırtıcı" olan (yani yüksek bir TD hatasına sahip olan) deneyimleri önceliklendirir. Bu, ajanın öğrenmesini en bilgilendirici deneyimlere odaklamasını sağlar.

## Ortam

### `Network` (`src/environment/network.py`)

`Network` sınıfı, tüm simülasyon ortamını temsil eder. Tüm düğümlerin durumunu ve aralarındaki bağlantıları yönetir.

**Ana Sorumluluklar:**

*   **Durum Yönetimi**: Veri paketinin konumu da dahil olmak üzere simülasyonun mevcut durumunu takip eder.
*   **Eylem Yürütme**: Ajan bir eylem seçtiğinde (yani bir sonraki adım), `Network` sınıfı bu eylemi yürütür, paketi bir sonraki düğüme taşır ve sonuçta ortaya çıkan gecikmeyi ve ödülü hesaplar.
*   **Durum Gözlemi**: Ajana mevcut durum gözlemini sağlar. Durum, ajanın kararını vermek için kullandığı ortamın bir temsilidir.
*   **Sıfırlama**: Her yeni bölümün başında ortamı sıfırlar.

### `Node` (`src/environment/node.py`)

`Node` sınıfı, ağdaki tek bir yönlendiriciyi veya anahtarı temsil eder. Her düğümün konumu gibi kendi özellikleri vardır ve Güven Skoru gibi metrikleri koruyabilir.
