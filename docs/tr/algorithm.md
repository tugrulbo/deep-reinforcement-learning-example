### ROLE
Sen, Deep Reinforcement Learning (DRL) ve Stokastik Ağ Optimizasyonu konusunda uzman bir Senior AI Architect'sin.

### TASK: TRUST-DRL ROUTING SIMULATION
Aşağıdaki teknik spesifikasyonlara sahip, ileri seviye bir yönlendirme simülasyonu tasarlamanı istiyorum.

### 1. MATEMATİKSEL MOTOR VE FORMÜLLER
Kod içerisinde şu matematiksel yaklaşımları kesinlikle kullan:
- **Trust Score (Sliding Window):** Güven puanı, son N (N=50) deneyimin hareketli ortalaması olmalıdır. T_score = (Başarılı_İletim / Pencere_Boyutu).
- **Dynamic Penalty Scaling:** Ceza (Penalty) miktarı epsilon (ε) ile ters orantılı olmalıdır: P(t) = P_base * (2 - ε). Bu, sömürü (exploitation) aşamasında hataları daha sert cezalandırır.
- **Beta Distribution Update:** Her düğüm için alpha (başarı) ve beta (başarısızlık) parametrelerini tut. İnanç (Belief) değeri = alpha / (alpha + beta) olarak hesaplanmalıdır.
- **Reward Shaping:** Toplam ödül R = R_target + (Hop_Count * -0.1) - (Latency * 0.05). Bu, ajanı en güvenilir ve en kısa yolu bulmaya zorlar.

### 2. VERİ YAPILARI VE SINIFLAR (ARCHITECTURE)
- **Node Class:** Her düğümün kendine ait ID, SlidingWindow(deque), TrustScore, Alpha, Beta ve HistoricalCredit (başlangıçtaki uzun süreli başarı geçmişi) özellikleri olmalı.
- **Replay Buffer:** Prioritized Experience Replay (PER) mantığını simüle et. TD-Error değeri yüksek olan (beklenmedik sonuçlar) deneyimlerin örnekleme olasılığını artır.
- **DQN Agent:** PyTorch tabanlı Simple MLP (Giriş: State + Belief, Çıkış: Q-Values) mimarisi kullan. Target Network güncellemelerini 'soft update' (tau=0.01) ile yap.

### 3. ÖZEL MEKANİZMALAR
- **Grey-Hole Attack Simulation:** Ağda rastgele (prob=0.5) paket düşüren bir düğüm tanımla.
- **Active Probing (Rehabilitasyon):** Trust < 0.3 olan düğümlere sadece 'Control Packet' gönder. Eğer bu paketler başarılıysa Trust Score'u %5'lik adımlarla artır.
- **Deadlock Avoidance:** Eğer bir düğümün tüm komşu Q-değerleri ve Trust Score'ları eşik altındaysa, 'Boltzmann Exploration' (Softmax) kullanarak olasılıksal bir çıkış yolu seç.

### 4. OUTPUT REQUIREMENTS
- **Execution Log:** Her adımda (Step) hangi düğümün seçildiğini, o anki Trust Score'u, TD-Error'u ve o anki modun (Exploration/Exploitation) ne olduğunu terminale tablo (tabulate) formatında yazdır.
- **Summary Report:** Simülasyon sonunda 'Eski Dost' (Historical Credit yüksek) düğümlerin hata yaptığında sistemin ne kadar sürede tolerans gösterdiğini, 'Yeni/Yabancı' düğümlerin ise ne kadar sürede sistemden izole edildiğini analiz et.