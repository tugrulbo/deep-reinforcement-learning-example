# Kullanım Kılavuzu

Bu kılavuz, simülasyonun nasıl çalıştırılacağını ve dokümantasyonun nasıl görüntüleneceğini açıklar.

## Ön Gereksinimler

Gerekli tüm Python paketlerinin kurulu olduğundan emin olmak için şunu çalıştırın:

```bash
# Sanal ortamınızın aktif olduğundan emin olun
pip install -r drl_routing_simulation/requirements.txt
```

## Simülasyonu Çalıştırma

Simülasyonun ana giriş noktası `main.py`'dir.

1.  **Sanal ortamınızı etkinleştirin:**

    ```powershell
    .\drl_routing_simulation\venv\Scripts\Activate.ps1
    ```

2.  **Ana betiği projenin kök dizininden çalıştırın:**

    ```bash
    python drl_routing_simulation/main.py
    ```

Betik, eğitim sürecini başlatacaktır. Konsolda her bölüm için ilerlemeyi gösteren çıktıyı göreceksiniz.

## Sonuçları Görüntüleme

Simülasyon tamamlandıktan sonra, tüm çıktılar `drl_routing_simulation/reports/` dizinine kaydedilir.

*   **`simulation_log_*.log`**: Her bölüm için adım adım bilgi içeren ayrıntılı bir günlük dosyası.
*   **`summary_report_*.txt`**: Temel metrikleri ve performans göstergelerini içeren bir simülasyon özeti.
*   **`network_graph_*.png`**: Ağ topolojisinin bir görselleştirmesi.

## Dokümantasyonu Görüntüleme

Bu dokümantasyon MkDocs ile oluşturulmuştur ve hem İngilizce hem de Türkçe dillerini desteklemektedir.

1.  **Sanal ortamınızı etkinleştirin** (zaten etkin değilse).

2.  **`docs` dizinine gidin:**

    ```bash
    cd docs
    ```

3.  **Yerel geliştirme sunucusunu başlatın:**

    ```bash
    mkdocs serve
    ```

4.  **Web tarayıcınızı açın** ve terminalde gösterilen adrese gidin, bu genellikle `http://127.0.0.1:8000`'dir.

Dokümantasyonu varsayılan olarak İngilizce göreceksiniz. Türkçe'ye geçmek için sayfanın üst kısmındaki dil değiştiriciyi (bir küre simgesi) kullanın.
