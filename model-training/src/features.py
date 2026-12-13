import numpy as np
import pandas as pd

WINDOW_SIZE = 20


def hesapla_kayan_egim(degerler: np.ndarray, pencere: int = WINDOW_SIZE) -> np.ndarray:
    """Her nokta için son 'pencere' adet verinin doğrusal artış/azalış eğimini hesaplar."""
    n = len(degerler)
    egimler = np.zeros(n, dtype=float)

    # İlk (pencere - 1) adımda elimizde henüz 20 veri yok; mevcut kaç veri varsa onla hesapla
    baslangic_siniri = min(pencere - 1, n)
    for i in range(1, baslangic_siniri):
        k = i + 1
        x = np.arange(k, dtype=float) - (k - 1) / 2.0
        egimler[i] = np.dot(degerler[:k], x) / np.dot(x, x)

    # 20 ve sonrası için tüm pencereleri tek seferde hızlıca hesapla
    if n >= pencere:
        x = np.arange(pencere, dtype=float) - (pencere - 1) / 2.0
        payda = np.dot(x, x)
        pencereler = np.lib.stride_tricks.sliding_window_view(degerler, pencere)
        egimler[pencere - 1 :] = (pencereler @ x) / payda

    return egimler


def kayan_pencere_ozellikleri_cikar(
    df: pd.DataFrame,
    sensor_sutunlari: list[str],
    pencere: int = WINDOW_SIZE,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Her motoru kendi içinde ele alıp her sensör için:
    - ortalama (mean)
    - standart sapma (std)
    - doğrusal eğim (slope)
    özelliklerini çıkarır.
    """
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    yeni_sutunlar = {}
    ozellik_isimleri = []

    for sensor in sensor_sutunlari:
        # Motor bazında kayan ortalama ve standart sapma
        grup = df.groupby("unit_id", sort=False)[sensor]
        ort = grup.transform(lambda s: s.rolling(pencere, min_periods=1).mean())
        std = grup.transform(lambda s: s.rolling(pencere, min_periods=1).std()).fillna(0.0)

        # Motor bazında kayan doğrusal eğim
        egim = grup.transform(lambda s: hesapla_kayan_egim(s.to_numpy(dtype=float), pencere))

        ort_ad = f"{sensor}_mean"
        std_ad = f"{sensor}_std"
        egim_ad = f"{sensor}_slope"

        yeni_sutunlar[ort_ad] = ort.to_numpy()
        yeni_sutunlar[std_ad] = std.to_numpy()
        yeni_sutunlar[egim_ad] = egim.to_numpy()

        ozellik_isimleri.extend([ort_ad, std_ad, egim_ad])

    # Ana kimlik ve (varsa) hedef sütunlarını yeni özelliklerle birleştir
    temel_sutunlar = ["unit_id", "cycle"]
    for hedef in ["RUL", "fail_30"]:
        if hedef in df.columns:
            temel_sutunlar.append(hedef)

    sonuc_df = pd.concat(
        [df[temel_sutunlar].reset_index(drop=True), pd.DataFrame(yeni_sutunlar)],
        axis=1,
    )
    return sonuc_df, ozellik_isimleri