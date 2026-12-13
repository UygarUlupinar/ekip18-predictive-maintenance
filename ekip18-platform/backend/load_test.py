"""
Ekip 18 - Backend yük testi: 20 eşzamanlı kullanıcı altında uçtan uca gecikme <= 500 ms kanıtı.

Kullanım:
    python load_test.py                       # varsayılan: 20 kullanıcı, 200 istek
    python load_test.py --users 20 --requests 400 --threshold 0.20
    python load_test.py --url http://localhost:8080/api/predictions

Gereksinim: sadece Python 3.8+ (harici paket yok). feature_config.json bu dosyayla aynı klasörde olmalı.
Sonuç hem ekrana yazılır hem load_test_sonuc.txt dosyasına kaydedilir (rapor için).
"""
import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HEDEF_MS = 500.0

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8080/api/predictions")
parser.add_argument("--threshold", type=float, default=0.20)
parser.add_argument("--users", type=int, default=20)
parser.add_argument("--requests", type=int, default=200)
parser.add_argument("--warmup", type=int, default=10, help="Ölçüme dahil edilmeyen ısınma isteği sayısı")
parser.add_argument("--machines", type=int, default=100, help="Kaç farklı motor kimliği kullanılacak")
args = parser.parse_args()

URL = f"{args.url}?threshold={args.threshold}"

cfg_path = Path(__file__).resolve().parent / "feature_config.json"
if not cfg_path.exists():
    sys.exit("HATA: feature_config.json bu klasörde bulunamadı.")
feature_names = json.loads(cfg_path.read_text(encoding="utf-8"))["feature_columns"]
sample_features = {col: 0.0 for col in feature_names}


def send_request(i: int):
    unit = (i % args.machines) + 1
    payload = {
        "machineId": unit,
        "cycle": 120,
        "features": sample_features,
        "alreadyScaled": False,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status = resp.status
            resp.read()
        return status == 200, (time.perf_counter() - t0) * 1000.0, None
    except Exception as exc:  # noqa: BLE001
        return False, (time.perf_counter() - t0) * 1000.0, str(exc)


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, int(round(q * len(sorted_vals) + 0.5)) - 1))
    return sorted_vals[idx]


def main():
    print(f"Isınma: {args.warmup} istek (ölçüme dahil değil)...")
    for k in range(args.warmup):
        send_request(10_000 + k)

    print(f"Yük testi: {args.users} eşzamanlı kullanıcı, {args.requests} istek -> {URL}")
    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.users) as pool:
        results = list(pool.map(send_request, range(args.requests)))
    total_sec = time.perf_counter() - t_all

    latencies = sorted(ms for ok, ms, _ in results if ok)
    errors = [err for ok, _, err in results if not ok]

    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = percentile(latencies, 0.95)
    p99 = percentile(latencies, 0.99)
    avg = statistics.mean(latencies) if latencies else 0.0
    mx = latencies[-1] if latencies else 0.0
    gecti = bool(latencies) and p95 <= HEDEF_MS and not errors

    satirlar = [
        "================ EKİP 18 BACKEND YÜK TESTİ SONUCU ================",
        f"Tarih              : {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Hedef URL          : {URL}",
        f"Eşzamanlı Kullanıcı: {args.users}",
        f"Başarılı İstek     : {len(latencies)}/{args.requests} (Hata: {len(errors)})",
        f"Toplam Süre        : {total_sec:.2f} sn | Verim: {args.requests / total_sec:.1f} istek/sn",
        f"Ortalama Gecikme   : {avg:.2f} ms",
        f"Medyan (p50)       : {p50:.2f} ms",
        f"95. Yüzdelik (p95) : {p95:.2f} ms  (Hedef <= {HEDEF_MS:.0f} ms -> {'GEÇTİ' if gecti else 'KALDI'})",
        f"99. Yüzdelik (p99) : {p99:.2f} ms",
        f"En Yüksek          : {mx:.2f} ms",
    ]
    if errors:
        satirlar.append(f"İlk Hata Örneği    : {errors[0]}")
    satirlar.append("==================================================================")

    cikti = "\n".join(satirlar)
    print("\n" + cikti)
    Path(__file__).resolve().parent.joinpath("load_test_sonuc.txt").write_text(cikti + "\n", encoding="utf-8")
    sys.exit(0 if gecti else 1)


if __name__ == "__main__":
    main()
