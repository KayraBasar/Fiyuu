"""Web üzerindeki 3 açık veri setini (MLEnd, FSD50K, ESC-50 + Nonspeech7k) test amaçlı indirip 2.0 sn WAV formatına dönüştürür.

Veri Kaynakları:
1. MLEnd Hums and Whistles (QMUL - GitHub raw arşivi, yalnızca 'Whistle' etiketli 8 melodi sınıfı)
2. FSD50K (Zenodo 4060432) - NOT: FSD50K sözlüğünde 'Whistling' sınıfı YOKTUR; bu yüzden
   konuşma/klavye/nefes klipleri `arka_plan` negatif sınıfı için çok parçalı (.z01+.zip) arşivden
   HTTP Range ile tüm arşiv indirilmeden çekilir.
3. ESC-50 (GitHub raw) + Nonspeech7k (Zenodo 6967442) - sözsüz insan/masaüstü sesleri
"""

from __future__ import annotations

import io
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import pandas as pd
import requests
import soundfile as sf
from remotezip import RemoteZip

from src.audio.dsp import bandpass_whistle, detect_pulses
from src.config_manager import PROJECT_ROOT

EXTERNAL_DATASET_DIR = PROJECT_ROOT / "external_test_dataset"
TEST_CONFIG_PATH = PROJECT_ROOT / "config" / "test_commands.json"

MLEND_REPO_RAW = "https://raw.githubusercontent.com/MLEndDatasets/HumsAndWhistles/main"
ESC50_REPO_RAW = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
FSD50K_ZENODO_API = "https://zenodo.org/api/records/4060432"
NONSPEECH7K_ZENODO_API = "https://zenodo.org/api/records/6967442"
HTTP_HEADERS = {"User-Agent": "Fiyuu-Whistle-ML-DatasetFetcher/1.0"}

MLEND_SONG_MAP: dict[str, str] = {
    "potter": "mlend_potter",
    "starwars": "mlend_starwars",
    "panther": "mlend_panther",
    "rain": "mlend_rain",
    "hakuna": "mlend_hakuna",
    "mamma": "mlend_mamma",
    "showman": "mlend_showman",
    "frozen": "mlend_frozen",
}


def extract_best_2s_window(
    y: np.ndarray,
    sr: int,
    target_sr: int = 22050,
    window_sec: float = 2.0,
    prefer_whistle_band: bool = True,
) -> np.ndarray:
    """Uzun ses kaydının içindeki en aktif 2.0 saniyelik ıslık/ses penceresini bulur."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

    win_len = int(round(window_sec * target_sr))
    if y.size <= win_len:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[: y.size] = y
        return _gentle_normalize(padded)

    score_sig = bandpass_whistle(y, sr=target_sr) if prefer_whistle_band else y
    step = max(1, int(0.20 * target_sr))
    best_score = -1.0
    best_start = 0

    for start in range(0, y.size - win_len + 1, step):
        seg = score_sig[start : start + win_len]
        rms = float(np.sqrt(np.mean(np.square(seg)) + 1e-12))
        if rms > best_score:
            best_score = rms
            best_start = start

    # Başlangıcı kesmemek için küçük bir ön-boşluk (margin) bırak
    margin = int(0.08 * target_sr)
    chosen_start = max(0, min(y.size - win_len, best_start - margin))
    clip = y[chosen_start : chosen_start + win_len].copy()
    return _gentle_normalize(clip)


def _gentle_normalize(y: np.ndarray) -> np.ndarray:
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y)))
    if peak > 0.01:
        y = y * (0.80 / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _decode_wav_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    with io.BytesIO(raw_bytes) as bio:
        y, sr = sf.read(bio, dtype="float32")
    return y, int(sr)


def _zenodo_file_urls(api_url: str) -> dict[str, str]:
    resp = requests.get(api_url, headers=HTTP_HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    out: dict[str, str] = {}
    for f in data.get("files", []):
        key = f.get("key", "")
        links = f.get("links", {})
        # Zenodo InvenioRDM '/content' indirme bağlantısını tercih et
        link = links.get("content") or links.get("download") or links.get("self")
        if key and link:
            out[key] = link
    return out


def fetch_mlend_whistles(
    out_dir: Path,
    per_song: int = 12,
    target_sr: int = 22050,
    notify: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """1. Veri Seti: MLEnd Hums & Whistles içinden yalnızca 'Whistle' kayıtlarını indirir."""
    if notify:
        notify("[1/3] MLEnd Hums & Whistles üst-verisi okunuyor...")

    csv_url = f"{MLEND_REPO_RAW}/MLEndHWD_audio_attributes_benchmark.csv"
    csv_resp = requests.get(csv_url, headers=HTTP_HEADERS, timeout=30)
    csv_resp.raise_for_status()
    df = pd.read_csv(io.StringIO(csv_resp.text))
    col_map = {c.lower().strip(): c for c in df.columns}
    fn_col = col_map.get("filename") or col_map.get("file_id") or df.columns[0]
    interp_col = col_map.get("interpretation")
    song_col = col_map.get("song")

    if interp_col:
        df = df[df[interp_col].astype(str).str.lower().str.contains("whistle")].copy()

    tasks: list[tuple[str, str, Path]] = []
    counts: dict[str, int] = {v: 0 for v in MLEND_SONG_MAP.values()}

    for song_key, cmd_id in MLEND_SONG_MAP.items():
        cls_dir = out_dir / cmd_id
        cls_dir.mkdir(parents=True, exist_ok=True)
        sub = df[df[song_col].astype(str).str.lower().str.contains(song_key)].head(per_song)
        for idx, (_, row) in enumerate(sub.iterrows(), start=1):
            fname = str(row[fn_col]).strip()
            if not fname.lower().endswith(".wav"):
                fname = f"{fname}.wav"
            dest = cls_dir / f"mlend_{song_key}_{idx:03d}.wav"
            tasks.append((cmd_id, f"{MLEND_REPO_RAW}/MLEndHWD_audiofiles/{fname}", dest))

    def _dl_one(item: tuple[str, str, Path]) -> str | None:
        cid, url, dst = item
        if dst.exists():
            return cid
        r = requests.get(url, headers=HTTP_HEADERS, timeout=30)
        if r.status_code != 200:
            return None
        y, sr = _decode_wav_bytes(r.content)
        clip = extract_best_2s_window(y, sr, target_sr=target_sr, prefer_whistle_band=True)
        sf.write(str(dst), clip, target_sr, subtype="PCM_16")
        return cid

    if notify:
        notify(f"[1/3] MLEnd içerisinden {len(tasks)} insan ıslığı indiriliyor...")

    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_dl_one, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res:
                counts[res] = counts.get(res, 0) + 1
            if notify and done % 16 == 0:
                notify(f"[1/3] MLEnd ilerleme: {done}/{len(tasks)} tamamlandı...")

    return counts


class RemoteSplitZip:
    """Çok parçalı (`.z01`, `.z02`, ..., `.zip`) uzak ZIP arşivinden HTTP Range ile tekil dosya okur.

    Python `zipfile` çok diskli arşivleri desteklemediği için merkezi dizin (central directory)
    elle ayrıştırılır; yalnızca istenen dosyanın baytları indirilir.
    """

    def __init__(self, part_urls: list[str], part_sizes: list[int]) -> None:
        self.urls = part_urls
        self.sizes = part_sizes
        self.session = requests.Session()
        self.session.headers.update(HTTP_HEADERS)
        self.entries: dict[str, tuple[int, int, int, int]] = {}
        self._load_central_directory()

    def _range(self, disk: int, start: int, length: int) -> bytes:
        out = bytearray()
        while length > 0:
            avail = self.sizes[disk] - start
            take = min(length, avail)
            r = self.session.get(
                self.urls[disk],
                headers={"Range": f"bytes={start}-{start + take - 1}"},
                timeout=60,
            )
            r.raise_for_status()
            out += r.content[:take]
            length -= take
            disk += 1
            start = 0
        return bytes(out)

    def _load_central_directory(self) -> None:
        last = len(self.urls) - 1
        tail_len = min(self.sizes[last], 70000)
        tail = self._range(last, self.sizes[last] - tail_len, tail_len)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError("ZIP EOCD kaydı bulunamadı.")
        (_, _, cd_disk, _, _, cd_size, cd_off, _) = struct.unpack(
            "<4s4H2LH", tail[eocd : eocd + 22]
        )

        loc = tail.rfind(b"PK\x06\x07", 0, eocd)
        if loc >= 0:
            _, z64_disk, z64_off, _ = struct.unpack("<4sLQL", tail[loc : loc + 20])
            rec = self._range(z64_disk, z64_off, 56)
            (_, _, _, _, _, cd_disk, _, _, cd_size, cd_off) = struct.unpack(
                "<4sQ2H2L4Q", rec
            )

        cd = self._range(cd_disk, cd_off, cd_size)
        pos = 0
        while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
            f = struct.unpack("<4s6H3L5H2L", cd[pos : pos + 46])
            method, csize, usize = f[4], f[8], f[9]
            fn_len, ex_len, cm_len = f[10], f[11], f[12]
            disk_start, local_off = f[13], f[16]
            name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", "replace")
            extra = cd[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]

            # ZIP64 genişletilmiş alanı (0x0001)
            ep = 0
            while ep + 4 <= len(extra):
                tag, sz = struct.unpack("<HH", extra[ep : ep + 4])
                body = extra[ep + 4 : ep + 4 + sz]
                if tag == 0x0001:
                    bp = 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", body[bp : bp + 8])[0]
                        bp += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", body[bp : bp + 8])[0]
                        bp += 8
                    if local_off == 0xFFFFFFFF:
                        local_off = struct.unpack("<Q", body[bp : bp + 8])[0]
                        bp += 8
                    if disk_start == 0xFFFF:
                        disk_start = struct.unpack("<L", body[bp : bp + 4])[0]
                ep += 4 + sz

            self.entries[name] = (disk_start, local_off, csize, method)
            pos += 46 + fn_len + ex_len + cm_len

    def namelist(self) -> list[str]:
        return list(self.entries.keys())

    def read(self, name: str) -> bytes:
        disk, off, csize, method = self.entries[name]
        hdr = self._range(disk, off, 30)
        fn_len, ex_len = struct.unpack("<2H", hdr[26:30])
        data_off = off + 30 + fn_len + ex_len
        while data_off >= self.sizes[disk]:
            data_off -= self.sizes[disk]
            disk += 1
        raw = self._range(disk, data_off, csize)
        if method == 0:
            return raw
        if method == 8:
            return zlib.decompressobj(-15).decompress(raw)
        raise RuntimeError(f"Desteklenmeyen sıkıştırma yöntemi: {method}")


def _zenodo_split_parts(api_url: str, prefix: str) -> tuple[list[str], list[int]]:
    """`prefix.z01, prefix.z02, ..., prefix.zip` parçalarını disk sırasına göre döndürür."""
    resp = requests.get(api_url, headers=HTTP_HEADERS, timeout=30)
    resp.raise_for_status()
    files = {f["key"]: f for f in resp.json().get("files", [])}
    keys = sorted(k for k in files if k.startswith(prefix + ".z") and k != prefix + ".zip")
    keys.append(prefix + ".zip")
    urls, sizes = [], []
    for k in keys:
        links = files[k].get("links", {})
        urls.append(links.get("content") or links.get("self"))
        sizes.append(int(files[k]["size"]))
    return urls, sizes


FSD50K_BACKGROUND_LABELS = ["Speech", "Typing", "Computer_keyboard", "Breathing"]


def fetch_fsd50k_background(
    out_dir: Path,
    per_label: int = 4,
    target_sr: int = 22050,
    notify: Callable[[str], None] | None = None,
) -> int:
    """2. Veri Seti: FSD50K içinden konuşma/klavye/nefes kliplerini `arka_plan` sınıfına çeker."""
    if notify:
        notify("[2/3] FSD50K (Zenodo) etiketleri okunuyor...")

    urls = _zenodo_file_urls(FSD50K_ZENODO_API)
    gt_url = urls.get("FSD50K.ground_truth.zip")
    if not gt_url:
        raise RuntimeError("FSD50K ground truth bağlantısı alınamadı.")

    with RemoteZip(gt_url, headers=HTTP_HEADERS) as z_gt:
        eval_name = [n for n in z_gt.namelist() if n.endswith("eval.csv")][0]
        eval_df = pd.read_csv(io.BytesIO(z_gt.read(eval_name)))

    # Müzik içermeyen, tek baskın etiketli klipleri seç
    eval_df = eval_df[~eval_df["labels"].astype(str).str.contains("Music|Musical", na=False)]
    picks: list[tuple[str, str]] = []
    for lbl in FSD50K_BACKGROUND_LABELS:
        sub = eval_df[
            eval_df["labels"].astype(str).str.split(",").apply(lambda xs, l=lbl: l in xs)
        ].head(per_label)
        picks += [(lbl, str(fn)) for fn in sub["fname"].tolist()]

    bg_dir = out_dir / "arka_plan"
    bg_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        (lbl, fid)
        for lbl, fid in picks
        if not (bg_dir / f"fsd50k_{lbl.lower()}_{fid}.wav").exists()
    ]
    saved = len(picks) - len(pending)
    if not pending:
        return saved

    if notify:
        notify(
            f"[2/3] FSD50K çok parçalı arşivinden (6 GB) yalnızca {len(pending)} klip HTTP Range ile çekiliyor..."
        )
    part_urls, part_sizes = _zenodo_split_parts(FSD50K_ZENODO_API, "FSD50K.eval_audio")
    szip = RemoteSplitZip(part_urls, part_sizes)
    by_stem = {Path(n).stem: n for n in szip.namelist() if n.endswith(".wav")}

    for lbl, fid in pending:
        member = by_stem.get(fid)
        if not member:
            continue
        try:
            y, sr = _decode_wav_bytes(szip.read(member))
            clip = extract_best_2s_window(y, sr, target_sr=target_sr, prefer_whistle_band=False)
            sf.write(
                str(bg_dir / f"fsd50k_{lbl.lower()}_{fid}.wav"), clip, target_sr, subtype="PCM_16"
            )
            saved += 1
        except Exception:
            continue
    return saved


def fetch_esc50_and_nonspeech7k_background(
    out_dir: Path,
    esc50_count: int = 16,
    nonspeech_count: int = 14,
    target_sr: int = 22050,
    notify: Callable[[str], None] | None = None,
) -> int:
    """3. Veri Seti: ESC-50 (masaüstü/insan sesleri) + Nonspeech7k (nefes/öksürük/gülme) negatif örneklerini indirir."""
    bg_dir = out_dir / "arka_plan"
    bg_dir.mkdir(parents=True, exist_ok=True)
    saved_total = 0

    # 3A: ESC-50
    if notify:
        notify("[3/3] ESC-50 masaüstü ve insan sesi örnekleri indiriliyor...")
    esc_resp = requests.get(f"{ESC50_REPO_RAW}/meta/esc50.csv", headers=HTTP_HEADERS, timeout=30)
    esc_resp.raise_for_status()
    meta_df = pd.read_csv(io.StringIO(esc_resp.text))
    wanted_cats = [
        "keyboard_typing",
        "mouse_click",
        "breathing",
        "coughing",
        "laughing",
        "sneezing",
    ]
    sub_esc = (
        meta_df[meta_df["category"].isin(wanted_cats)]
        .groupby("category", group_keys=False)
        .head(max(2, esc50_count // len(wanted_cats) + 1))
        .head(esc50_count)
    )

    for idx, (_, row) in enumerate(sub_esc.iterrows(), start=1):
        fname = str(row["filename"])
        cat = str(row["category"])
        dst = bg_dir / f"esc50_{cat}_{idx:03d}.wav"
        if dst.exists():
            saved_total += 1
            continue
        r = requests.get(f"{ESC50_REPO_RAW}/audio/{fname}", headers=HTTP_HEADERS, timeout=25)
        if r.status_code == 200:
            y, sr = _decode_wav_bytes(r.content)
            clip = extract_best_2s_window(
                y, sr, target_sr=target_sr, prefer_whistle_band=False
            )
            sf.write(str(dst), clip, target_sr, subtype="PCM_16")
            saved_total += 1

    # 3B: Nonspeech7k (Zenodo 6967442)
    if notify:
        notify("[3/3] Nonspeech7k (Zenodo) sözsüz insan sesi örnekleri çekiliyor...")
    ns_urls = _zenodo_file_urls(NONSPEECH7K_ZENODO_API)
    test_zip_url = ns_urls.get("test.zip")
    if test_zip_url:
        with RemoteZip(test_zip_url, headers=HTTP_HEADERS) as z_ns:
            wav_members = [m for m in z_ns.namelist() if m.lower().endswith(".wav")]
            # Farklı sınıflara dağılması için eşit aralıklı örnekle
            step = max(1, len(wav_members) // max(1, nonspeech_count))
            picked = wav_members[::step][:nonspeech_count]
            for idx, member in enumerate(picked, start=1):
                dst = bg_dir / f"nonspeech7k_{idx:03d}_{Path(member).name}"
                if dst.exists():
                    saved_total += 1
                    continue
                try:
                    raw = z_ns.read(member)
                    y, sr = _decode_wav_bytes(raw)
                    clip = extract_best_2s_window(
                        y, sr, target_sr=target_sr, prefer_whistle_band=False
                    )
                    sf.write(str(dst), clip, target_sr, subtype="PCM_16")
                    saved_total += 1
                except Exception:
                    continue

    return saved_total


def download_all_three_test_datasets(
    out_dir: Path = EXTERNAL_DATASET_DIR,
    mlend_per_song: int = 12,
    fsd50k_per_label: int = 4,
    esc50_count: int = 16,
    nonspeech_count: int = 14,
    notify: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """MLEnd + FSD50K + (ESC-50 & Nonspeech7k) test veri setlerinin üçünü birden hazırlar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mlend_counts = fetch_mlend_whistles(
        out_dir, per_song=mlend_per_song, notify=notify
    )
    fsd_bg = 0
    try:
        fsd_bg = fetch_fsd50k_background(
            out_dir, per_label=fsd50k_per_label, notify=notify
        )
    except Exception as exc:
        if notify:
            notify(f"[2/3] FSD50K atlandı (ağ hatası: {exc}). Diğer kaynaklarla devam ediliyor...")
    esc_ns_bg = fetch_esc50_and_nonspeech7k_background(
        out_dir,
        esc50_count=esc50_count,
        nonspeech_count=nonspeech_count,
        notify=notify,
    )

    summary = {
        **mlend_counts,
        "arka_plan": len(list((out_dir / "arka_plan").glob("*.wav"))),
    }
    if notify:
        notify(f"arka_plan kaynakları -> FSD50K: {fsd_bg}, ESC-50+Nonspeech7k: {esc_ns_bg}")
    total = sum(summary.values())
    if notify:
        notify(f"✓ 3 açık test veri seti hazırlandı! Toplam {total} WAV ({out_dir.name}/).")
    return {"total_wavs": total, "per_class": summary, "dataset_dir": str(out_dir)}
