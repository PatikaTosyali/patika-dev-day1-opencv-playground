"""
opencv_playground_shared.py
----------------------------
Tüm OpenCV Playground notebook'ları için ortak yardımcı kütüphane.

Sürüm notları:
  - Türkçe karakter sorunu: matplotlib başlıklarında _t() dönüştürücüsü eklendi.
  - attach_pixel_lab   : piksel temsili, NumPy dizisi, kanal ayrımı.
  - attach_brightness_lab : alpha/beta parlaklık-kontrast ayarı.
  - attach_contrast_lab : equalizeHist + CLAHE karşılaştırması (genişletildi).
  - Kaggle / Colab / yerel Jupyter ortamlarında sorunsuz çalışır.
"""

from __future__ import annotations

import math
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, clear_output, display


# ---------------------------------------------------------------------------
# Türkçe karakter düzeltmesi
# ---------------------------------------------------------------------------
# Matplotlib, bazı ortamlarda ş,ğ,ı,ü,ö,ç karakterlerini kutu/? gösterir.
# Çözüm: HTML widget'larında orijinal Türkçe kullan (tarayıcı destekler),
# matplotlib eksen/başlıkları için _t() ile ASCII'ye çevir.

_TR_MAP = str.maketrans("şŞğĞıİüÜöÖçÇ", "sSgGiIuUoOcC")

def _t(text: str) -> str:
    """Matplotlib baslik/etiket icin Turkce karakterleri ASCII'ye donusturur."""
    return str(text).translate(_TR_MAP)


# ---------------------------------------------------------------------------
# Widget kurulumu
# ---------------------------------------------------------------------------

def ensure_widgets():
    try:
        import ipywidgets as widgets  # type: ignore
        return widgets
    except Exception:
        print("ipywidgets bulunamadi. Kurulum deneniyor...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ipywidgets"])
        import ipywidgets as widgets  # type: ignore
        return widgets


widgets = ensure_widgets()
np.random.seed(42)
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10

# ---------------------------------------------------------------------------
# Demo görsel kaynakları
# ---------------------------------------------------------------------------

REMOTE_DEMOS = {
    "fruits": {
        "label": "Gercek fotograf: fruits.jpg",
        "url": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg",
    },
    "smarties": {
        "label": "Gercek fotograf: smarties.png",
        "url": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/smarties.png",
    },
    "sudoku": {
        "label": "Gercek fotograf: sudoku.png",
        "url": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/sudoku.png",
    },
    "blox": {
        "label": "Gercek fotograf: blox.jpg",
        "url": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/blox.jpg",
    },
}

LOCAL_DEMOS = {
    "uretim_hatti": {
        "label": "Gercek fotograf: sicak celik uretim hatti",
        "filename": "uretim_hatti.jpg",
    },
}


def make_low_contrast_steel() -> np.ndarray:
    h, w = 360, 540
    base = np.random.normal(115, 12, (h, w)).clip(60, 170).astype(np.uint8)
    base[120:126, 70:470] = 48
    base[215:220, 40:500] = 195
    base[60:290, 250:254] = 72
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def make_conveyor_scene() -> np.ndarray:
    img = np.ones((420, 720, 3), dtype=np.uint8) * 48
    img[150:285, :] = [76, 92, 74]
    products = [
        ((70, 165), (170, 270), (240, 70, 70)),
        ((245, 168), (345, 272), (60, 185, 90)),
        ((430, 162), (535, 278), (55, 210, 230)),
        ((590, 172), (680, 265), (40, 125, 230)),
    ]
    for (x1, y1), (x2, y2), color in products:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (230, 230, 230), 2)
    cv2.circle(img, (318, 205), 9, (255, 255, 255), -1)
    cv2.circle(img, (505, 228), 7, (0, 0, 0), -1)
    return img


def make_plate_scene() -> np.ndarray:
    img = np.ones((430, 680, 3), dtype=np.uint8) * 35
    plate = np.ones((240, 470, 3), dtype=np.uint8) * 165
    noise = np.random.normal(0, 8, plate.shape).astype(np.int16)
    plate = np.clip(plate.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[100:340, 110:580] = plate
    cv2.rectangle(img, (110, 100), (580, 340), (220, 220, 220), 3)
    cv2.line(img, (180, 170), (520, 170), (65, 65, 65), 3)
    cv2.line(img, (205, 265), (510, 290), (40, 40, 40), 4)
    cv2.rectangle(img, (385, 205), (505, 305), (95, 95, 95), 3)
    cv2.circle(img, (255, 250), 28, (225, 225, 225), 2)
    return img


def make_gradient_sample() -> np.ndarray:
    """Piksel laboratuvari icin renk degradesi + geometrik sekiller."""
    img = np.zeros((300, 500, 3), dtype=np.uint8)
    for x in range(500):
        img[:, x, 2] = int(x / 499 * 255)   # R: soldan saga artar
    for y in range(300):
        img[y, :, 0] = int(y / 299 * 255)   # B: yukaridan asagiya artar
    cv2.rectangle(img, (50, 50), (200, 150), (0, 255, 0), -1)
    cv2.circle(img, (380, 180), 70, (255, 255, 0), -1)
    cv2.putText(img, "OpenCV", (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return img


SYNTHETIC_DEMOS = {
    "steel_low_contrast": {"label": "Sentetik: dusuk kontrastli celik yuzeyi", "factory": make_low_contrast_steel},
    "conveyor": {"label": "Sentetik: konveyor ve renkli urunler", "factory": make_conveyor_scene},
    "plate": {"label": "Sentetik: celik plaka ve cizgisel kusurlar", "factory": make_plate_scene},
    "gradient": {"label": "Sentetik: renk degradesi + sekiller (piksel lab)", "factory": make_gradient_sample},
}

STATE = {"current_image": None, "current_label": None, "current_info": None}


# ---------------------------------------------------------------------------
# Görsel yükleme & yardımcılar
# ---------------------------------------------------------------------------

def fetch_demo_assets(base_dir: str = "/kaggle/working/opencv_playground_assets") -> dict[str, Path]:
    if not Path("/kaggle").exists():
        base_dir = str(Path.home() / ".opencv_playground_assets")
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    cached: dict[str, Path] = {}
    for key, meta in REMOTE_DEMOS.items():
        suffix = Path(meta["url"]).suffix or ".png"
        path = base / f"{key}{suffix}"
        cached[key] = path
        if path.exists():
            continue
        try:
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as response:
                path.write_bytes(response.read())
        except Exception as e:
            print(f"  [!] {key} indirilemedi: {e}")
    return cached


def find_local_demo_asset(filename: str) -> Path | None:
    candidates = [
        Path(__file__).resolve().parent / "assets" / filename,
        Path(__file__).resolve().parent.parent / "assets" / filename,
        Path.cwd() / "assets" / filename,
        Path.cwd() / filename,
        Path("/kaggle/input/opencv-playground-shared/assets") / filename,
        Path("/kaggle/input/opencv-playground-shared") / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def normalize_image(img: np.ndarray, max_side: int = 900) -> np.ndarray:
    if img is None:
        raise ValueError("normalize_image icin gecersiz goruntu.")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3:
        raise ValueError(f"Beklenmeyen boyut: {img.shape}")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return img.astype(np.uint8)


def read_upload_bytes(upload_widget) -> bytes | None:
    value = getattr(upload_widget, "value", None)
    if not value:
        return None
    if isinstance(value, dict):
        first_item = next(iter(value.values()))
        content = first_item.get("content")
        return content.tobytes() if hasattr(content, "tobytes") else bytes(content)
    if isinstance(value, tuple):
        first_item = value[0]
        if isinstance(first_item, dict) and "content" in first_item:
            content = first_item["content"]
            return content.tobytes() if hasattr(content, "tobytes") else bytes(content)
    return None


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Bayt akisindan goruntu cozumlenemedi.")
    return img


def load_image(source_mode: str, demo_name: str, image_url: str, image_path: str, upload_widget, max_side: int = 900):
    try:
        if source_mode == "Hazir ornek":
            if demo_name in REMOTE_DEMOS:
                asset_map = fetch_demo_assets()
                img = cv2.imread(str(asset_map[demo_name]), cv2.IMREAD_UNCHANGED)
                label = REMOTE_DEMOS[demo_name]["label"]
            elif demo_name in LOCAL_DEMOS:
                asset_path = find_local_demo_asset(LOCAL_DEMOS[demo_name]["filename"])
                if asset_path is None:
                    raise ValueError(f"Yerel demo bulunamadi: {LOCAL_DEMOS[demo_name]['filename']}")
                img = cv2.imread(str(asset_path), cv2.IMREAD_UNCHANGED)
                label = LOCAL_DEMOS[demo_name]["label"]
            elif demo_name in SYNTHETIC_DEMOS:
                img = SYNTHETIC_DEMOS[demo_name]["factory"]()
                label = SYNTHETIC_DEMOS[demo_name]["label"]
            else:
                raise ValueError(f"Bilinmeyen demo: {demo_name}")
        elif source_mode == "URL":
            if not image_url:
                raise ValueError("URL alani bos.")
            req = urllib.request.Request(image_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as response:
                img = decode_image_bytes(response.read())
            label = f"URL: {image_url}"
        elif source_mode == "Dosya yolu":
            if not image_path:
                raise ValueError("Dosya yolu bos.")
            candidate = Path(image_path)
            if not candidate.exists():
                raise ValueError(f"Bulunamadi: {candidate}")
            img = cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)
            label = f"Dosya: {candidate}"
        elif source_mode == "Upload":
            raw = read_upload_bytes(upload_widget)
            if not raw:
                raise ValueError("Dosya secilmedi.")
            img = decode_image_bytes(raw)
            label = "Upload edilen gorsel"
        else:
            raise ValueError(f"Bilinmeyen mod: {source_mode}")
        if img is None:
            raise ValueError("Gorsel okunamadi.")
        normalized = normalize_image(img, max_side=max_side)
        info = {
            "label": label,
            "shape": normalized.shape,
            "dtype": str(normalized.dtype),
            "min": int(normalized.min()),
            "max": int(normalized.max()),
        }
        return normalized, info
    except Exception as exc:
        return None, {"message": str(exc)}


def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Görselleme yardımcıları
# ---------------------------------------------------------------------------

def show_panels(panels, ncols: int = 3, figsize=(15, 8), suptitle: str | None = None):
    n = len(panels)
    ncols = min(ncols, n)
    nrows = int(math.ceil(n / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(-1)
    for ax, panel in zip(axes, panels):
        image = panel.get("image")
        cmap = panel.get("cmap")
        title = panel.get("title", "")
        if image.ndim == 3 and cmap is None:
            ax.imshow(to_rgb(image))
        else:
            ax.imshow(image, cmap=cmap)
        ax.set_title(_t(title))
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    if suptitle:
        fig.suptitle(_t(suptitle), fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_histogram(ax, image: np.ndarray, title: str = "Histogram", color: str = "#3f7cac"):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ax.hist(gray.flatten(), bins=64, range=(0, 255), color=color, edgecolor="none", alpha=0.85)
    ax.set_title(_t(title))
    ax.set_xlabel(_t("Piksel degeri"))
    ax.set_ylabel(_t("Frekans"))
    ax.set_xlim(0, 255)


def kernel_from_size(size: int) -> tuple[int, int]:
    odd = max(1, int(size))
    if odd % 2 == 0:
        odd += 1
    return odd, odd


def add_gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img.copy()
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(img: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return img.copy()
    noisy = img.copy()
    gray_shape = img.shape[:2]
    salt = np.random.rand(*gray_shape) < amount / 2.0
    pepper = np.random.rand(*gray_shape) < amount / 2.0
    noisy[salt] = 255
    noisy[pepper] = 0
    return noisy


def variance_of_laplacian(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def connected_component_stats(mask: np.ndarray) -> dict:
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    component_count = num_labels - 1
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if component_count > 0 else 0
    white_ratio = float(mask.mean() / 255.0 * 100.0)
    return {"component_count": component_count, "largest_component": largest, "white_ratio": white_ratio}


def records_to_html(records: list[dict], columns: list[str]) -> str:
    header = "".join(f"<th style='padding:4px 10px;background:#2d6a9f;color:white'>{c}</th>" for c in columns)
    rows = ""
    for i, rec in enumerate(records):
        bg = "#f0f4f8" if i % 2 == 0 else "#ffffff"
        cells = "".join(f"<td style='padding:3px 10px'>{rec.get(c,'')}</td>" for c in columns)
        rows += f"<tr style='background:{bg}'>{cells}</tr>"
    return f"<table style='border-collapse:collapse;font-size:13px'><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>"


def mask_from_hsv_ranges(hsv, h_min, h_max, s_min, s_max, v_min, v_max):
    if h_min > h_max:  # kirmizi gibi wrap-around durumlar
        m1 = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([179, s_max, v_max]))
        m2 = cv2.inRange(hsv, np.array([0, s_min, v_min]), np.array([h_max, s_max, v_max]))
        return cv2.bitwise_or(m1, m2)
    return cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]))


def get_current_image() -> np.ndarray:
    img = STATE.get("current_image")
    if img is None:
        raise ValueError("Gorsel henuz yuklenmedi. Once kaynak panelinden bir gorsel sec.")
    return img


# ---------------------------------------------------------------------------
# Kaynak paneli
# ---------------------------------------------------------------------------

def make_source_panel(demo_options: list[tuple[str, str]], default_demo: str = "fruits"):
    mode_tabs = widgets.ToggleButtons(
        options=["Hazir ornek", "URL", "Dosya yolu", "Upload"],
        value="Hazir ornek",
        description="Kaynak:",
        button_style="info",
    )
    demo_dropdown = widgets.Dropdown(
        options=[(label, key) for key, label in demo_options],
        value=default_demo,
        description="Demo:",
    )
    url_input = widgets.Text(value="", placeholder="https://...", description="URL:")
    path_input = widgets.Text(value="", placeholder="/kaggle/working/gorsel.jpg", description="Yol:")
    upload_widget = widgets.FileUpload(accept="image/*", multiple=False, description="Dosya:")
    load_btn = widgets.Button(description="Gorseli Yukle", button_style="success", icon="image")
    info_out = widgets.Output()
    image_revision = widgets.IntText(value=0, layout=widgets.Layout(display="none"))

    panel_map = {
        "Hazir ornek": demo_dropdown,
        "URL": url_input,
        "Dosya yolu": path_input,
        "Upload": upload_widget,
    }
    panel_box = widgets.VBox([demo_dropdown])

    def on_mode_change(change):
        panel_box.children = [panel_map.get(change["new"], demo_dropdown)]

    mode_tabs.observe(on_mode_change, names="value")

    def on_load(_btn):
        with info_out:
            clear_output(wait=True)
            img, info = load_image(
                mode_tabs.value,
                demo_dropdown.value,
                url_input.value.strip(),
                path_input.value.strip(),
                upload_widget,
            )
            if img is None:
                print(f"[HATA] {info.get('message','Bilinmeyen hata')}")
                return
            STATE["current_image"] = img
            STATE["current_label"] = info["label"]
            STATE["current_info"] = info
            image_revision.value += 1
            h, w, c = img.shape
            print(f"OK  {info['label']}")
            print(f"    shape={img.shape}  dtype={img.dtype}  min={info['min']}  max={info['max']}")
            print(f"    Boyut: {w}x{h} piksel | {c} kanal | ~{img.nbytes//1024} KB bellekte")

    load_btn.on_click(on_load)
    # Papermill kosusunda uzaktan indirilen demolar sorun cikarabildigi icin
    # sadece yerel veya sentetik varsayilan demolari otomatik yukle.
    if default_demo in SYNTHETIC_DEMOS or default_demo in LOCAL_DEMOS:
        on_load(None)

    container = widgets.VBox([
        widgets.HTML("""
        <h3>0) Görsel Kaynağı</h3>
        <p>Demo listesinden seç veya kendi görselini yükle.<br>
        Değiştirince <b>Gorseli Yukle</b> düğmesine bas — tüm lab'lar otomatik güncellenir.</p>
        """),
        mode_tabs, panel_box, load_btn, info_out,
    ])

    return {
        "container": container,
        "mode": mode_tabs,
        "demo": demo_dropdown,
        "url": url_input,
        "path": path_input,
        "upload": upload_widget,
        "load_btn": load_btn,
        "info_out": info_out,
        "image_revision": image_revision,
    }


# ============================================================================
# LAB FONKSİYONLARI
# ============================================================================

# ---------------------------------------------------------------------------
# LAB-00: Piksel Temsili & NumPy  (YENİ)
# ---------------------------------------------------------------------------

def attach_pixel_lab(source_ui):
    """
    Piksel koordinatı seç → BGR değerlerini, shape/dtype bilgisini ve
    kanal ayrıştırmasını interaktif olarak göster.
    """
    x_slider = widgets.IntSlider(
        value=100, min=0, max=899, step=1,
        description="x (sutun):", continuous_update=False,
        style={"description_width": "100px"},
    )
    y_slider = widgets.IntSlider(
        value=100, min=0, max=899, step=1,
        description="y (satir):", continuous_update=False,
        style={"description_width": "100px"},
    )
    show_channels = widgets.Checkbox(value=True, description="Kanal ayristirmasini goster")

    def sync_limits(*_):
        img = get_current_image()
        h, w = img.shape[:2]
        x_slider.max = w - 1
        y_slider.max = h - 1
        x_slider.value = min(x_slider.value, w - 1)
        y_slider.value = min(y_slider.value, h - 1)

    source_ui["image_revision"].observe(sync_limits, names="value")
    sync_limits()

    def render(x, y, show_ch, revision):
        img = get_current_image()
        h, w, c = img.shape
        x = min(x, w - 1)
        y = min(y, h - 1)

        marked = img.copy()
        cv2.circle(marked, (x, y), 14, (0, 255, 0), 2)
        cv2.circle(marked, (x, y), 2, (0, 255, 0), -1)
        cv2.line(marked, (max(0, x - 20), y), (min(w - 1, x + 20), y), (0, 255, 0), 1)
        cv2.line(marked, (x, max(0, y - 20)), (x, min(h - 1, y + 20)), (0, 255, 0), 1)

        bgr_pixel = img[y, x]
        rgb_pixel = bgr_pixel[::-1]

        print("=" * 58)
        print(f"  img.shape  = {img.shape}   (H={h}, W={w}, C={c})")
        print(f"  img.dtype  = {img.dtype}   (uint8 = 0-255 arasi tam sayi)")
        print(f"  img.nbytes = {img.nbytes // 1024} KB bellekte")
        print(f"  Tum pikseller: min={img.min()}   max={img.max()}")
        print("-" * 58)
        print(f"  Secilen piksel : ({x}, {y})  →  img[{y}, {x}]")
        print(f"  BGR degeri     : {bgr_pixel.tolist()}")
        print(f"  RGB degeri     : {rgb_pixel.tolist()}")
        print(f"  B={bgr_pixel[0]}  G={bgr_pixel[1]}  R={bgr_pixel[2]}")
        print("=" * 58)
        print("  KRITIK KURAL: OpenCV, goruntuleri BGR sirasi ile saklar.")
        print("  NumPy erisimi: img[y, x]  (once SATIR=y, sonra SUTUN=x)")

        if show_ch:
            b, g, r = cv2.split(img)
            show_panels([
                {"image": marked, "title": f"Isaretli gorsel ({x},{y})"},
                {"image": b, "title": "B - Mavi kanal", "cmap": "Blues_r"},
                {"image": g, "title": "G - Yesil kanal", "cmap": "Greens_r"},
                {"image": r, "title": "R - Kirmizi kanal", "cmap": "Reds_r"},
            ], ncols=2, figsize=(13, 9), suptitle="Piksel ve Kanal Gosterimi")
        else:
            show_panels([{"image": marked, "title": f"Isaretli gorsel ({x},{y})"}],
                        ncols=1, figsize=(8, 5))

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>🔬 1) Piksel Temsili &amp; NumPy Dizisi</h3>
        <p>Bir piksel seç ve OpenCV'nin onu bellekte nasıl sakladığını doğrudan gözlemle.</p>
        <table style="border-collapse:collapse;font-size:13px;margin-top:6px">
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>img.shape</b></td><td style="padding:4px 12px">(yükseklik, genişlik, kanal) — önce satır!</td></tr>
          <tr><td style="padding:4px 12px"><b>img.dtype</b></td><td style="padding:4px 12px">uint8 = her piksel 0-255 arası tam sayı</td></tr>
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>img[y, x]</b></td><td style="padding:4px 12px">BGR değeri döner — <em>RGB değil!</em></td></tr>
          <tr><td style="padding:4px 12px"><b>cv2.split(img)</b></td><td style="padding:4px 12px">3 ayrı kanal dizisi döner: B, G, R</td></tr>
        </table>
        <p style="color:#c0392b;margin-top:8px"><b>⚠ Sık Hata:</b> matplotlib/PIL RGB ister; OpenCV BGR verir → <code>cv2.cvtColor(img, cv2.COLOR_BGR2RGB)</code> ile çevir.</p>
        """),
        widgets.HBox([x_slider, y_slider]),
        show_channels,
    ])
    output = widgets.interactive_output(
        render,
        {"x": x_slider, "y": y_slider, "show_ch": show_channels, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# LAB-01: imread / imwrite keşfi
# ---------------------------------------------------------------------------

def attach_imread_lab(source_ui):
    flag_options = [
        ("IMREAD_COLOR (BGR, 3 kanal)", cv2.IMREAD_COLOR),
        ("IMREAD_GRAYSCALE (1 kanal, shape=(H,W))", cv2.IMREAD_GRAYSCALE),
        ("IMREAD_UNCHANGED (alpha dahil)", cv2.IMREAD_UNCHANGED),
    ]
    flag_dropdown = widgets.Dropdown(options=flag_options, value=cv2.IMREAD_COLOR, description="Flag:")
    file_format = widgets.Dropdown(options=[".jpg", ".png"], value=".jpg", description="Format:")
    jpeg_quality = widgets.IntSlider(value=95, min=1, max=100, step=1, description="JPEG kalite:",
                                     continuous_update=False, style={"description_width": "110px"})
    png_compression = widgets.IntSlider(value=3, min=0, max=9, step=1, description="PNG sikistirma:",
                                        continuous_update=False, style={"description_width": "110px"})
    x_slider = widgets.IntSlider(value=100, min=0, max=899, step=1, description="x:", continuous_update=False)
    y_slider = widgets.IntSlider(value=100, min=0, max=899, step=1, description="y:", continuous_update=False)

    def render(flag, file_ext, jpeg_quality, png_compression, x, y, revision):
        img = get_current_image()
        params = ([cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if file_ext == ".jpg"
                  else [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)])
        ok, encoded = cv2.imencode(file_ext, img, params)
        if not ok:
            print("Kodlama basarisiz.")
            return
        decoded = cv2.imdecode(encoded, flag)
        if decoded is None:
            print("imdecode basarisiz.")
            return
        h, w = decoded.shape[:2]
        x = min(x, w - 1)
        y = min(y, h - 1)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].imshow(to_rgb(img))
        axes[0].set_title(_t("Orijinal BGR goruntu"))
        axes[0].axis("off")
        if decoded.ndim == 2:
            axes[1].imshow(decoded, cmap="gray")
            pixel_text = f"Gri piksel = {int(decoded[y, x])}"
            shape_note = f"  shape={decoded.shape} → (H, W) — kanal ekseni YOK!"
        else:
            axes[1].imshow(to_rgb(decoded[:, :, :3]))
            pixel_text = f"BGR piksel = {decoded[y, x].tolist()}"
            shape_note = f"  shape={decoded.shape} → (H, W, C={decoded.shape[2]})"
        axes[1].set_title(_t(f"{file_ext} + flag sonucu"))
        axes[1].axis("off")
        plt.tight_layout()
        plt.show()
        print(f"Dosya boyutu: {len(encoded.tobytes()) / 1024.0:.1f} KB | dtype={decoded.dtype}")
        print(pixel_text)
        print(shape_note)

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>📂 2) imread / imwrite Keşfi</h3>
        <p>Farklı flag ve format kombinasyonlarının aynı görseli nasıl farklı sakladığını gözlemle.</p>
        <table style="border-collapse:collapse;font-size:13px;margin-top:6px">
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>IMREAD_COLOR</b></td><td style="padding:4px 12px">Her zaman 3 kanallı BGR döner</td></tr>
          <tr><td style="padding:4px 12px"><b>IMREAD_GRAYSCALE</b></td><td style="padding:4px 12px">shape = (H, W) — 3. kanal YOK</td></tr>
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>JPEG</b></td><td style="padding:4px 12px">Kayıplı sıkıştırma; kalite ↓ = artefakt ↑</td></tr>
          <tr><td style="padding:4px 12px"><b>PNG</b></td><td style="padding:4px 12px">Kayıpsız; sıkıştırma seviyesi kaliteyi etkilemez</td></tr>
        </table>
        """),
        widgets.HBox([flag_dropdown, file_format]),
        widgets.HBox([jpeg_quality, png_compression]),
        widgets.HBox([x_slider, y_slider]),
    ])
    output = widgets.interactive_output(
        render,
        {"flag": flag_dropdown, "file_ext": file_format, "jpeg_quality": jpeg_quality,
         "png_compression": png_compression, "x": x_slider, "y": y_slider,
         "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# LAB-02: Renk uzayı
# ---------------------------------------------------------------------------

def attach_color_lab(source_ui):
    space_dropdown = widgets.Dropdown(options=["RGB", "GRAY", "HSV", "LAB"], value="HSV", description="Uzay:")
    channel_dropdown = widgets.Dropdown(options=["Kanal 0", "Kanal 1", "Kanal 2"], value="Kanal 0", description="Kanal:")
    show_hist = widgets.Checkbox(value=True, description="Histogrami goster")

    aciklamalar = {
        "RGB": "RGB: İnsan gözüne yakın temsil. R=kırmızı, G=yeşil, B=mavi. Doğal görselleştirme için.",
        "GRAY": "GRAY: Yalnızca parlaklık bilgisi saklar. İşleme hızı yüksek, renk bilgisi yok.",
        "HSV": "HSV: Renk filtreleme için ideal. H=ton (renk), S=doygunluk (canlılık), V=parlaklık.",
        "LAB": "LAB: Algısal eşit mesafeli uzay. L=parlaklık, A=yeşil-kırmızı ekseni, B=mavi-sarı ekseni.",
    }
    kanal_isimleri = {
        "RGB": ["R", "G", "B"],
        "GRAY": ["Gray", "Gray", "Gray"],
        "HSV": ["H (Ton 0-179)", "S (Doygunluk)", "V (Parlaklik)"],
        "LAB": ["L (Parlaklik)", "A (yesil-kirmizi)", "B (mavi-sari)"],
    }

    def render(space, channel_name, show_hist, revision):
        img = get_current_image()
        rgb = to_rgb(img)
        selected = {"Kanal 0": 0, "Kanal 1": 1, "Kanal 2": 2}[channel_name]
        names = kanal_isimleri[space]

        if space == "RGB":
            converted = rgb; display_transform = converted
        elif space == "GRAY":
            converted = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); display_transform = converted
        elif space == "HSV":
            converted = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); display_transform = cv2.cvtColor(converted, cv2.COLOR_HSV2RGB)
        else:
            converted = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); display_transform = cv2.cvtColor(converted, cv2.COLOR_LAB2RGB)

        channel_img = converted if space == "GRAY" else converted[:, :, selected]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes[0, 0].imshow(rgb); axes[0, 0].set_title(_t("Orijinal RGB")); axes[0, 0].axis("off")
        axes[0, 1].imshow(display_transform, cmap="gray" if space == "GRAY" else None)
        axes[0, 1].set_title(_t(f"{space} uzayi")); axes[0, 1].axis("off")
        axes[1, 0].imshow(channel_img, cmap="hsv" if space == "HSV" else "gray")
        axes[1, 0].set_title(_t(f"Kanal: {names[selected]}")); axes[1, 0].axis("off")
        if show_hist:
            plot_histogram(axes[1, 1], channel_img, f"{names[selected]} histogrami")
        else:
            axes[1, 1].axis("off")
        plt.tight_layout(); plt.show()
        print(aciklamalar[space])

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>🎨 3) Renk Uzayı Laboratuvarı</h3>
        <p>Uzayı ve kanalı değiştirerek aynı sahnenin farklı görevler için nasıl temsil edildiğini karşılaştır.</p>
        <ul>
          <li><b>HSV → H kanalı</b>: renk filtreleme için en net ayrım</li>
          <li><b>LAB → L kanalı</b>: aydınlanmadan bağımsız analiz</li>
          <li><b>GRAY</b>: kenar tespiti ve eşikleme için hız kazancı</li>
        </ul>
        """),
        widgets.HBox([space_dropdown, channel_dropdown, show_hist]),
    ])
    output = widgets.interactive_output(
        render,
        {"space": space_dropdown, "channel_name": channel_dropdown,
         "show_hist": show_hist, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# LAB-03: Blur
# ---------------------------------------------------------------------------

def attach_blur_lab(source_ui):
    method_dropdown = widgets.Dropdown(options=["Gaussian", "Median", "Bilateral"], value="Gaussian", description="Yontem:")
    noise_dropdown = widgets.Dropdown(options=["Yok", "Gaussian", "Salt & Pepper"], value="Gaussian", description="Gurultu:")
    noise_level = widgets.IntSlider(value=18, min=0, max=60, step=2, description="Seviye:", continuous_update=False)
    kernel_slider = widgets.IntSlider(value=5, min=1, max=15, step=2, description="Kernel k:", continuous_update=False)
    sigma_slider = widgets.FloatSlider(value=1.2, min=0.0, max=6.0, step=0.2, description="sigmaX:", continuous_update=False)
    bilateral_d = widgets.IntSlider(value=9, min=1, max=15, step=2, description="d:", continuous_update=False)
    sigma_color = widgets.IntSlider(value=75, min=10, max=150, step=5, description="sigmaColor:", continuous_update=False)
    sigma_space = widgets.IntSlider(value=75, min=10, max=150, step=5, description="sigmaSpace:", continuous_update=False)

    aciklamalar = {
        "Gaussian": "Gaussian: Genel amacli gurultu azaltma. Kernel buyudukce daha fazla yumusama = daha fazla detay kaybi.",
        "Median": "Median: Tuz-biber (salt & pepper) gurultusu icin cok etkili. Kenar koruma Gaussian'dan daha iyi.",
        "Bilateral": "Bilateral: Kenarlari koruyarak yumusatir. En yavas yontem; gercek zamanli sistemlerde dikkatli kullan.",
    }

    def render(method, noise_kind, noise_level, kernel, sigma, bilateral_d, sigma_color, sigma_space, revision):
        img = get_current_image()
        working = (add_gaussian_noise(img, noise_level) if noise_kind == "Gaussian"
                   else add_salt_pepper_noise(img, noise_level / 100.0) if noise_kind == "Salt & Pepper"
                   else img.copy())
        filtered = (cv2.GaussianBlur(working, kernel_from_size(kernel), sigmaX=sigma) if method == "Gaussian"
                    else cv2.medianBlur(working, kernel_from_size(kernel)[0]) if method == "Median"
                    else cv2.bilateralFilter(working, d=int(bilateral_d), sigmaColor=int(sigma_color), sigmaSpace=int(sigma_space)))
        diff = cv2.absdiff(working, filtered)
        show_panels([
            {"image": img, "title": "Kaynak"},
            {"image": working, "title": f"Gurultulu ({noise_kind})"},
            {"image": filtered, "title": f"Filtre sonrasi ({method})"},
            {"image": diff, "title": "Mutlak fark (kayip detay)"},
        ], ncols=2, figsize=(13, 8), suptitle="Blur Playground")
        before = variance_of_laplacian(cv2.cvtColor(working, cv2.COLOR_BGR2GRAY))
        after = variance_of_laplacian(cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY))
        kayip = max(0, (before - after) / max(before, 1) * 100)
        print(f"Detay metrigi (Laplacian varyans): once={before:.1f} | sonra={after:.1f} | kayip=%{kayip:.1f}")
        print(aciklamalar[method])

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>🌀 4) Blur ve Gürültü Azaltma</h3>
        <p>Yöntemi ve parametreleri değiştir; <b>Laplacian varyans metriğinin</b> nasıl düştüğünü izle.<br>
        Düşen metrik = daha az keskin kenar = daha fazla bilgi kaybı.</p>
        <details><summary><b>Hangi yöntemi ne zaman seçmeliyim?</b></summary>
        <ul>
          <li><b>Gaussian</b>: genel amaçlı, hızlı — doğal görüntüler için başlangıç noktası</li>
          <li><b>Median</b>: tuz-biber gürültüsünü siler, kenarları daha iyi korur</li>
          <li><b>Bilateral</b>: kenarları korumak kritikse kullan; yavaştır</li>
        </ul>
        </details>
        """),
        widgets.HBox([method_dropdown, noise_dropdown, noise_level]),
        widgets.HBox([kernel_slider, sigma_slider, bilateral_d]),
        widgets.HBox([sigma_color, sigma_space]),
    ])
    output = widgets.interactive_output(
        render,
        {"method": method_dropdown, "noise_kind": noise_dropdown, "noise_level": noise_level,
         "kernel": kernel_slider, "sigma": sigma_slider, "bilateral_d": bilateral_d,
         "sigma_color": sigma_color, "sigma_space": sigma_space, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# LAB-04: Parlaklık / Kontrast — alpha/beta  (YENİ)
# ---------------------------------------------------------------------------

def attach_brightness_lab(source_ui):
    """
    cv2.convertScaleAbs(img, alpha=..., beta=...) ile
    kontrast (alpha) ve parlaklık (beta) ayarını interaktif göster.
    """
    alpha_slider = widgets.FloatSlider(
        value=1.0, min=0.2, max=3.0, step=0.1,
        description="alpha (kontrast):",
        style={"description_width": "160px"},
        continuous_update=False,
    )
    beta_slider = widgets.IntSlider(
        value=0, min=-100, max=100, step=5,
        description="beta (parlaklik):",
        style={"description_width": "160px"},
        continuous_update=False,
    )
    show_hist = widgets.Checkbox(value=True, description="Histogramlari goster")

    def render(alpha, beta, show_hist, revision):
        img = get_current_image()
        adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        gray_orig = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_adj = cv2.cvtColor(adjusted, cv2.COLOR_BGR2GRAY)

        if show_hist:
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))
            axes[0, 0].imshow(to_rgb(img)); axes[0, 0].set_title(_t("Orijinal")); axes[0, 0].axis("off")
            axes[0, 1].imshow(to_rgb(adjusted)); axes[0, 1].set_title(_t(f"alpha={alpha:.1f}  beta={beta}")); axes[0, 1].axis("off")
            plot_histogram(axes[1, 0], gray_orig, "Orijinal histogram", color="#3f7cac")
            plot_histogram(axes[1, 1], gray_adj, f"Duzeltilmis (a={alpha:.1f}, b={beta})", color="#e87722")
        else:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            axes[0].imshow(to_rgb(img)); axes[0].set_title(_t("Orijinal")); axes[0].axis("off")
            axes[1].imshow(to_rgb(adjusted)); axes[1].set_title(_t(f"alpha={alpha:.1f}  beta={beta}")); axes[1].axis("off")

        fig.suptitle(_t("Parlaklik / Kontrast — cv2.convertScaleAbs"), fontweight="bold")
        plt.tight_layout(); plt.show()

        doyum = float(np.mean((adjusted == 0) | (adjusted == 255))) * 100
        print(f"Formul: yeni_piksel = clip(alpha * eski + beta, 0, 255)")
        print(f"Doygunluk (0 veya 255'e yapisan piksel orani): %{doyum:.1f}")
        if doyum > 15:
            print("  UYARI: Doygunluk yuksek — cok fazla detay kayboluyor olabilir.")
        if alpha < 1.0:
            print("  alpha < 1 → kontrast dusuruldu, goruntu mat gorunur.")
        elif alpha > 1.0:
            print("  alpha > 1 → kontrast artirildi, aydinlik/karanlik bolgeler keskinlesti.")
        if beta != 0:
            print(f"  beta={beta} → tum piksel degerleri {'+' if beta > 0 else ''}{beta} kaydiriliyor.")

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>💡 5) Parlaklık &amp; Kontrast — alpha / beta</h3>
        <p>Formül: <code>yeni = clip(<b>alpha</b> × eski + <b>beta</b>, 0, 255)</code></p>
        <table style="border-collapse:collapse;font-size:13px;margin-top:4px">
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>alpha = 1.0</b></td><td style="padding:4px 12px">Değişim yok</td></tr>
          <tr><td style="padding:4px 12px"><b>alpha &gt; 1.0</b></td><td style="padding:4px 12px">Kontrast artar (parlak → daha parlak, koyu → daha koyu)</td></tr>
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>alpha &lt; 1.0</b></td><td style="padding:4px 12px">Kontrast azalır, mat görünüm</td></tr>
          <tr><td style="padding:4px 12px"><b>beta &gt; 0</b></td><td style="padding:4px 12px">Tüm pikseller aydınlanır</td></tr>
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>beta &lt; 0</b></td><td style="padding:4px 12px">Tüm pikseller kararır</td></tr>
        </table>
        <p style="margin-top:8px">🏭 <b>Sanayi kullanımı:</b> Gece vardiyası kamera görüntülerini normalize etmek,
        over/under-exposed endüstriyel kamera çıktılarını düzeltmek.</p>
        """),
        widgets.HBox([alpha_slider, beta_slider]),
        show_hist,
    ])
    output = widgets.interactive_output(
        render,
        {"alpha": alpha_slider, "beta": beta_slider,
         "show_hist": show_hist, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# LAB-05: Kontrast — equalizeHist + CLAHE (genişletildi)
# ---------------------------------------------------------------------------

def attach_contrast_lab(source_ui):
    """equalizeHist ile CLAHE'yi üçlü panel + histogram karşılaştırmasıyla göster."""
    show_color = widgets.Checkbox(value=True, description="Renkli gorseli de goster")
    clip_limit = widgets.FloatSlider(
        value=2.0, min=0.5, max=8.0, step=0.5,
        description="CLAHE clipLimit:",
        style={"description_width": "160px"},
        continuous_update=False,
    )
    tile_size = widgets.IntSlider(
        value=8, min=2, max=32, step=2,
        description="CLAHE tileGridSize:",
        style={"description_width": "160px"},
        continuous_update=False,
    )

    def render(show_color, clip_limit, tile_size, revision):
        img = get_current_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        clahe_result = clahe_obj.apply(gray)

        fig, axes = plt.subplots(2, 3, figsize=(15, 9))

        # Üst sıra: görüntüler
        if show_color:
            axes[0, 0].imshow(to_rgb(img))
            axes[0, 0].set_title(_t("Orijinal (BGR)"))
        else:
            axes[0, 0].imshow(gray, cmap="gray")
            axes[0, 0].set_title(_t("Orijinal (Gray)"))
        axes[0, 0].axis("off")

        axes[0, 1].imshow(equalized, cmap="gray")
        axes[0, 1].set_title(_t("equalizeHist (global)"))
        axes[0, 1].axis("off")

        axes[0, 2].imshow(clahe_result, cmap="gray")
        axes[0, 2].set_title(_t(f"CLAHE clip={clip_limit} tile={tile_size}"))
        axes[0, 2].axis("off")

        # Alt sıra: histogramlar
        colors = ["#3f7cac", "#27ae60", "#e87722"]
        for ax, g, title, c in [
            (axes[1, 0], gray, "Orijinal histogram", colors[0]),
            (axes[1, 1], equalized, "equalizeHist histogram", colors[1]),
            (axes[1, 2], clahe_result, "CLAHE histogram", colors[2]),
        ]:
            plot_histogram(ax, g, title, color=c)

        fig.suptitle(_t("Kontrast Gelistirme Karsilastirmasi"), fontweight="bold")
        plt.tight_layout(); plt.show()

        print("cv2.equalizeHist → yalnizca tek kanalli goruntu bekler (once BGR->Gray donusumu yap).")
        print("CLAHE → blok blok adaptif esleme; clipLimit asiri kontrastI engeller.")
        print(f"Standart sapma: Orijinal={gray.std():.1f} | equalizeHist={equalized.std():.1f} | CLAHE={clahe_result.std():.1f}")
        print("  Yuksek std = genis dinamik aralik = gorsel olarak daha zengin detay")

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>📊 6) Kontrast Laboratuvarı — equalizeHist &amp; CLAHE</h3>
        <p><b>equalizeHist</b>: Tüm görüntüye <em>global</em> eşitleme uygular. Hızlı, ancak parlak bölgeler bozulabilir.<br>
        <b>CLAHE</b>: Görüntüyü bloklara bölerek <em>yerel</em> eşitleme yapar. Sanayi görüntüleri için daha uygun.</p>
        <table style="border-collapse:collapse;font-size:13px;margin-top:6px">
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>clipLimit</b></td>
            <td style="padding:4px 12px">Histogram bu yüksekliği aşarsa kırpılır → gürültüyü baskılar</td></tr>
          <tr><td style="padding:4px 12px"><b>tileGridSize</b></td>
            <td style="padding:4px 12px">Görüntü kaç bloğa bölünür → küçük = daha lokal etki</td></tr>
        </table>
        <p>🏭 <b>Sanayi notu:</b> Düşük kontrastlı çelik yüzeyi veya gece çekimlerinde <code>steel_low_contrast</code> demosuyla dene.</p>
        """),
        show_color,
        widgets.HBox([clip_limit, tile_size]),
    ])
    output = widgets.interactive_output(
        render,
        {"show_color": show_color, "clip_limit": clip_limit,
         "tile_size": tile_size, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# ROI, HSV, Morfoloji (Notebook 02)
# ---------------------------------------------------------------------------

def attach_roi_lab(source_ui):
    roi_x = widgets.IntSlider(value=20, min=0, max=900, step=1, description="x:", continuous_update=False)
    roi_y = widgets.IntSlider(value=80, min=0, max=900, step=1, description="y:", continuous_update=False)
    roi_w = widgets.IntSlider(value=220, min=20, max=900, step=5, description="w:", continuous_update=False)
    roi_h = widgets.IntSlider(value=150, min=20, max=900, step=5, description="h:", continuous_update=False)

    def sync_limits(*_):
        img = get_current_image()
        h, w = img.shape[:2]
        roi_x.max = max(0, w - 1); roi_y.max = max(0, h - 1)
        roi_w.max = max(20, w); roi_h.max = max(20, h)
        roi_x.value = min(roi_x.value, roi_x.max); roi_y.value = min(roi_y.value, roi_y.max)
        roi_w.value = min(roi_w.value, roi_w.max); roi_h.value = min(roi_h.value, roi_h.max)

    source_ui["image_revision"].observe(sync_limits, names="value")
    sync_limits()

    def render(x, y, w, h, revision):
        img = get_current_image()
        img_h, img_w = img.shape[:2]
        x = min(x, img_w - 1); y = min(y, img_h - 1)
        w = min(w, img_w - x); h = min(h, img_h - y)
        roi = img[y:y + h, x:x + w].copy()
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(overlay, f"ROI {w}x{h}", (x + 6, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        show_panels(
            [{"image": overlay, "title": "ROI overlay"}, {"image": roi, "title": "Kirpilmis ROI"}],
            ncols=2, figsize=(13, 5), suptitle="ROI Playground",
        )
        full_px = img_h * img_w
        roi_px = roi.shape[0] * roi.shape[1]
        print(f"ROI alani: %{(roi_px / full_px) * 100:.1f} | yaklasik islem hizi kazanci: {full_px / roi_px:.1f}x")
        print("Not: img[y:y+h, x:x+w] NumPy dilimleme ile kopyasiz erisim saglar.")

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>✂️ 1) ROI Playground</h3>
        <p>Dikdörtgeni değiştir ve sadece ilgili bölge ile çalışmanın neden avantajlı olduğunu sayısal gör.<br>
        <code>roi = img[y:y+h, x:x+w]</code> — NumPy dilimlemesi, bellek kopyası yapmaz!</p>
        """),
        widgets.HBox([roi_x, roi_y]),
        widgets.HBox([roi_w, roi_h]),
    ])
    output = widgets.interactive_output(
        render,
        {"x": roi_x, "y": roi_y, "w": roi_w, "h": roi_h, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


def attach_hsv_lab(source_ui):
    presets = {
        "Mavi": dict(h_min=100, h_max=130, s_min=60, s_max=255, v_min=60, v_max=255),
        "Yesil": dict(h_min=35, h_max=85, s_min=45, s_max=255, v_min=45, v_max=255),
        "Sari": dict(h_min=18, h_max=40, s_min=70, s_max=255, v_min=70, v_max=255),
        "Kirmizi (cift aralik)": dict(h_min=170, h_max=10, s_min=80, s_max=255, v_min=60, v_max=255),
    }
    preset = widgets.Dropdown(options=list(presets.keys()), value="Mavi", description="Preset:")
    h_min = widgets.IntSlider(value=100, min=0, max=179, step=1, description="H min:", continuous_update=False)
    h_max = widgets.IntSlider(value=130, min=0, max=179, step=1, description="H max:", continuous_update=False)
    s_min = widgets.IntSlider(value=60, min=0, max=255, step=5, description="S min:", continuous_update=False)
    s_max = widgets.IntSlider(value=255, min=0, max=255, step=5, description="S max:", continuous_update=False)
    v_min = widgets.IntSlider(value=60, min=0, max=255, step=5, description="V min:", continuous_update=False)
    v_max = widgets.IntSlider(value=255, min=0, max=255, step=5, description="V max:", continuous_update=False)

    def apply_preset(change=None):
        v = presets[preset.value]
        h_min.value = v["h_min"]; h_max.value = v["h_max"]
        s_min.value = v["s_min"]; s_max.value = v["s_max"]
        v_min.value = v["v_min"]; v_max.value = v["v_max"]

    def current_mask(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = mask_from_hsv_ranges(hsv, h_min.value, h_max.value, s_min.value, s_max.value, v_min.value, v_max.value)
        return mask, cv2.bitwise_and(img, img, mask=mask)

    preset.observe(apply_preset, names="value")
    apply_preset()

    def render(_preset, _hmin, _hmax, _smin, _smax, _vmin, _vmax, revision):
        img = get_current_image()
        mask, result = current_mask(img)
        show_panels([
            {"image": img, "title": "Orijinal"},
            {"image": mask, "title": "Binary mask", "cmap": "gray"},
            {"image": result, "title": "Maskeli sonuc"},
        ], ncols=3, figsize=(15, 4), suptitle="HSV Filtreleme")
        oran = float(mask.mean() / 255.0 * 100.0)
        wrap = h_min.value > h_max.value
        print(f"Secilen piksel orani: %{oran:.1f} | Kirmizi/wrap-around? {'Evet (cift aralik kullaniliyor)' if wrap else 'Hayir'}")
        if oran < 1:
            print("  IPUCU: Oran cok dusuk — S veya V esiklerini gevset.")

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>🎯 2) HSV Renk Filtreleme</h3>
        <p>Preset ile başla, sonra slider'ları değiştirerek maskeni boz ve neden bozulduğunu gözlemle.<br>
        <b>HSV sırası:</b> Önce <code>BGR→HSV</code> dönüşümü <em>zorunlu</em>!</p>
        <p style="color:#c0392b">⚠ Kırmızı tonu, HSV renk çemberinin iki ucunda (H≈0 ve H≈179) bulunur → <b>çift aralık</b> gerekir.</p>
        """),
        widgets.HBox([preset, h_min, h_max]),
        widgets.HBox([s_min, s_max, v_min, v_max]),
    ])
    output = widgets.interactive_output(
        render,
        {"_preset": preset, "_hmin": h_min, "_hmax": h_max, "_smin": s_min, "_smax": s_max,
         "_vmin": v_min, "_vmax": v_max, "revision": source_ui["image_revision"]},
    )
    display(controls, output)
    return {"preset": preset, "h_min": h_min, "h_max": h_max, "s_min": s_min,
            "s_max": s_max, "v_min": v_min, "v_max": v_max, "mask_fn": current_mask}


def attach_morph_lab(source_ui, hsv_ui):
    morph_dropdown = widgets.Dropdown(
        options=[("MORPH_OPEN", cv2.MORPH_OPEN), ("MORPH_CLOSE", cv2.MORPH_CLOSE),
                 ("ERODE", cv2.MORPH_ERODE), ("DILATE", cv2.MORPH_DILATE)],
        value=cv2.MORPH_OPEN, description="Islem:",
    )
    kernel_size = widgets.IntSlider(value=5, min=1, max=15, step=2, description="Kernel:", continuous_update=False)
    iterations = widgets.IntSlider(value=1, min=1, max=5, step=1, description="Tekrar:", continuous_update=False)

    aciklamalar = {
        cv2.MORPH_OPEN:  "OPEN (erozyon + dilatasyon): Kucuk gurultu noktalarini ve ince baglantilari siler.",
        cv2.MORPH_CLOSE: "CLOSE (dilatasyon + erozyon): Nesne icindeki delikleri ve bogaz bolgeleri doldurur.",
        cv2.MORPH_ERODE: "ERODE: Maskeyi kucultir, parlak alanlarin sinirlarini iceriye ceker.",
        cv2.MORPH_DILATE: "DILATE: Maskeyi buyutir, yakin parcalari birlestir.",
    }

    def render(operation, kernel_size, iterations, revision, _preset, _hmin, _hmax, _smin, _smax, _vmin, _vmax):
        img = get_current_image()
        mask, _ = hsv_ui["mask_fn"](img)
        processed = cv2.morphologyEx(mask, operation, np.ones(kernel_from_size(kernel_size), np.uint8), iterations=int(iterations))
        result = cv2.bitwise_and(img, img, mask=processed)
        metrics = connected_component_stats(processed)
        show_panels([
            {"image": mask, "title": "Ham mask", "cmap": "gray"},
            {"image": processed, "title": "Islem sonrasi mask", "cmap": "gray"},
            {"image": result, "title": "Maskeli sonuc"},
        ], ncols=3, figsize=(15, 4), suptitle="Morfoloji Playground")
        print(f"Beyaz orani=%{metrics['white_ratio']:.1f} | bilesen={metrics['component_count']} | en buyuk={metrics['largest_component']} px")
        print(aciklamalar.get(operation, ""))

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>🔧 3) Morfoloji Operasyonları</h3>
        <p>Bir üstteki HSV eşiklerini değiştir, ardından morfoloji ile maskeyi temizle veya büyüt.<br>
        <b>Önerilen akış:</b> <code>OPEN</code> ile gürültüyü sil → <code>CLOSE</code> ile delikleri kapat.</p>
        <table style="border-collapse:collapse;font-size:13px;margin-top:4px">
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>MORPH_OPEN</b></td><td>Küçük gürültü noktaları için iyi başlangıç</td></tr>
          <tr><td style="padding:4px 12px"><b>MORPH_CLOSE</b></td><td>Nesne içi delikleri kapatır</td></tr>
          <tr style="background:#e8f4fd"><td style="padding:4px 12px"><b>ERODE</b></td><td>Maskeyi küçültür</td></tr>
          <tr><td style="padding:4px 12px"><b>DILATE</b></td><td>Maskeyi büyütür</td></tr>
        </table>
        """),
        widgets.HBox([morph_dropdown, kernel_size, iterations]),
    ])
    output = widgets.interactive_output(
        render,
        {"operation": morph_dropdown, "kernel_size": kernel_size, "iterations": iterations,
         "revision": source_ui["image_revision"], "_preset": hsv_ui["preset"],
         "_hmin": hsv_ui["h_min"], "_hmax": hsv_ui["h_max"], "_smin": hsv_ui["s_min"],
         "_smax": hsv_ui["s_max"], "_vmin": hsv_ui["v_min"], "_vmax": hsv_ui["v_max"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# Edge & Contour (Notebook 03)
# ---------------------------------------------------------------------------

def attach_edge_lab(source_ui):
    focus_dropdown = widgets.Dropdown(options=["Canny", "Sobel", "Laplacian"], value="Canny", description="Odak:")
    blur_kernel = widgets.IntSlider(value=5, min=1, max=15, step=2, description="Blur k:", continuous_update=False)
    canny_t1 = widgets.IntSlider(value=50, min=0, max=255, step=5, description="Canny t1:", continuous_update=False)
    canny_t2 = widgets.IntSlider(value=150, min=0, max=255, step=5, description="Canny t2:", continuous_update=False)
    sobel_kernel = widgets.IntSlider(value=3, min=1, max=7, step=2, description="Sobel k:", continuous_update=False)
    laplacian_kernel = widgets.IntSlider(value=3, min=1, max=7, step=2, description="Laplace k:", continuous_update=False)

    aciklamalar = {
        "Canny": "Canny: Cift esik + NMS ile ince, net kenarlar uretir. Genel baslangic icin en iyi secim.",
        "Sobel": "Sobel: X ve Y yonunde turev alir. Yon bilgisini ayri ayri gormek istersen kullan.",
        "Laplacian": "Laplacian: Tum yonlerde ikinci turev. Hizli on kontrol icin faydali ama gurultuye cok hassas.",
    }

    def render(focus, blur_kernel, canny_t1, canny_t2, sobel_kernel, laplacian_kernel, revision):
        img = get_current_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, kernel_from_size(blur_kernel), 0)
        canny = cv2.Canny(blurred, canny_t1, canny_t2)
        sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
        sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
        sobel_x_abs = np.uint8(np.absolute(sobel_x))
        sobel_y_abs = np.uint8(np.absolute(sobel_y))
        sobel_mag = np.uint8(np.clip(cv2.magnitude(sobel_x, sobel_y), 0, 255))
        laplacian = np.uint8(np.absolute(cv2.Laplacian(blurred, cv2.CV_64F, ksize=laplacian_kernel)))
        show_panels([
            {"image": img, "title": "Orijinal"},
            {"image": canny, "title": "Canny", "cmap": "gray"},
            {"image": sobel_x_abs, "title": "Sobel X", "cmap": "gray"},
            {"image": sobel_y_abs, "title": "Sobel Y", "cmap": "gray"},
            {"image": sobel_mag, "title": "Sobel magnitude", "cmap": "gray"},
            {"image": laplacian, "title": "Laplacian", "cmap": "gray"},
        ], ncols=3, figsize=(15, 9), suptitle="Edge Karsilastirmasi")
        print(aciklamalar[focus])
        print(f"Canny kenar piksel sayisi: {int(canny.sum() / 255)}")

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>🔍 1) Kenar Tespiti Playground</h3>
        <p>Aynı sahnede Canny, Sobel ve Laplacian'ı bir arada gör.<br>
        Blur ve threshold değiştikçe kenar sayısı nasıl değişiyor?</p>
        <p style="color:#c0392b"><b>⚠ Kural:</b> Kenar işlemlerini doğrudan renkli (BGR) görüntüye <em>uygulama</em> — önce gri dönüşümü yap!</p>
        """),
        widgets.HBox([focus_dropdown, blur_kernel, sobel_kernel, laplacian_kernel]),
        widgets.HBox([canny_t1, canny_t2]),
    ])
    output = widgets.interactive_output(
        render,
        {"focus": focus_dropdown, "blur_kernel": blur_kernel, "canny_t1": canny_t1, "canny_t2": canny_t2,
         "sobel_kernel": sobel_kernel, "laplacian_kernel": laplacian_kernel, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


def attach_contour_lab(source_ui):
    mask_source = widgets.Dropdown(options=["Canny", "Binary threshold"], value="Canny", description="Mask kaynak:")
    threshold_slider = widgets.IntSlider(value=110, min=0, max=255, step=5, description="Threshold:", continuous_update=False)
    contour_t1 = widgets.IntSlider(value=40, min=0, max=255, step=5, description="Canny t1:", continuous_update=False)
    contour_t2 = widgets.IntSlider(value=130, min=0, max=255, step=5, description="Canny t2:", continuous_update=False)
    min_area = widgets.IntSlider(value=120, min=0, max=5000, step=20, description="Min area:", continuous_update=False)
    retrieval = widgets.Dropdown(
        options=[("RETR_EXTERNAL", cv2.RETR_EXTERNAL), ("RETR_LIST", cv2.RETR_LIST), ("RETR_TREE", cv2.RETR_TREE)],
        value=cv2.RETR_EXTERNAL, description="Mode:",
    )
    chain_method = widgets.Dropdown(
        options=[("CHAIN_APPROX_SIMPLE", cv2.CHAIN_APPROX_SIMPLE), ("CHAIN_APPROX_NONE", cv2.CHAIN_APPROX_NONE)],
        value=cv2.CHAIN_APPROX_SIMPLE, description="Method:",
    )

    def render(mask_source, threshold_value, canny_low, canny_high, min_area, retrieval, chain_method, revision):
        img = get_current_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        if mask_source == "Binary threshold":
            _, mask = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY)
        else:
            mask = cv2.Canny(blurred, canny_low, canny_high)
        contours, hierarchy = cv2.findContours(mask, retrieval, chain_method)
        overlay = img.copy()
        kept = []
        for idx, contour in enumerate(contours, start=1):
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            peri = cv2.arcLength(contour, True)
            x, y, w, h = cv2.boundingRect(contour)
            m = cv2.moments(contour)
            cx = int(m["m10"] / m["m00"]) if m["m00"] else 0
            cy = int(m["m01"] / m["m00"]) if m["m00"] else 0
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(overlay, (cx, cy), 3, (255, 0, 0), -1)
            cv2.putText(overlay, f"#{idx}", (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            kept.append({"No": idx, "Alan(px)": int(area), "Cevre": f"{peri:.1f}", "BBox": f"{w}x{h}", "Merkez": f"({cx},{cy})"})
        show_panels([
            {"image": gray, "title": "Gray", "cmap": "gray"},
            {"image": mask, "title": "Kontur maskesi", "cmap": "gray"},
            {"image": overlay, "title": "Kontur overlay"},
        ], ncols=3, figsize=(15, 4), suptitle="Contour Analizi")
        print(f"Toplam kontur: {len(contours)} | min_area filtresi sonrasi: {len(kept)}")
        if kept:
            display(HTML(records_to_html(kept[:8], ["No", "Alan(px)", "Cevre", "BBox", "Merkez"])))
        else:
            print("Filtre sonrasi kontur kalmadi — threshold/canny/min_area degerlerini gevset.")
        if hierarchy is not None and retrieval == cv2.RETR_TREE:
            print("Not: RETR_TREE ile ic ice kontur iliskileri hierarchy arrayinde tutuluyor.")

    controls = widgets.VBox([
        widgets.HTML("""
        <h3>📐 2) Contour Analizi Playground</h3>
        <p>Mask kaynağını değiştir, <code>min_area</code> ile gürültüyü ele,<br>
        alan/çevre/merkez bilgilerinin nasıl değiştiğine bak.</p>
        <p style="color:#c0392b"><b>⚠ Kural:</b> <code>findContours</code> girişi <em>binary</em> (0 veya 255) olmalıdır!</p>
        """),
        widgets.HBox([mask_source, threshold_slider, min_area]),
        widgets.HBox([contour_t1, contour_t2]),
        widgets.HBox([retrieval, chain_method]),
    ])
    output = widgets.interactive_output(
        render,
        {"mask_source": mask_source, "threshold_value": threshold_slider, "canny_low": contour_t1,
         "canny_high": contour_t2, "min_area": min_area, "retrieval": retrieval,
         "chain_method": chain_method, "revision": source_ui["image_revision"]},
    )
    display(controls, output)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "ensure_widgets",
    "make_source_panel",
    "attach_pixel_lab",
    "attach_imread_lab",
    "attach_color_lab",
    "attach_blur_lab",
    "attach_brightness_lab",
    "attach_contrast_lab",
    "attach_roi_lab",
    "attach_hsv_lab",
    "attach_morph_lab",
    "attach_edge_lab",
    "attach_contour_lab",
]
