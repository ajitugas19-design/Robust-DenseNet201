import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

try:
    from transformers import CLIPModel, CLIPProcessor
    HAS_CLIP = True
except ImportError:
    HAS_CLIP = False

app = Flask(__name__)

# ====== KONFIGURASI MODEL UTAMA ======
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hasil_training" / "skenario2_albumentations_best.pt"

IMG_SIZE = (224, 224)
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# Ambang batas validasi khusus citra kuku
MIN_NAIL_CLIP_SCORE = 0.65      # Minimal 65% kecocokan sebagai foto kuku/jari
MIN_CLASS_CONFIDENCE = 55.0     # Minimal 55% confidence pada kelas penyakit teratas
MAX_NORMALIZED_ENTROPY = 0.72   # Maksimal sebaran ketidakpastian antar 9 kelas

CLASS_NAMES = [
    "beau_s line",
    "black line",
    "clubbing",
    "mees_ line",
    "normal",
    "onycholysis",
    "other",
    "terry_s nail",
    "white spot",
]

CLASS_INFO = {
    "beau_s line": "Garis lekukan melintang pada lempeng kuku yang berkaitan dengan gangguan pertumbuhan matriks kuku sementara.",
    "black line": "Garis pigmentasi gelap memanjang (melanonychia) pada lempeng kuku yang memerlukan evaluasi klinis lanjutan.",
    "clubbing": "Pembesaran ujung jari disertai pelengkungan lempeng kuku ke bawah yang sering dikaitkan dengan kondisi kardiopulmoner.",
    "mees_ line": "Pita putih melintang pada lempeng kuku yang dapat berkaitan dengan gangguan metabolik atau paparan zat tertentu.",
    "normal": "Struktur, warna, dan permukaan lempeng kuku tampak sehat tanpa indikasi kelainan morfologis.",
    "onycholysis": "Terlepasnya lempeng kuku dari dasar kuku (nail bed) yang umumnya dimulai dari tepi distal kuku.",
    "other": "Variasi atau kondisi morfologi kuku lain di luar delapan kategori utama.",
    "terry_s nail": "Sebagian besar lempeng kuku tampak putih buram dengan pita kemerahan atau kecokelatan tipis di ujung distal.",
    "white spot": "Bintik atau bercak putih kecil (leukonychia punctata) pada lempeng kuku, umumnya akibat trauma ringan.",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INFER_TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_densenet201(num_classes: int, with_dropout: bool = True) -> nn.Module:
    model = models.densenet201(weights=None)
    in_features = model.classifier.in_features
    if with_dropout:
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.classifier = nn.Linear(in_features, num_classes)
    return model


def load_pytorch_checkpoint(pt_path: Path):
    if not pt_path.exists():
        return None, False, "Model Belum Tersedia"

    try:
        checkpoint = torch.load(pt_path, map_location=DEVICE, weights_only=False)

        if isinstance(checkpoint, nn.Module):
            model = checkpoint.to(DEVICE)
            model.eval()
            return model, True, "Model Siap • DenseNet201"

        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            return None, False, "Format Model Tidak Valid"

        cleaned_state = {
            k.replace("module.", "", 1): v for k, v in state_dict.items()
        }

        has_seq_classifier = "classifier.1.weight" in cleaned_state
        model = build_densenet201(len(CLASS_NAMES), with_dropout=has_seq_classifier)
        model.load_state_dict(cleaned_state, strict=True)
        model.to(DEVICE)
        model.eval()
        return model, True, "Model Siap • DenseNet201"
    except Exception:
        return None, False, "Gagal Memuat Model"


def load_nail_gatekeeper():
    """Memuat model CLIP untuk memfilter apakah citra merupakan foto kuku."""
    if not HAS_CLIP:
        return None, None
    try:
        model_id = "openai/clip-vit-base-patch32"
        processor = CLIPProcessor.from_pretrained(model_id)
        clip_model = CLIPModel.from_pretrained(model_id).to(DEVICE)
        clip_model.eval()
        return clip_model, processor
    except Exception:
        return None, None


MODEL, MODEL_LOADED, MODEL_STATUS = load_pytorch_checkpoint(MODEL_PATH)
CLIP_MODEL, CLIP_PROCESSOR = load_nail_gatekeeper()

NAIL_PROMPTS = [
    "a close-up macro photo of a human fingernail or toenail",
    "a medical photo of nail disease or finger nail condition",
    "a photo of a human face, portrait, or selfie",
    "a photo of scenery, nature, animals, food, vehicles, or household objects",
    "a screenshot, text document, chart, logo, or cartoon illustration",
]


def is_valid_nail_image(pil_img: Image.Image) -> tuple[bool, str]:
    """Memvalidasi apakah citra yang diunggah adalah foto kuku manusia."""
    if CLIP_MODEL is None or CLIP_PROCESSOR is None:
        return True, "OK"

    inputs = CLIP_PROCESSOR(
        text=NAIL_PROMPTS,
        images=pil_img,
        return_tensors="pt",
        padding=True,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = CLIP_MODEL(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0].cpu().numpy()

    nail_score = float(probs[0] + probs[1])

    if nail_score < MIN_NAIL_CLIP_SCORE:
        return False, (
            f"Gambar tidak terdeteksi sebagai kuku manusia (skor kesesuaian kuku: {nail_score * 100:.1f}%). "
            "Harap unggah foto close-up kuku jari tangan atau kaki yang jelas."
        )

    return True, "Valid"


def analyze_image_quality(pil_img: Image.Image) -> dict:
    """Mengevaluasi resolusi asli, kecerahan, ketajaman (blur), dan noise citra."""
    width, height = pil_img.size
    gray = np.asarray(pil_img.convert("L"), dtype=np.float32)

    brightness_val = float(np.mean(gray))
    if brightness_val < 65:
        brightness_label = "Gelap"
    elif brightness_val > 200:
        brightness_label = "Terlalu Terang"
    else:
        brightness_label = "Optimal"

    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        laplacian = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        sharpness_val = float(np.var(laplacian))
    else:
        sharpness_val = 0.0

    if sharpness_val < 80:
        sharpness_label = "Buram (Blur)"
    elif sharpness_val < 250:
        sharpness_label = "Cukup Tajam"
    else:
        sharpness_label = "Tajam"

    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        smooth = (
            gray[:-2, :-2] + gray[:-2, 1:-1] + gray[:-2, 2:]
            + gray[1:-1, :-2] + gray[1:-1, 1:-1] + gray[1:-1, 2:]
            + gray[2:, :-2] + gray[2:, 1:-1] + gray[2:, 2:]
        ) / 9.0
        noise_val = float(np.std(gray[1:-1, 1:-1] - smooth))
    else:
        noise_val = 0.0

    if noise_val > 14:
        noise_label = "Tinggi (Berbintik)"
    elif noise_val > 6:
        noise_label = "Sedang"
    else:
        noise_label = "Rendah (Bersih)"

    return {
        "resolution": f"{width} × {height} px",
        "brightness": f"{brightness_label} ({brightness_val:.1f})",
        "sharpness": f"{sharpness_label} ({sharpness_val:.1f})",
        "noise": f"{noise_label} ({noise_val:.1f})",
    }


@app.route("/")
def index():
    device_label = (
        f"GPU ({torch.cuda.get_device_name(0)})"
        if torch.cuda.is_available()
        else "CPU Mode"
    )
    return render_template(
        "index.html",
        device_info=device_label,
        model_loaded=MODEL_LOADED,
        model_status=MODEL_STATUS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({
            "is_valid_nail": False,
            "error": "File model DenseNet201 tidak ditemukan di server."
        }), 500

    if "file" not in request.files:
        return jsonify({
            "is_valid_nail": False,
            "error": "Tidak ada file citra yang dikirim."
        }), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({
            "is_valid_nail": False,
            "error": "Nama file kosong."
        }), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in VALID_EXT:
        return jsonify({
            "is_valid_nail": False,
            "error": f"Format file tidak didukung. Gunakan: {', '.join(sorted(VALID_EXT))}"
        }), 400

    try:
        raw_bytes = file.read()
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        return jsonify({
            "is_valid_nail": False,
            "error": "File gambar rusak atau tidak dapat dibaca."
        }), 400

    quality = analyze_image_quality(pil_img)

    # 1. Validasi apakah citra benar-benar foto kuku (CLIP Gatekeeper)
    is_nail, reject_reason = is_valid_nail_image(pil_img)
    if not is_nail:
        return jsonify({
            "is_valid_nail": False,
            "error": reject_reason,
            "quality": quality,
        }), 422

    # 2. Inferensi model utama DenseNet201
    input_tensor = INFER_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    results = [
        {"label": cls_name, "probability": round(float(prob) * 100, 2)}
        for cls_name, prob in zip(CLASS_NAMES, probs)
    ]
    results.sort(key=lambda item: item["probability"], reverse=True)
    top = results[0]

    # 3. Filter Out-of-Distribution (OOD): tolak jika confidence rendah atau entropy terlalu tinggi
    eps = 1e-12
    norm_entropy = float(-np.sum(probs * np.log(probs + eps)) / np.log(len(CLASS_NAMES)))
    if top["probability"] < MIN_CLASS_CONFIDENCE or norm_entropy > MAX_NORMALIZED_ENTROPY:
        return jsonify({
            "is_valid_nail": False,
            "error": (
                "Citra tidak dikenali sebagai kondisi kuku yang valid atau foto terlalu buram. "
                "Pastikan fokus kamera langsung pada lempeng kuku."
            ),
            "quality": quality,
        }), 422

    return jsonify({
        "is_valid_nail": True,
        "top_label": top["label"],
        "top_confidence": top["probability"],
        "description": CLASS_INFO.get(top["label"], ""),
        "predictions": results,
        "quality": quality,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)