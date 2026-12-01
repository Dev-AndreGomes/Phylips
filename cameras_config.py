"""Configuração centralizada das câmeras, andares e polígonos de vagas."""

import copy
import json
import os
import pickle
import threading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VAGAS_CONFIG_PATH = os.path.join(BASE_DIR, "vagas_config.json")
_config_lock = threading.Lock()

# Parâmetros do modelo de IA (YOLOv8) e do filtro temporal
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "yolov8s.pt")
YOLO_CONFIDENCE = 0.15
VEHICLE_CLASSES = [2, 5, 7]  # 2: carro, 5: ônibus/van, 7: caminhão/picape

# Filtro assimétrico anti-flicker (considerando ~5 leituras de IA por segundo):
PERSISTENCE_OCCUPY = 4   # ~0.8s contínuo para confirmar que um carro estacionou
PERSISTENCE_FREE = 15    # ~3.0s contínuo para confirmar que a vaga desocupou

# Critérios geométricos de interseção entre veículo detectado e polígono da vaga
MIN_SPOT_OVERLAP = 0.30
MIN_BOX_OVERLAP = 0.18
MAX_BOX_AREA_RATIO = 0.55

DEFAULT_CAMERAS = [
    {
        "andar_id": 1,
        "nome": "1º Andar — Setor PCD & Principal",
        "camera_nome": "CAM 4",
        "prefix": "A",
        "picker_file": "CarParkPos_CAM4_Custom",
        "video_path": os.path.join(BASE_DIR, "assets", "cam4_andar1.mp4"),
        "base_image": os.path.join(BASE_DIR, "assets", "cam4_base.jpg"),
        "vagas": [
            {
                "codigo": "A1",
                "tipo": "PCD",
                "pts": [[75, 195], [345, 195], [345, 248], [75, 248]],
            },
            {
                "codigo": "A2",
                "tipo": "PCD",
                "pts": [[60, 305], [255, 305], [225, 440], [85, 440]],
            },
            {
                "codigo": "A3",
                "tipo": "Comum",
                "pts": [[645, 295], [798, 295], [765, 435], [695, 415]],
            },
            {
                "codigo": "A4",
                "tipo": "Comum",
                "pts": [[650, 225], [815, 225], [805, 292], [645, 292]],
            },
        ],
    },
    {
        "andar_id": 2,
        "nome": "2º Andar — Setor Interno",
        "camera_nome": "CAM 3",
        "prefix": "B",
        "picker_file": "CarParkPos_CAM3_Custom",
        "video_path": os.path.join(BASE_DIR, "assets", "cam3_andar2.mp4"),
        "base_image": os.path.join(BASE_DIR, "assets", "cam3_base.jpg"),
        "vagas": [
            {
                "codigo": "B1",
                "tipo": "Comum",
                "pts": [[25, 200], [470, 200], [460, 445], [15, 445]],
            },
            {
                "codigo": "B2",
                "tipo": "Comum",
                "pts": [[115, 95], [345, 95], [345, 165], [115, 165]],
            },
            {
                "codigo": "B3",
                "tipo": "Comum",
                "pts": [[525, 250], [788, 275], [775, 450], [510, 450]],
            },
            {
                "codigo": "B4",
                "tipo": "Comum",
                "pts": [[655, 140], [795, 140], [790, 255], [650, 240]],
            },
            {
                "codigo": "B5",
                "tipo": "Comum",
                "pts": [[286, 30], [362, 30], [362, 85], [286, 85]],
            },
            {
                "codigo": "B6",
                "tipo": "Comum",
                "pts": [[366, 30], [436, 30], [436, 85], [366, 85]],
            },
            {
                "codigo": "B7",
                "tipo": "Comum",
                "pts": [[440, 30], [512, 30], [512, 85], [440, 85]],
            },
        ],
    },
]


def _normalize_vagas(raw_vagas: list[dict], prefix: str) -> list[dict]:
    normalized = []
    seen_codes = set()
    for idx, vaga in enumerate(raw_vagas):
        pts = vaga.get("pts", [])
        if len(pts) != 4:
            continue
        clean_pts = [[int(pt[0]), int(pt[1])] for pt in pts]
        codigo = str(vaga.get("codigo") or f"{prefix}{idx + 1}").strip()[:16]
        if not codigo or codigo in seen_codes:
            codigo = f"{prefix}{idx + 1}"
        seen_codes.add(codigo)
        tipo = "PCD" if str(vaga.get("tipo", "")).upper() == "PCD" else "Comum"
        normalized.append({"codigo": codigo, "tipo": tipo, "pts": clean_pts})
    return normalized


def _load_json_overrides() -> dict:
    if not os.path.exists(VAGAS_CONFIG_PATH):
        return {}
    try:
        with open(VAGAS_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_camera_vagas(andar_id: int) -> list[dict]:
    """Retorna a lista de vagas ativa para o andar (JSON custom > pickle legado > padrão)."""
    cam_def = next((c for c in DEFAULT_CAMERAS if c["andar_id"] == andar_id), None)
    if cam_def is None:
        return []

    prefix = cam_def["prefix"]
    with _config_lock:
        overrides = _load_json_overrides()
        key = str(andar_id)
        if key in overrides and isinstance(overrides[key], list):
            return _normalize_vagas(overrides[key], prefix)

        picker_path = os.path.join(BASE_DIR, cam_def["picker_file"])
        if os.path.exists(picker_path):
            try:
                with open(picker_path, "rb") as f:
                    pts_list = pickle.load(f)
                if pts_list:
                    return [
                        {
                            "codigo": f"{prefix}{idx + 1}",
                            "tipo": "Comum",
                            "pts": [[int(p[0]), int(p[1])] for p in pts],
                        }
                        for idx, pts in enumerate(pts_list)
                        if len(pts) == 4
                    ]
            except Exception:
                pass

    return copy.deepcopy(cam_def["vagas"])


def save_camera_vagas(andar_id: int, raw_vagas: list[dict]) -> list[dict]:
    """Valida e salva as vagas customizadas do andar em vagas_config.json."""
    cam_def = next((c for c in DEFAULT_CAMERAS if c["andar_id"] == andar_id), None)
    if cam_def is None:
        raise ValueError(f"Andar {andar_id} não encontrado.")

    cleaned = _normalize_vagas(raw_vagas, cam_def["prefix"])
    with _config_lock:
        overrides = _load_json_overrides()
        overrides[str(andar_id)] = cleaned
        with open(VAGAS_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(overrides, f, indent=2, ensure_ascii=False)
    return cleaned


def reset_camera_vagas(andar_id: int) -> list[dict]:
    """Remove customização do andar e restaura as vagas padrão."""
    cam_def = next((c for c in DEFAULT_CAMERAS if c["andar_id"] == andar_id), None)
    if cam_def is None:
        raise ValueError(f"Andar {andar_id} não encontrado.")

    with _config_lock:
        overrides = _load_json_overrides()
        overrides.pop(str(andar_id), None)
        with open(VAGAS_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(overrides, f, indent=2, ensure_ascii=False)
    return copy.deepcopy(cam_def["vagas"])


def get_cameras() -> list[dict]:
    """Retorna todas as câmeras com as vagas carregadas no momento."""
    cameras = []
    for cam_def in DEFAULT_CAMERAS:
        cam = copy.deepcopy(cam_def)
        cam["vagas"] = get_camera_vagas(cam_def["andar_id"])
        cameras.append(cam)
    return cameras


CAMERAS = get_cameras()
