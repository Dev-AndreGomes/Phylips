"""Motor de Visão Computacional com YOLOv8 para múltiplas câmeras de estacionamento.

Processa os vídeos de cada andar em threads paralelas, aplica filtro geométrico
de ocupação (área de contato do veículo) e estabilização temporal anti-flicker,
salva os dados no banco SQLite e gera frames anotados para streaming no site.
"""

import copy
import json
import os
import threading
import time
import cv2
import numpy as np
from ultralytics import YOLO

import cameras_config as cfg
import database

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "parking_data.json")

_yolo_model = None
_yolo_lock = threading.Lock()
_json_lock = threading.Lock()


def get_yolo_model() -> YOLO:
    """Carrega o modelo YOLOv8 apenas uma vez e compartilha entre câmeras."""
    global _yolo_model
    with _yolo_lock:
        if _yolo_model is None:
            _yolo_model = YOLO(cfg.YOLO_MODEL_PATH)
        return _yolo_model


def _sync_json_snapshot() -> None:
    """Mantém o parking_data.json atualizado em paralelo ao banco SQLite."""
    with _json_lock:
        try:
            data = database.get_dashboard_data()
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        except Exception:
            pass


class CameraWorker:
    """Worker dedicado a processar o vídeo de um andar específico."""

    def __init__(self, cam_cfg: dict):
        self.andar_id: int = cam_cfg["andar_id"]
        self.nome: str = cam_cfg["nome"]
        self.camera_nome: str = cam_cfg["camera_nome"]
        self.video_path: str = cam_cfg["video_path"]
        self.base_image_path: str = cam_cfg.get("base_image", "")
        self.vagas: list[dict] = copy.deepcopy(cam_cfg["vagas"])

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._vagas_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_raw_jpeg: bytes | None = None
        self._latest_bgr: np.ndarray | None = None

        if self.base_image_path and os.path.exists(self.base_image_path):
            base_img = cv2.imread(self.base_image_path)
            if base_img is not None:
                ok_base, buf_base = cv2.imencode(".jpg", base_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_base:
                    raw_bytes = buf_base.tobytes()
                    self._latest_raw_jpeg = raw_bytes
                    self._latest_jpeg = raw_bytes
                    self._latest_bgr = base_img

        self._masks_built = False
        self._spot_masks: list[np.ndarray] = []
        self._spot_areas: list[int] = []
        self._spot_pts: list[np.ndarray] = []

        self._status: list[bool] | None = None
        self._counters: list[int] = [0] * len(self.vagas)
        self._last_ratios: list[float] = [0.0] * len(self.vagas)
        self._last_boxes: list[tuple[int, int, int, int, float]] = []

    def update_vagas(self, novas_vagas: list[dict]) -> None:
        """Atualiza os polígonos das vagas em tempo real sem reiniciar o servidor."""
        with self._vagas_lock:
            self.vagas = copy.deepcopy(novas_vagas)
            self._masks_built = False
            self._status = None
            self._counters = [0] * len(self.vagas)
            self._last_ratios = [0.0] * len(self.vagas)

            # Sincroniza imediatamente as novas vagas no banco para resposta instantânea na UI
            vagas_estado = [
                {
                    "codigo": v["codigo"],
                    "tipo": v.get("tipo", "Comum"),
                    "ocupada": False,
                    "sobreposicao": 0.0,
                }
                for v in self.vagas
            ]
            database.upsert_andar_e_vagas(
                andar_id=self.andar_id,
                andar_nome=self.nome,
                camera_nome=self.camera_nome,
                vagas_estado=vagas_estado,
            )
            _sync_json_snapshot()

    def _build_masks(self, h: int, w: int) -> None:
        self._spot_masks = []
        self._spot_areas = []
        self._spot_pts = []
        for vaga in self.vagas:
            pts_arr = np.array(vaga["pts"], dtype=np.int32)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts_arr], 255)
            self._spot_masks.append(mask)
            self._spot_areas.append(max(1, cv2.countNonZero(mask)))
            self._spot_pts.append(pts_arr)
        self._masks_built = True

    def _detect_vehicles(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        h, w = frame.shape[:2]
        frame_area = h * w
        model = get_yolo_model()
        with _yolo_lock:
            results = model(
                frame,
                classes=cfg.VEHICLE_CLASSES,
                conf=cfg.YOLO_CONFIDENCE,
                imgsz=640,
                verbose=False,
            )[0]

        boxes: list[tuple[int, int, int, int, float]] = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area > cfg.MAX_BOX_AREA_RATIO * frame_area:
                continue
            boxes.append((x1, y1, x2, y2, float(box.conf[0])))
        return boxes

    def _evaluate_frame(self, frame: np.ndarray, boxes: list[tuple[int, int, int, int, float]]) -> list[bool]:
        h, w = frame.shape[:2]
        if not self._masks_built:
            self._build_masks(h, w)

        if not self.vagas:
            return []

        box_masks: list[tuple[np.ndarray, int]] = []
        for (x1, y1, x2, y2, _) in boxes:
            bh = y2 - y1
            y_top = y1 + int(0.15 * bh) if bh > 120 else y1
            bm = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(bm, (max(0, x1), max(0, y_top)), (min(w, x2), min(h, y2)), 255, -1)
            ba = max(1, cv2.countNonZero(bm))
            box_masks.append((bm, ba))

        raw_occupied: list[bool] = []
        for idx in range(len(self.vagas)):
            sm = self._spot_masks[idx]
            sa = self._spot_areas[idx]
            occupied = False
            best_overlap = 0.0

            for bm, ba in box_masks:
                inter = cv2.countNonZero(cv2.bitwise_and(sm, bm))
                spot_ratio = inter / sa
                box_ratio = inter / ba
                if spot_ratio > best_overlap:
                    best_overlap = spot_ratio
                if spot_ratio >= cfg.MIN_SPOT_OVERLAP and box_ratio >= cfg.MIN_BOX_OVERLAP:
                    occupied = True
                    break

            self._last_ratios[idx] = best_overlap * 100.0
            raw_occupied.append(occupied)

        return raw_occupied

    def _update_temporal_state(self, raw_occupied: list[bool]) -> bool:
        """Aplica filtro de persistência temporal e retorna True se houve mudança."""
        if self._status is None:
            self._status = list(raw_occupied)
            return True

        changed = False
        for i, val in enumerate(raw_occupied):
            if val != self._status[i]:
                self._counters[i] += 1
                needed = cfg.PERSISTENCE_OCCUPY if val else cfg.PERSISTENCE_FREE
                if self._counters[i] >= needed:
                    self._status[i] = val
                    self._counters[i] = 0
                    changed = True
            else:
                self._counters[i] = 0
        return changed

    def _annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        vis = frame.copy()
        overlay = frame.copy()

        for (x1, y1, x2, y2, _) in self._last_boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 200, 0), 1)

        livres = 0
        total = len(self.vagas)
        if not self._masks_built:
            self._build_masks(frame.shape[0], frame.shape[1])

        for i, vaga in enumerate(self.vagas):
            pts = self._spot_pts[i]
            ocupada = self._status[i] if (self._status is not None and i < len(self._status)) else False
            if ocupada:
                color = (0, 0, 235)
            else:
                color = (0, 215, 0)
                livres += 1

            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)

            x, y, _, _ = cv2.boundingRect(pts)
            label = f"{vaga['codigo']}"
            if vaga.get("tipo") == "PCD":
                label += " PCD"
            lx = x + 6
            ly = max(22, y + 20)
            cv2.rectangle(vis, (lx - 4, ly - 15), (lx + len(label) * 9 + 6, ly + 5), (15, 23, 42), -1)
            cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

        hud_text = f"{self.camera_nome} | {self.nome} | Livres: {livres}/{total}"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (15, 23, 42), -1)
        cv2.putText(vis, hud_text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (248, 250, 252), 1, cv2.LINE_AA)
        return vis

    def _persist(self) -> None:
        if self._status is None:
            return
        vagas_estado = [
            {
                "codigo": self.vagas[i]["codigo"],
                "tipo": self.vagas[i].get("tipo", "Comum"),
                "ocupada": self._status[i],
                "sobreposicao": self._last_ratios[i] if i < len(self._last_ratios) else 0.0,
            }
            for i in range(min(len(self.vagas), len(self._status)))
        ]
        database.upsert_andar_e_vagas(
            andar_id=self.andar_id,
            andar_nome=self.nome,
            camera_nome=self.camera_nome,
            vagas_estado=vagas_estado,
        )
        _sync_json_snapshot()

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"[ERRO] Não foi possível abrir vídeo da {self.camera_nome}: {self.video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        frame_delay = 1.0 / min(fps, 18.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = 0
        last_db_sync = 0.0

        while not self._stop_event.is_set():
            t_start = time.time()

            if frame_count > 0 and cap.get(cv2.CAP_PROP_POS_FRAMES) >= frame_count - 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue

            if frame_idx % 3 == 0 or self._status is None:
                boxes = self._detect_vehicles(frame)
                with self._vagas_lock:
                    self._last_boxes = boxes
                    raw_occupied = self._evaluate_frame(frame, boxes)
                    changed = self._update_temporal_state(raw_occupied)

                    now = time.time()
                    if changed or (now - last_db_sync) >= 1.5:
                        self._persist()
                        last_db_sync = now

            with self._vagas_lock:
                annotated = self._annotate_frame(frame)

            ok_raw, buf_raw = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            ok_jpg, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_jpg:
                with self._frame_lock:
                    self._latest_jpeg = buf.tobytes()
                    if ok_raw:
                        self._latest_raw_jpeg = buf_raw.tobytes()
                    self._latest_bgr = annotated

            frame_idx += 1
            elapsed = time.time() - t_start
            sleep_for = frame_delay - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        cap.release()

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name=f"Worker-{self.camera_nome}")
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def get_latest_raw_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_raw_jpeg

    def get_latest_bgr(self) -> np.ndarray | None:
        with self._frame_lock:
            return None if self._latest_bgr is None else self._latest_bgr.copy()


class ParkingDetectorManager:
    """Gerencia todas as câmeras do estacionamento simultaneamente."""

    def __init__(self):
        self.workers: dict[int, CameraWorker] = {
            cam["andar_id"]: CameraWorker(cam) for cam in cfg.get_cameras()
        }
        self._started = False
        self._start_lock = threading.Lock()

    def start_all(self, reset_history: bool = True) -> None:
        with self._start_lock:
            if self._started:
                return
            database.init_db()
            if reset_history:
                database.reset_all_runtime_data()
            get_yolo_model()
            for worker in self.workers.values():
                worker.start()
            self._started = True

    def stop_all(self) -> None:
        for worker in self.workers.values():
            worker.stop()
        self._started = False

    def reload_vagas(self, andar_id: int, novas_vagas: list[dict]) -> None:
        """Recarrega as vagas de um andar específico em tempo real."""
        worker = self.workers.get(andar_id)
        if worker is not None:
            worker.update_vagas(novas_vagas)

    def get_jpeg_frame(self, andar_id: int) -> bytes | None:
        worker = self.workers.get(andar_id)
        return worker.get_latest_jpeg() if worker else None

    def get_raw_jpeg_frame(self, andar_id: int) -> bytes | None:
        worker = self.workers.get(andar_id)
        return worker.get_latest_raw_jpeg() if worker else None

    def get_bgr_frame(self, andar_id: int) -> np.ndarray | None:
        worker = self.workers.get(andar_id)
        return worker.get_latest_bgr() if worker else None


detector_manager = ParkingDetectorManager()
