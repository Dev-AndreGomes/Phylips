"""Visualizador local (janelas OpenCV) usando o mesmo motor YOLOv8 + SQLite.

Útil caso queira testar apenas as janelas OpenCV no desktop sem abrir o servidor web.
Para rodar o sistema completo com o site, execute: python app.py
"""

import time
import cv2

import cameras_config as cfg
from detector import detector_manager


def main() -> None:
    print("Iniciando motor de visão computacional (YOLOv8) e banco SQLite...")
    detector_manager.start_all(reset_history=True)
    print("Pressione 'q' em qualquer janela para encerrar.")

    try:
        while True:
            for cam in cfg.CAMERAS:
                aid = cam["andar_id"]
                frame = detector_manager.get_bgr_frame(aid)
                if frame is not None:
                    cv2.imshow(f"Andar {aid} - {cam['camera_nome']}", frame)

            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
            time.sleep(0.01)
    finally:
        detector_manager.stop_all()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
