"""Demarcador de vagas no desktop (OpenCV) integrado ao vagas_config.json.

Dica: você também pode demarcar os campos direto pelo site em http://127.0.0.1:5000/editor
"""

import cv2
import numpy as np
import cameras_config as cfg


def main() -> None:
    cameras = cfg.get_cameras()
    cam_idx = 0
    current_points: list[tuple[int, int]] = []

    def load_cam(idx: int):
        nonlocal cam_idx, current_points
        cam_idx = idx % len(cameras)
        current_points = []
        cam = cameras[cam_idx]
        vagas = cfg.get_camera_vagas(cam["andar_id"])
        return cam, vagas

    cam, vagas = load_cam(0)

    def next_code() -> str:
        prefix = cam["prefix"]
        usados = {v["codigo"] for v in vagas}
        n = 1
        while f"{prefix}{n}" in usados:
            n += 1
        return f"{prefix}{n}"

    def mouse_click(events, x, y, flags, params):
        nonlocal current_points, vagas
        if events == cv2.EVENT_LBUTTONDOWN:
            current_points.append((x, y))
            if len(current_points) == 4:
                vagas.append({
                    "codigo": next_code(),
                    "tipo": "Comum",
                    "pts": [[pt[0], pt[1]] for pt in current_points],
                })
                current_points = []
                vagas = cfg.save_camera_vagas(cam["andar_id"], vagas)

        elif events == cv2.EVENT_RBUTTONDOWN:
            if current_points:
                current_points = []
            else:
                for i, v in enumerate(vagas):
                    poly_arr = np.array(v["pts"], dtype=np.int32)
                    if cv2.pointPolygonTest(poly_arr, (x, y), False) >= 0:
                        vagas.pop(i)
                        vagas = cfg.save_camera_vagas(cam["andar_id"], vagas)
                        break

    win_name = "Demarcador de Vagas (1/2 troca camera | Q sai)"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, mouse_click)

    while True:
        img = cv2.imread(cam["base_image"])
        if img is None:
            print(f"Erro: não foi possível carregar {cam['base_image']}")
            break

        for v in vagas:
            poly_arr = np.array(v["pts"], dtype=np.int32)
            cor = (255, 180, 0) if v.get("tipo") == "PCD" else (255, 0, 255)
            cv2.polylines(img, [poly_arr], isClosed=True, color=cor, thickness=2)
            label = f"{v['codigo']} ({v.get('tipo', 'Comum')})"
            cv2.putText(img, label, tuple(v["pts"][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

        for pt in current_points:
            cv2.circle(img, pt, 5, (0, 255, 255), -1)

        if len(current_points) > 1:
            cv2.polylines(img, [np.array(current_points, dtype=np.int32)], isClosed=False, color=(0, 255, 255), thickness=2)

        cv2.rectangle(img, (0, 0), (img.shape[1], 58), (15, 23, 42), -1)
        cv2.putText(img, f"{cam['nome']} | Vagas: {len(vagas)} | Pontos: {len(current_points)}/4", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 2)
        cv2.putText(img, "Esq: ponto | Dir: apaga | 1/2: muda andar | P: PCD | C: limpar tudo | R: padrao | Q: sair", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

        cv2.imshow(win_name, img)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("1"):
            cam, vagas = load_cam(0)
        elif key == ord("2") and len(cameras) > 1:
            cam, vagas = load_cam(1)
        elif key == ord("p") and vagas:
            vagas[-1]["tipo"] = "PCD" if vagas[-1].get("tipo") != "PCD" else "Comum"
            vagas = cfg.save_camera_vagas(cam["andar_id"], vagas)
        elif key == ord("c"):
            vagas = cfg.save_camera_vagas(cam["andar_id"], [])
            current_points = []
        elif key == ord("r"):
            vagas = cfg.reset_camera_vagas(cam["andar_id"])
            current_points = []

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
