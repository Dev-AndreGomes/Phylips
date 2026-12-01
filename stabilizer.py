"""Estabilizador de vídeo para compensar tremores de câmera na mão.

Alinha cada frame ao frame inicial usando SIFT + FLANN + Homografia RANSAC,
mantendo as vagas demarcadas exatamente na mesma posição ao longo do vídeo.
"""

import sys
import cv2
import numpy as np


def stabilize_video(input_path: str, output_path: str, target_fps: float = 20.0) -> tuple[int, int, int]:
    """Estabiliza um vídeo compensando movimento de câmera e salva em output_path.

    Retorna (largura, altura, frames_salvos).
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir o vídeo: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    step = max(1, round(src_fps / target_fps))
    actual_out_fps = src_fps / step

    ok, frame0 = cap.read()
    if not ok or frame0 is None:
        cap.release()
        raise RuntimeError(f"Falha ao ler o primeiro frame de {input_path}")

    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1200)
    kp0, des0 = sift.detectAndCompute(gray0, None)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, actual_out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Não foi possível criar o vídeo de saída: {output_path}")

    writer.write(frame0)
    saved_count = 1
    last_H = np.eye(3, dtype=np.float64)

    frame_idx = 1
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if frame_idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kp, des = sift.detectAndCompute(gray, None)

            H = None
            if des is not None and len(kp) >= 15:
                matches = flann.knnMatch(des0, des, k=2)
                good = [m for m, n in matches if m.distance < 0.72 * n.distance]
                if len(good) >= 15:
                    src_pts = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    H_est, inliers = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 2.5)
                    if H_est is not None and inliers is not None and int(inliers.sum()) >= 12:
                        # Validação simples de sanidade para descartar homografias degeneradas
                        if 0.7 < abs(np.linalg.det(H_est[:2, :2])) < 1.4:
                            H = H_est

            if H is None:
                H = last_H
            else:
                last_H = H

            warped = cv2.warpPerspective(frame, H, (width, height), borderMode=cv2.BORDER_REPLICATE)
            writer.write(warped)
            saved_count += 1

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[OK] {output_path}: {saved_count} frames ({width}x{height} @ {actual_out_fps:.1f} fps) de {total_frames} originais")
    return width, height, saved_count


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Uso: python stabilizer.py <video_entrada> <video_saida> [fps_alvo]")
        sys.exit(1)

    in_path = sys.argv[1]
    out_path = sys.argv[2]
    fps = float(sys.argv[3]) if len(sys.argv) >= 4 else 20.0
    stabilize_video(in_path, out_path, target_fps=fps)
