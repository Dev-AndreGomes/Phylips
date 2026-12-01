"""Servidor Web Flask + API + Streaming ao Vivo + Editor Interativo de Vagas."""

import os
import time
from flask import Flask, Response, jsonify, render_template, request, send_file

import cameras_config as cfg
import database
from detector import detector_manager

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True


def _mjpeg_stream(andar_id: int, raw: bool = False):
    """Gerador de stream MJPEG para exibir a câmera em tempo real no navegador."""
    try:
        while True:
            frame_bytes = (
                detector_manager.get_raw_jpeg_frame(andar_id)
                if raw
                else detector_manager.get_jpeg_frame(andar_id)
            )
            if frame_bytes is not None:
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                )
                yield header + frame_bytes + b"\r\n"
            time.sleep(0.08)
    except GeneratorExit:
        return


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/editor")
def editor():
    return render_template("editor.html")


@app.route("/api/vagas")
def get_vagas():
    try:
        resp = jsonify(database.get_dashboard_data())
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return resp
    except Exception as exc:
        return jsonify({"erro": f"Falha ao consultar banco: {exc}"}), 500


@app.route("/api/reset-historico", methods=["POST"])
def clear_history():
    database.reset_historico()
    return jsonify({"ok": True})


@app.route("/api/cameras")
def list_cameras():
    cameras = [
        {
            "andar_id": cam["andar_id"],
            "nome": cam["nome"],
            "camera_nome": cam["camera_nome"],
            "prefix": cam["prefix"],
            "vagas": cam["vagas"],
        }
        for cam in cfg.get_cameras()
    ]
    resp = jsonify({"cameras": cameras})
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.route("/api/cameras/<int:andar_id>/base_image")
def get_base_image(andar_id: int):
    cam = next((c for c in cfg.DEFAULT_CAMERAS if c["andar_id"] == andar_id), None)
    if cam is None or not os.path.exists(cam["base_image"]):
        return jsonify({"erro": "Imagem base da câmera não encontrada"}), 404
    resp = send_file(cam["base_image"], mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/cameras/<int:andar_id>/vagas", methods=["GET", "POST", "DELETE"])
def manage_camera_vagas(andar_id: int):
    cam = next((c for c in cfg.DEFAULT_CAMERAS if c["andar_id"] == andar_id), None)
    if cam is None:
        return jsonify({"erro": "Andar não encontrado"}), 404

    if request.method == "GET":
        return jsonify({"andar_id": andar_id, "vagas": cfg.get_camera_vagas(andar_id)})

    if request.method == "DELETE":
        restored = cfg.reset_camera_vagas(andar_id)
        detector_manager.reload_vagas(andar_id, restored)
        return jsonify({"ok": True, "vagas": restored})

    payload = request.get_json(silent=True) or {}
    raw_vagas = payload.get("vagas", [])
    if not isinstance(raw_vagas, list):
        return jsonify({"erro": "Campo 'vagas' deve ser uma lista"}), 400

    saved = cfg.save_camera_vagas(andar_id, raw_vagas)
    detector_manager.reload_vagas(andar_id, saved)
    return jsonify({"ok": True, "vagas": saved})


@app.route("/video_feed/<int:andar_id>")
def video_feed(andar_id: int):
    resp = Response(
        _mjpeg_stream(andar_id, raw=False),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.route("/video_raw/<int:andar_id>")
def video_raw(andar_id: int):
    resp = Response(
        _mjpeg_stream(andar_id, raw=True),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


if __name__ == "__main__":
    print("Inicializando banco de dados SQLite e motor YOLOv8...")
    detector_manager.start_all(reset_history=True)
    print("Sistema pronto! Acesse no navegador: http://127.0.0.1:5000")
    print("Para selecionar/editar os campos das vagas, acesse: http://127.0.0.1:5000/editor")
    try:
        app.run(debug=False, host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
    finally:
        detector_manager.stop_all()
