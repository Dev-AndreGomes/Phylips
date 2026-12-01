"""Camada de persistência em SQLite para o sistema de estacionamento.

Armazena o status atual por andar, o status individual de cada vaga
e o histórico de eventos (entradas e saídas) para exibição no site.
"""

import os
import sqlite3
import threading
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "estacionamento.db")
_db_lock = threading.Lock()


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    """Cria as tabelas iniciais caso ainda não existam."""
    with _db_lock:
        conn = _get_connection()
        try:
            # Garante migração limpa se o banco antigo tinha PK apenas em codigo
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='vagas'"
            ).fetchone()
            if row and "PRIMARY KEY (andar_id, codigo)" not in (row["sql"] or ""):
                conn.execute("DROP TABLE IF EXISTS vagas;")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS andares (
                    id INTEGER PRIMARY KEY,
                    nome TEXT NOT NULL,
                    camera_nome TEXT NOT NULL,
                    total_vagas INTEGER NOT NULL DEFAULT 0,
                    vagas_livres INTEGER NOT NULL DEFAULT 0,
                    vagas_ocupadas INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vagas (
                    andar_id INTEGER NOT NULL,
                    codigo TEXT NOT NULL,
                    tipo TEXT NOT NULL DEFAULT 'Comum',
                    ocupada INTEGER NOT NULL DEFAULT 0,
                    sobreposicao REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (andar_id, codigo),
                    FOREIGN KEY (andar_id) REFERENCES andares (id)
                );

                CREATE TABLE IF NOT EXISTS historico (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    andar_id INTEGER NOT NULL,
                    andar_nome TEXT NOT NULL,
                    vaga_codigo TEXT NOT NULL,
                    evento TEXT NOT NULL,
                    livres_no_andar INTEGER NOT NULL,
                    total_no_andar INTEGER NOT NULL,
                    criado_em TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def upsert_andar_e_vagas(
    andar_id: int,
    andar_nome: str,
    camera_nome: str,
    vagas_estado: list[dict],
) -> list[dict]:
    """Atualiza no banco o estado de um andar e de suas vagas.

    Detecta mudanças de estado em relação ao último valor salvo para registrar
    eventos no histórico ('LIBEROU' / 'OCUPOU').
    """
    agora = datetime.now().strftime("%H:%M:%S")
    total = len(vagas_estado)
    ocupadas = sum(1 for v in vagas_estado if v["ocupada"])
    livres = total - ocupadas
    eventos_gerados = []

    with _db_lock:
        conn = _get_connection()
        try:
            # Lê estado anterior das vagas desse andar para detectar transições
            rows = conn.execute(
                "SELECT codigo, ocupada FROM vagas WHERE andar_id = ?",
                (andar_id,),
            ).fetchall()
            estado_anterior = {r["codigo"]: bool(r["ocupada"]) for r in rows}

            conn.execute(
                """
                INSERT INTO andares (id, nome, camera_nome, total_vagas, vagas_livres, vagas_ocupadas, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    nome = excluded.nome,
                    camera_nome = excluded.camera_nome,
                    total_vagas = excluded.total_vagas,
                    vagas_livres = excluded.vagas_livres,
                    vagas_ocupadas = excluded.vagas_ocupadas,
                    updated_at = excluded.updated_at
                """,
                (andar_id, andar_nome, camera_nome, total, livres, ocupadas, agora),
            )

            # Remove vagas antigas desse andar que não existem mais após edição do usuário
            codigos_atuais = [v["codigo"] for v in vagas_estado]
            if codigos_atuais:
                placeholders = ",".join("?" for _ in codigos_atuais)
                conn.execute(
                    f"DELETE FROM vagas WHERE andar_id = ? AND codigo NOT IN ({placeholders})",
                    [andar_id, *codigos_atuais],
                )
            else:
                conn.execute("DELETE FROM vagas WHERE andar_id = ?", (andar_id,))

            for v in vagas_estado:
                codigo = v["codigo"]
                ocupada_int = 1 if v["ocupada"] else 0
                tipo = v.get("tipo", "Comum")
                sobreposicao = float(v.get("sobreposicao", 0.0))

                if codigo in estado_anterior and estado_anterior[codigo] != bool(v["ocupada"]):
                    evento = "OCUPOU" if v["ocupada"] else "LIBEROU"
                    conn.execute(
                        """
                        INSERT INTO historico (
                            andar_id, andar_nome, vaga_codigo, evento,
                            livres_no_andar, total_no_andar, criado_em
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (andar_id, andar_nome, codigo, evento, livres, total, agora),
                    )
                    eventos_gerados.append(
                        {"andar": andar_nome, "vaga": codigo, "evento": evento, "hora": agora}
                    )

                conn.execute(
                    """
                    INSERT INTO vagas (andar_id, codigo, tipo, ocupada, sobreposicao, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(andar_id, codigo) DO UPDATE SET
                        tipo = excluded.tipo,
                        ocupada = excluded.ocupada,
                        sobreposicao = excluded.sobreposicao,
                        updated_at = excluded.updated_at
                    """,
                    (andar_id, codigo, tipo, ocupada_int, sobreposicao, agora),
                )

            conn.commit()
        finally:
            conn.close()

    return eventos_gerados


def reset_historico() -> None:
    """Limpa o histórico de eventos gravado."""
    with _db_lock:
        conn = _get_connection()
        try:
            conn.execute("DELETE FROM historico;")
            conn.commit()
        finally:
            conn.close()


def reset_all_runtime_data() -> None:
    """Limpa estado anterior (andares, vagas e histórico) ao iniciar nova sessão."""
    with _db_lock:
        conn = _get_connection()
        try:
            conn.execute("DELETE FROM historico;")
            conn.execute("DELETE FROM vagas;")
            conn.execute("DELETE FROM andares;")
            conn.commit()
        finally:
            conn.close()


def get_dashboard_data() -> dict:
    """Retorna todos os dados consolidados dos andares, vagas e histórico recente."""
    with _db_lock:
        conn = _get_connection()
        try:
            andares_rows = conn.execute(
                "SELECT id, nome, camera_nome, total_vagas, vagas_livres, vagas_ocupadas, updated_at "
                "FROM andares ORDER BY id ASC"
            ).fetchall()

            vagas_rows = conn.execute(
                "SELECT codigo, andar_id, tipo, ocupada, sobreposicao, updated_at "
                "FROM vagas ORDER BY andar_id ASC, codigo ASC"
            ).fetchall()

            hist_rows = conn.execute(
                "SELECT id, andar_id, andar_nome, vaga_codigo, evento, livres_no_andar, total_no_andar, criado_em "
                "FROM historico ORDER BY id DESC LIMIT 15"
            ).fetchall()
        finally:
            conn.close()

    vagas_por_andar: dict[int, list[dict]] = {}
    for vr in vagas_rows:
        aid = vr["andar_id"]
        vagas_por_andar.setdefault(aid, []).append(
            {
                "codigo": vr["codigo"],
                "tipo": vr["tipo"],
                "ocupada": bool(vr["ocupada"]),
                "sobreposicao": round(float(vr["sobreposicao"]), 2),
                "updated_at": vr["updated_at"],
            }
        )

    andares = []
    total_geral = 0
    livres_geral = 0
    ocupadas_geral = 0
    ultima_atualizacao = "--:--:--"

    for ar in andares_rows:
        aid = ar["id"]
        total_geral += ar["total_vagas"]
        livres_geral += ar["vagas_livres"]
        ocupadas_geral += ar["vagas_ocupadas"]
        ultima_atualizacao = ar["updated_at"]
        andares.append(
            {
                "andar": aid,
                "nome": ar["nome"],
                "camera": ar["camera_nome"],
                "total": ar["total_vagas"],
                "livres": ar["vagas_livres"],
                "ocupadas": ar["vagas_ocupadas"],
                "updated_at": ar["updated_at"],
                "is_live": True,
                "vagas": vagas_por_andar.get(aid, []),
            }
        )

    historico = [
        {
            "id": hr["id"],
            "andar_id": hr["andar_id"],
            "andar_nome": hr["andar_nome"],
            "vaga": hr["vaga_codigo"],
            "evento": hr["evento"],
            "livres_no_andar": hr["livres_no_andar"],
            "total_no_andar": hr["total_no_andar"],
            "hora": hr["criado_em"],
        }
        for hr in hist_rows
    ]

    return {
        "updated_at": ultima_atualizacao if andares else datetime.now().strftime("%H:%M:%S"),
        "total_geral": total_geral,
        "livres_geral": livres_geral,
        "ocupadas_geral": ocupadas_geral,
        "andares": andares,
        "historico": historico,
    }
