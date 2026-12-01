# Sistema de Monitoramento de Estacionamento com IA (YOLOv8 + OpenCV + Flask + SQLite)

Projeto de estudo para detectar vagas livres e ocupadas em estacionamentos por meio de câmeras, armazenando os dados e histórico em SQLite e exibindo tudo em tempo real em um painel web com streaming ao vivo.

## Estrutura do Projeto

- `app.py` — Servidor Flask com API JSON (`/api/vagas`), streaming MJPEG (`/video_feed/<andar_id>`) e dashboard web.
- `detector.py` — Motor de visão computacional com **YOLOv8** (`yolov8s.pt`), cálculo de interseção geométrica com polígonos e filtro temporal anti-flicker.
- `cameras_config.py` — Configuração dos andares, câmeras e coordenadas das vagas (`1º Andar - CAM 4` e `2º Andar - CAM 3`).
- `database.py` — Banco de dados **SQLite** (`estacionamento.db`) para armazenar o status atual dos andares, vagas individuais e histórico de entradas/saídas.
- `stabilizer.py` — Script utilitário (SIFT + Homografia RANSAC) usado para estabilizar gravações feitas na mão antes da análise.
- `main.py` — Visualizador alternativo no desktop (janelas OpenCV) usando o mesmo motor.
- `PSPicker.py` — Ferramenta opcional no desktop para remarcar polígonos clicando na imagem base (ou use o editor web direto em `/editor`).
- `templates/index.html` — Painel web com resumo geral, disponibilidade por andar, mapa visual de vagas, câmera ao vivo e histórico.
- `templates/editor.html` — Editor visual interativo direto no navegador (`/editor`) para selecionar os 4 cantos de cada vaga em qualquer andar e aplicar ao vivo na IA.

## Como Executar

1. Ative o ambiente virtual e instale as dependências (se ainda não estiverem instaladas):
   ```powershell
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Inicie o sistema completo (IA + Banco SQLite + Site):
   ```powershell
   python app.py
   ```

3. Abra o navegador em:
   - Painel ao vivo: **http://127.0.0.1:5000**
   - Selecionar / editar campos das vagas: **http://127.0.0.1:5000/editor**
