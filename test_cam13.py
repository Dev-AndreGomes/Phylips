import cv2
import pickle
import numpy as np
import os

IMAGE_PATH = 'assets/cam13_real.jpg'
POS_FILE = 'CarParkPos_CAM13'

# 1. Verifica se o arquivo com as demarcações já foi criado pelo PSPicker
if not os.path.exists(POS_FILE):
    print("=" * 65)
    print(f"[AVISO] O arquivo '{POS_FILE}' ainda não existe!")
    print("Para demarcar as vagas da CAM 13 antes de calibrar:")
    print("  1. Execute no terminal: python PSPicker.py")
    print("  2. Marque os 4 cantos de cada vaga na foto")
    print("  3. Aperte 'q' para salvar")
    print("  4. Depois execute este script novamente!")
    print("=" * 65)
    exit()

with open(POS_FILE, 'rb') as f:
    posList = pickle.load(f)

if len(posList) == 0:
    print(f"[AVISO] O arquivo '{POS_FILE}' existe, mas nenhuma vaga foi marcada.")
    print("Execute 'python PSPicker.py' e marque as vagas primeiro.")
    exit()

img_original = cv2.imread(IMAGE_PATH)
if img_original is None:
    print(f"[ERRO] Não foi possível carregar a imagem '{IMAGE_PATH}'.")
    exit()


# Função vazia necessária para as trackbars do OpenCV
def empty(a):
    pass


# 2. Cria a janela com os controles deslizantes (Trackbars)
cv2.namedWindow('Controles de Calibracao', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Controles de Calibracao', 450, 250)

# Trackbars para os filtros
cv2.createTrackbar('BlockSize', 'Controles de Calibracao', 25, 99, empty)       # Padrão: 25
cv2.createTrackbar('Constante C', 'Controles de Calibracao', 16, 50, empty)    # Padrão: 16
cv2.createTrackbar('Limiar Ocupado %', 'Controles de Calibracao', 20, 80, empty) # Padrão: 20%
cv2.createTrackbar('Dilatacao', 'Controles de Calibracao', 1, 5, empty)        # Padrão: 1

print("\n" + "=" * 65)
print("Painel de Calibração Ativado!")
print("- Mova as barras na janela 'Controles de Calibracao'.")
print("- O objetivo: a vaga vazia deve ficar VERDE (< Limiar %) e os carros VERMELHOS.")
print("- Pressione a tecla 'q' em qualquer janela para sair.")
print("=" * 65 + "\n")

while True:
    imgDisplay = img_original.copy()

    # Lê os valores das barras deslizantes
    block_size = cv2.getTrackbarPos('BlockSize', 'Controles de Calibracao')
    c_val = cv2.getTrackbarPos('Constante C', 'Controles de Calibracao')
    threshold_pct = cv2.getTrackbarPos('Limiar Ocupado %', 'Controles de Calibracao')
    dilate_iter = cv2.getTrackbarPos('Dilatacao', 'Controles de Calibracao')

    # BlockSize precisa ser ímpar e >= 3 no OpenCV AdaptiveThreshold
    if block_size < 3:
        block_size = 3
    if block_size % 2 == 0:
        block_size += 1

    if c_val < 1:
        c_val = 1

    # 3. Pipeline de processamento de imagem
    imgGray = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (3, 3), 1)
    imgThreshold = cv2.adaptiveThreshold(
        imgBlur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c_val
    )
    imgMedian = cv2.medianBlur(imgThreshold, 5)
    kernel = np.ones((3, 3), np.uint8)
    imgDilate = cv2.dilate(imgMedian, kernel, iterations=dilate_iter)

    # 4. Avalia cada vaga marcada com os parâmetros atuais
    spaceCounter = 0

    for idx, pts in enumerate(posList):
        pts_arr = np.array(pts, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts_arr)

        # Proteção contra coordenadas fora dos limites da imagem
        x = max(0, x)
        y = max(0, y)
        w = min(w, img_original.shape[1] - x)
        h = min(h, img_original.shape[0] - y)

        if w <= 0 or h <= 0:
            continue

        imgCrop = imgDilate[y:y+h, x:x+w]

        # Cria máscara local do polígono
        pts_local = pts_arr - [x, y]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts_local], 255)

        imgMasked = cv2.bitwise_and(imgCrop, imgCrop, mask=mask)

        area_total = cv2.countNonZero(mask)
        if area_total == 0:
            area_total = 1

        count = cv2.countNonZero(imgMasked)
        ratio = (count / area_total) * 100

        # Vaga livre se % de pixels brancos estiver abaixo do limiar ajustado
        if ratio < threshold_pct:
            color = (0, 255, 0)      # Verde: Livre
            thickness = 3
            spaceCounter += 1
            status_text = f"Vaga {idx+1}: LIVRE ({int(ratio)}%)"
        else:
            color = (0, 0, 255)      # Vermelho: Ocupada
            thickness = 2
            status_text = f"Vaga {idx+1}: OCUPADA ({int(ratio)}%)"

        # Desenha o polígono da vaga
        cv2.polylines(imgDisplay, [pts_arr], isClosed=True, color=color, thickness=thickness)

        # Escreve a porcentagem no canto da vaga
        cv2.putText(
            imgDisplay, f"{int(ratio)}%", (x + 5, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

    # Placar resumo no topo da imagem principal
    resumo = f"Livres: {spaceCounter}/{len(posList)} | Limiar: {threshold_pct}% | BlockSize: {block_size} | C: {c_val}"
    cv2.rectangle(imgDisplay, (10, 10), (700, 45), (0, 0, 0), -1)
    cv2.putText(imgDisplay, resumo, (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    # 5. Exibe as janelas
    cv2.imshow('CAM 13 - Deteccao de Vagas', imgDisplay)
    cv2.imshow('Filtro Morfologico (Visao Preto e Branco)', imgDilate)

    if cv2.waitKey(50) & 0xFF == ord('q'):
        print(f"\n[SUCESSO] Calibração finalizada!")
        print(f"Valores recomendados para usar no seu código:")
        print(f"  - BlockSize: {block_size}")
        print(f"  - Constante C: {c_val}")
        print(f"  - Limiar %: {threshold_pct}%")
        print(f"  - Dilatacao: {dilate_iter}\n")
        break

cv2.destroyAllWindows()
