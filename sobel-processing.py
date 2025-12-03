# --------------------------------------------------------------
# IMPORTAÇÕES
# --------------------------------------------------------------
import cv2
import numpy as np
import os

# --------------------------------------------------------------
# CONFIGURAÇÕES DO PROJETO
# --------------------------------------------------------------
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# PARÂMETROS AJUSTÁVEIS
# -------------------------
KSIZE_SOBEL = 5                 # Tamanho do kernel Sobel (ímpar: 1, 3, 5 …)
USE_OTSU = True                 # Se True usa método automático de Otsu
THRESH_MANUAL = 40              # Valor manual quando USE_OTSU = False
KERNEL_SIZE = (5, 5)            # Elemento estruturante para morfologia
CLOSE_ITER = 2                  # Iterações de fechamento
DILATE_ITER = 1                 # Iterações de dilatação
AREA_PERCENTUAL = 0.003         # Fração mínima da área total
FONT_SCALE = 2.0                # Escala da fonte
THICKNESS = 5                   # Espessura da fonte

# --------------------------------------------------------------
# FUNÇÃO PRINCIPAL
# --------------------------------------------------------------
def process_image(image_path: str):
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {image_path}")
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # Sobel X e Y
    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, dx=1, dy=0, ksize=KSIZE_SOBEL)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, dx=0, dy=1, ksize=KSIZE_SOBEL)
    
    # Estatísticas básicas dos cálculos
    print("Sobel X - min:", np.min(sobel_x), "max:", np.max(sobel_x))
    print("Sobel Y - min:", np.min(sobel_y), "max:", np.max(sobel_y))
    print("Magnitude - min:", np.min(cv2.magnitude(sobel_x, sobel_y)), "max:", np.max(cv2.magnitude(sobel_x, sobel_y)))

    # Salvar Sobel X e Y
    cv2.imwrite(os.path.join(OUTPUT_DIR, "sobel_x.png"), cv2.convertScaleAbs(sobel_x))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "sobel_y.png"), cv2.convertScaleAbs(sobel_y))

    # Magnitude do gradiente
    sobel_magnitude = cv2.magnitude(sobel_x, sobel_y)
    sobel_raw_uint8 = cv2.convertScaleAbs(sobel_magnitude)
    sobel_inverted = 255 - sobel_raw_uint8
    cv2.imwrite(os.path.join(OUTPUT_DIR, "sobel_raw.png"), sobel_inverted)

    # Normalização
    sobel_norm = cv2.normalize(
        sobel_magnitude, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
    ).astype(np.uint8)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "sobel_norm.png"), sobel_norm)

    # Binarização
    if USE_OTSU:
        _, binary = cv2.threshold(sobel_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(sobel_norm, THRESH_MANUAL, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "binary_raw.png"), binary)

    # Operações morfológicas
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL_SIZE)
    binary_clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=CLOSE_ITER)
    binary_clean = cv2.dilate(binary_clean, kernel, iterations=DILATE_ITER)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "binary_clean.png"), binary_clean)

    # Contornos
    contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img_gray.shape
    min_area = h * w * AREA_PERCENTUAL
    filtered_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    # Desenho de contornos e rótulos
    for idx, cnt in enumerate(filtered_contours):
        cv2.drawContours(img_color, [cnt], -1, (0, 0, 255), thickness=2)
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(
                img_color,
                f"{idx + 1}",
                (cx - 10, cy + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (0, 255, 0),
                THICKNESS,
            )
            
            
            
    print(idx + 1, "objetos detectados.");

    cv2.imwrite(os.path.join(OUTPUT_DIR, "contornos_label.png"), img_color)

    return {
        "sobel_x": os.path.join(OUTPUT_DIR, "sobel_x.png"),
        "sobel_y": os.path.join(OUTPUT_DIR, "sobel_y.png"),
        "sobel_raw": os.path.join(OUTPUT_DIR, "sobel_raw.png"),
        "sobel_norm": os.path.join(OUTPUT_DIR, "sobel_norm.png"),
        "binary_raw": os.path.join(OUTPUT_DIR, "binary_raw.png"),
        "binary_clean": os.path.join(OUTPUT_DIR, "binary_clean.png"),
        "labeled": os.path.join(OUTPUT_DIR, "contornos_label.png"),
    }

# --------------------------------------------------------------
# EXECUÇÃO
# --------------------------------------------------------------
if __name__ == "__main__":
    INPUT_IMAGE = "input/imagem.jpg"
    try:
        results = process_image(INPUT_IMAGE)
        print("\nArquivos gerados:")
        for name, path in results.items():
            print(f"  {name}: {path}")
    except Exception as e:
        print(f"Erro ao processar a imagem: {e}")
