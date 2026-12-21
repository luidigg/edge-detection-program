# Detecção de Bordas com Sobel

Trabalho de faculdade (Processamento de Imagens). O programa detecta bordas em uma imagem usando o operador **Sobel** e usa o resultado para **segmentar, contar e rotular objetos**.

## Pipeline

1. **Leitura** da imagem em tons de cinza.
2. **Sobel** nas direções X e Y (`cv2.Sobel`, kernel 5x5).
3. **Magnitude do gradiente**, √(Gx² + Gy²), e normalização para 0–255.
4. **Binarização** por limiar automático (Otsu) ou manual.
5. **Morfologia**: fechamento (2 iterações) e dilatação (1 iteração) com elemento elíptico 5x5, para fechar falhas nas bordas.
6. **Contornos externos** (`cv2.findContours`), descartando os menores que 0,3% da área da imagem.
7. **Rotulagem**: contorno em vermelho e número do objeto (pelo centroide) em verde sobre a imagem original.

## Estrutura

```
sobel-processing.py   # script principal
input/                # imagens de teste (coins, coins2, letraA, letraH, imagem)
output/               # gerado na execução (ignorado pelo git)
```

## Como executar

Requer Python 3 com OpenCV e NumPy:

```bash
pip install opencv-python numpy
python sobel-processing.py
```

O script processa `input/imagem.jpg`. Para usar outra imagem, altere `INPUT_IMAGE` no final do arquivo, por exemplo `input/coins.jpg`.

## Saídas (`output/`)

| Arquivo | Conteúdo |
|---|---|
| `sobel_x.png`, `sobel_y.png` | Gradientes horizontal e vertical |
| `sobel_raw.png` | Magnitude do gradiente, invertida (bordas escuras sobre fundo claro) |
| `sobel_norm.png` | Magnitude normalizada |
| `binary_raw.png` | Resultado do limiar |
| `binary_clean.png` | Após fechamento e dilatação |
| `contornos_label.png` | Imagem final com objetos contornados e numerados |

O terminal também mostra os valores mínimo e máximo dos gradientes e o número de objetos detectados.

## Parâmetros

Ficam no topo do script:

| Parâmetro | Padrão | Efeito |
|---|---|---|
| `KSIZE_SOBEL` | 5 | Tamanho do kernel Sobel (ímpar) |
| `USE_OTSU` / `THRESH_MANUAL` | `True` / 40 | Limiar automático ou manual |
| `KERNEL_SIZE` | (5, 5) | Elemento estruturante da morfologia |
| `CLOSE_ITER` / `DILATE_ITER` | 2 / 1 | Iterações de fechamento e dilatação |
| `AREA_PERCENTUAL` | 0.003 | Área mínima do objeto, como fração da imagem |

## Limitações conhecidas

- Funciona melhor com objetos bem definidos sobre fundo uniforme (moedas, letras). Em cenas complexas, como `imagem.jpg`, a textura gera muitas bordas e a contagem perde o sentido.
- Objetos encostados ou sobrepostos podem ser contados como um só.
- Se nenhum contorno passar pelo filtro de área, o script falha: a variável `idx` fica indefinida na mensagem de contagem. O erro é capturado e mostrado como "Erro ao processar a imagem".
- Não há suavização (por exemplo, filtro gaussiano) antes do Sobel, então o ruído da imagem pode aparecer como borda.
- Os arquivos de saída são sobrescritos a cada execução, e a execução cobre uma imagem por vez.
