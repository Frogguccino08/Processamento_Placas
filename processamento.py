
import cv2
import numpy as np
import pytesseract
import easyocr
import os
import re
from pathlib import Path

# =====================================================
# 1. CONFIGURAÇÕES
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

PASTA_IMAGENS = BASE_DIR / "placas_exercício"
PASTA_RESULTADOS = BASE_DIR / "resultados"

PASTA_PLACAS = PASTA_RESULTADOS / "placas_recortadas"
PASTA_SEGMENTADAS = PASTA_RESULTADOS / "imagens_segmentadas"

ARQUIVO_TESSERACT = PASTA_RESULTADOS / "resultados_tesseract.txt"
ARQUIVO_EASYOCR = PASTA_RESULTADOS / "resultados_easyocr.txt"

PASTA_IMAGENS.mkdir(parents=True, exist_ok=True)
PASTA_PLACAS.mkdir(parents=True, exist_ok=True)
PASTA_SEGMENTADAS.mkdir(parents=True, exist_ok=True)

ARQUIVO_TESSERACT.touch(exist_ok=True)
ARQUIVO_EASYOCR.touch(exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = (r"C:\Program Files\Tesseract-OCR\tesseract.exe")


# =====================================================
# 3. DETECÇÃO E SEGMENTAÇÃO DAS PLACAS
# =====================================================

def detectar_placas(imagem):

    altura, largura = imagem.shape[:2]
    area_imagem = altura * largura

    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    # Redução de ruídos
    suavizada = cv2.bilateralFilter(cinza, 11, 17, 17)

    # Detecção de bordas
    bordas = cv2.Canny(suavizada, 50, 150)

    # Fechamento morfológico para unir contornos
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (5, 3)
    )

    bordas = cv2.morphologyEx(
        bordas,
        cv2.MORPH_CLOSE,
        kernel
    )

    contornos, _ = cv2.findContours(
        bordas,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidatos = []

    for contorno in contornos:

        x, y, w, h = cv2.boundingRect(contorno)

        area = w * h

        if h == 0:
            continue

        proporcao = w / h

        # Filtros geométricos para placas veiculares
        if area < area_imagem * 0.0005:
            continue

        if area > area_imagem * 0.15:
            continue

        if proporcao < 2.0 or proporcao > 6.0:
            continue

        # Aproximação do contorno retangular
        perimetro = cv2.arcLength(contorno, True)

        aproximacao = cv2.approxPolyDP(
            contorno,
            0.03 * perimetro,
            True
        )

        # Aceita candidatos com formato aproximadamente retangular
        if len(aproximacao) < 4 or len(aproximacao) > 8:
            continue

        candidatos.append((x, y, w, h, area))

    # Ordena candidatos pela área
    candidatos.sort(
        key=lambda item: item[4],
        reverse=True
    )

    # Remove candidatos muito sobrepostos
    selecionados = []

    for candidato in candidatos:

        x, y, w, h, area = candidato

        sobreposto = False

        for outro in selecionados:

            ox, oy, ow, oh, _ = outro

            inter_x1 = max(x, ox)
            inter_y1 = max(y, oy)
            inter_x2 = min(x + w, ox + ow)
            inter_y2 = min(y + h, oy + oh)

            inter_area = max(0, inter_x2 - inter_x1) * max(
                0, inter_y2 - inter_y1
            )

            uniao = w * h + ow * oh - inter_area

            iou = inter_area / uniao if uniao > 0 else 0

            if iou > 0.5:
                sobreposto = True
                break

        if not sobreposto:
            selecionados.append(candidato)

    return selecionados[:5]


# =====================================================
# 4. PRÉ-PROCESSAMENTO PARA OCR
# =====================================================

def preparar_imagem_ocr(imagem):

    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY
    )

    # Aumenta a resolução para facilitar o reconhecimento
    ampliada = cv2.resize(
        cinza,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # Redução de ruídos
    ampliada = cv2.bilateralFilter(
        ampliada, 9, 75, 75
    )

    # Binarização
    _, binaria = cv2.threshold(
        ampliada,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binaria


# =====================================================
# 5. FUNÇÃO DE LIMPEZA DOS RESULTADOS
# =====================================================

def limpar_texto(texto):

    texto = texto.upper()

    # Remove caracteres que não sejam letras ou números
    texto = re.sub(r"[^A-Z0-9]", "", texto)

    return texto


# =====================================================
# 6. INICIALIZAÇÃO DO EASYOCR
# =====================================================

print("Inicializando EasyOCR...")

leitor_easyocr = easyocr.Reader(
    ["pt"],
    gpu=False
)


# =====================================================
# 7. PROCESSAMENTO DAS IMAGENS
# =====================================================

def processar_dataset():

    if not PASTA_IMAGENS.exists():

        print("ERRO: A pasta 'imagens' não foi encontrada.")
        return

    imagens = [
        arquivo for arquivo in PASTA_IMAGENS.iterdir()
        if arquivo.is_file()
    ]

    imagens.sort()

    if not imagens:

        print("Nenhuma imagem encontrada na pasta.")
        return

    resultados_tesseract = []
    resultados_easyocr = []

    print(f"\nTotal de imagens encontradas: {len(imagens)}")

    for indice, arquivo in enumerate(imagens, start=1):

        print(f"\nProcessando {indice}/{len(imagens)}: {arquivo.name}")

        imagem = cv2.imread(str(arquivo))

        if imagem is None:

            print("Não foi possível abrir a imagem.")
            continue

        # Detecção das placas
        placas = detectar_placas(imagem)

        imagem_marcada = imagem.copy()

        if not placas:

            print("Nenhuma placa candidata foi detectada.")

            resultados_tesseract.append(
                f"Imagem: {arquivo.name}\n"
                "Placa: Não detectada\n\n"
            )

            resultados_easyocr.append(
                f"Imagem: {arquivo.name}\n"
                "Placa: Não detectada\n\n"
            )

            continue

        for numero, (x, y, w, h, area) in enumerate(
            placas, start=1
        ):

            # Margem para não cortar as bordas da placa
            margem_x = int(w * 0.05)
            margem_y = int(h * 0.10)

            x1 = max(0, x - margem_x)
            y1 = max(0, y - margem_y)

            x2 = min(imagem.shape[1], x + w + margem_x)
            y2 = min(imagem.shape[0], y + h + margem_y)

            # Extração da região correspondente à placa
            placa = imagem[y1:y2, x1:x2]

            nome_placa = (
                f"{arquivo.stem}_placa_{numero}.jpg"
            )

            caminho_placa = PASTA_PLACAS / nome_placa

            cv2.imwrite(str(caminho_placa), placa)

            # Marca a região detectada na imagem original
            cv2.rectangle(
                imagem_marcada,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                imagem_marcada,
                f"Placa {numero}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Pré-processamento
            imagem_ocr = preparar_imagem_ocr(placa)

            caminho_segmentada = (
                PASTA_SEGMENTADAS /
                f"{arquivo.stem}_placa_{numero}.jpg"
            )

            cv2.imwrite(
                str(caminho_segmentada),
                imagem_ocr
            )

            # =========================================
            # 8. OCR COM TESSERACT
            # =========================================

            try:

                texto_tesseract = pytesseract.image_to_string(
                    imagem_ocr,
                    lang="eng",
                    config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                )

                texto_tesseract = limpar_texto(
                    texto_tesseract
                )

            except Exception as erro:

                texto_tesseract = "Erro: " + str(erro)

            # =========================================
            # 9. OCR COM EASYOCR
            # =========================================

            try:

                leitura = leitor_easyocr.readtext(
                    imagem_ocr,
                    detail=0,
                    paragraph=False
                )

                texto_easyocr = limpar_texto(
                    "".join(leitura)
                )

            except Exception as erro:

                texto_easyocr = "Erro: " + str(erro)

            # =========================================
            # 10. ARMAZENAMENTO DOS RESULTADOS
            # =========================================

            resultados_tesseract.append(
                f"Imagem: {arquivo.name}\n"
                f"Placa detectada: {numero}\n"
                f"Resultado Tesseract: {texto_tesseract}\n"
                "-----------------------------------\n"
            )

            resultados_easyocr.append(
                f"Imagem: {arquivo.name}\n"
                f"Placa detectada: {numero}\n"
                f"Resultado EasyOCR: {texto_easyocr}\n"
                "-----------------------------------\n"
            )

            print(f"  Placa {numero}")
            print(f"  Tesseract: {texto_tesseract}")
            print(f"  EasyOCR: {texto_easyocr}")

        # Salva imagem com as regiões detectadas
        caminho_marcada = (
            PASTA_SEGMENTADAS /
            f"{arquivo.stem}_detectada.jpg"
        )

        cv2.imwrite(
            str(caminho_marcada),
            imagem_marcada
        )

    # =============================================
    # 11. GERAÇÃO DOS ARQUIVOS TXT
    # =============================================

    with open(
        ARQUIVO_TESSERACT,
        "w",
        encoding="utf-8"
    ) as arquivo_txt:

        arquivo_txt.write(
            "RESULTADOS DO OCR - TESSERACT\n\n"
        )

        arquivo_txt.writelines(
            resultados_tesseract
        )

    with open(
        ARQUIVO_EASYOCR,
        "w",
        encoding="utf-8"
    ) as arquivo_txt:

        arquivo_txt.write(
            "RESULTADOS DO OCR - EASYOCR\n\n"
        )

        arquivo_txt.writelines(
            resultados_easyocr
        )

    print("\n====================================")
    print("PROCESSAMENTO FINALIZADO!")
    print("====================================")

    print(f"\nResultados Tesseract: {ARQUIVO_TESSERACT}")
    print(f"Resultados EasyOCR: {ARQUIVO_EASYOCR}")

    print(f"\nPlacas recortadas: {PASTA_PLACAS}")
    print(f"Imagens segmentadas: {PASTA_SEGMENTADAS}")


# =====================================================
# 12. EXECUÇÃO PRINCIPAL
# =====================================================

if __name__ == "__main__":

    processar_dataset()
