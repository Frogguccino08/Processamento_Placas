
import cv2
import numpy as np
import pytesseract
import easyocr
import os
import re
from pathlib import Path
import re


# =====================================================
# 1. CONFIGURAÇÃO DE PASTAS E FERRAMENTAS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

PASTA_IMAGENS = BASE_DIR / "placas_exercicio"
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
# 2. DETECTAR E FILTRAR REGIÕES COM FORMATO DE PLACA
# =====================================================

def detectar_placas(imagem):

    # Obter as dimensões da imagem original.
    altura, largura = imagem.shape[:2]
    area_imagem = altura * largura


    # Converter a imagem para escala de cinza.
    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY
    )

    # Aumentar o contraste local para destacar os detalhes da placa.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    melhorada = clahe.apply(cinza)

    # Reduzir ruídos preservando as bordas dos caracteres.
    # Reduzir ruídos sem apagar excessivamente as bordas dos caracteres.
    suavizada = cv2.bilateralFilter(
        melhorada, 9, 50, 50
    )


    # Destacar variações horizontais de intensidade na imagem.
    gradiente = cv2.Sobel(
        suavizada,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gradiente = cv2.convertScaleAbs(gradiente)

    # Suavizar o gradiente para reduzir pequenas variações.
    gradiente = cv2.GaussianBlur(
        gradiente, (5, 5), 0
    )

    # Converter o gradiente em uma imagem binária pelo método Otsu.
    _, binaria = cv2.threshold(
        gradiente,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )


    # Criar um kernel horizontal para unir regiões próximas.
    largura_kernel = max(15, largura // 30)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (largura_kernel, 3)
    )

    # Fechar pequenas lacunas entre regiões claras.
    fechada = cv2.morphologyEx(
        binaria,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Criar um kernel menor para remover ruídos isolados.
    kernel_abertura = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    # Aplicar abertura morfológica para eliminar pequenas regiões.
    processada = cv2.morphologyEx(
        fechada,
        cv2.MORPH_OPEN,
        kernel_abertura
    )


    # Localizar os contornos externos das regiões processadas.
    contornos, _ = cv2.findContours(
        processada,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Detectar bordas que serão usadas para avaliar cada candidato.
    bordas = cv2.Canny(
        suavizada,
        50,
        150
    )

    candidatos = []


    # Examinar cada contorno para verificar se pode ser uma placa.
    for contorno in contornos:

        x, y, w, h = cv2.boundingRect(contorno)

        if h == 0 or w == 0:
            continue

        # Calcular área e proporção largura/altura do retângulo.
        area = w * h
        proporcao = w / h

        if w < largura * 0.10:
            continue

        if h < altura * 0.025:
            continue

        if area < area_imagem * 0.0025:
            continue

        if area > area_imagem * 0.30:
            continue

        if proporcao < 2.2 or proporcao > 5.2:
            continue


        # Recortar a região candidata e suas bordas correspondentes.
        regiao = suavizada[y:y+h, x:x+w]
        bordas_regiao = bordas[y:y+h, x:x+w]

        if regiao.size == 0:
            continue

        # Medir a quantidade de bordas e o contraste interno da região.
        densidade_bordas = (
            cv2.countNonZero(bordas_regiao) / area
        )

        contraste = np.std(regiao)

        if densidade_bordas < 0.025:
            continue


        pontuacao_proporcao = max(
            0,
            1 - abs(proporcao - 3.1) / 2.0
        )

        pontuacao_tamanho = min(
            w / (largura * 0.20),
            1.0
        )

        pontuacao_bordas = min(
            densidade_bordas / 0.10,
            1.0
        )

        if densidade_bordas > 0.45:
            pontuacao_bordas *= 0.5

        pontuacao_contraste = min(
            contraste / 45.0,
            1.0
        )

        # Combinar proporção, tamanho, bordas e contraste em uma pontuação.
        pontuacao_final = (
            pontuacao_proporcao * 0.45 +
            pontuacao_tamanho * 0.20 +
            pontuacao_bordas * 0.20 +
            pontuacao_contraste * 0.15
        )

        candidatos.append((
            x, y, w, h, area, pontuacao_final
        ))


    # Ordenar os candidatos: os que têm maior pontuação vêm primeiro.
    candidatos.sort(
        key=lambda item: item[5],
        reverse=True
    )


    # Remover retângulos que representam praticamente a mesma região.
    selecionados = []

    for candidato in candidatos:

        x, y, w, h, area, pontuacao = candidato

        sobreposto = False

        for outro in selecionados:

            ox, oy, ow, oh, _, _ = outro

            # Calcular a interseção entre o candidato atual e o já selecionado.
            inter_x1 = max(x, ox)
            inter_y1 = max(y, oy)

            inter_x2 = min(x + w, ox + ow)
            inter_y2 = min(y + h, oy + oh)

            inter_area = (
                max(0, inter_x2 - inter_x1) *
                max(0, inter_y2 - inter_y1)
            )

            uniao = w * h + ow * oh - inter_area

            # Calcular a sobreposição relativa (IoU) entre os retângulos.
            iou = (
                inter_area / uniao
                if uniao > 0 else 0
            )

            if iou > 0.40:
                sobreposto = True
                break

        if not sobreposto:
            selecionados.append(candidato)

    # Preparar a lista final com as coordenadas dos melhores candidatos.
    resultado = []

    for x, y, w, h, area, pontuacao in selecionados[:5]:

        resultado.append((x, y, w, h, area))

    return resultado



# =====================================================
# 3. PREPARAR A IMAGEM RECORTADA PARA O OCR
# =====================================================

def preparar_imagem_ocr(imagem):

    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY
    )

    # Ampliar a imagem para facilitar a leitura dos caracteres.
    ampliada = cv2.resize(
        cinza,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    # Melhorar o contraste da imagem ampliada.
    melhorada = clahe.apply(ampliada)

    suavizada = cv2.bilateralFilter(
        melhorada,
        5,
        35,
        35
    )

    return suavizada


# =====================================================
# 4. LIMPAR O TEXTO RECONHECIDO PELOS OCRs
# =====================================================

def limpar_texto(texto):

    # Padronizar todas as letras em maiúsculas.
    texto = texto.upper()

    texto = re.sub(r"[^A-Z0-9]", "", texto)

    return texto



# =====================================================
# 3.2. PREPARAR A IMAGEM RECORTADA PARA O TESSERACT
# =====================================================

def preparar_imagem_tesseract(imagem):

    # Converter para escala de cinza
    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY
    )

    # Ampliar a imagem
    ampliada = cv2.resize(
        cinza,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # Reduzir ruídos
    suavizada = cv2.GaussianBlur(
        ampliada,
        (3, 3),
        0
    )

    # Aplicar binarização automática de Otsu
    _, binaria = cv2.threshold(
        suavizada,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binaria



# =====================================================
# 5. INICIALIZAR O EASYOCR E DEFINIR A ORDENAÇÃO NATURAL
# =====================================================

print("Inicializando EasyOCR...")

leitor_easyocr = easyocr.Reader(
    ["pt"],
    gpu=False
)

# Ordenar nomes considerando os números como valores numéricos (1, 2, 10).
def ordenacao_natural(texto):
    return [
        int(parte) if parte.isdigit() else parte.lower()
        for parte in re.split(r'(\d+)', texto)
    ]



# =====================================================
# 6. PROCESSAR TODAS AS IMAGENS DO DATASET
# =====================================================

def processar_dataset():

    if not PASTA_IMAGENS.exists():
        print("ERRO: A pasta 'placas_exercicio' não foi encontrada.")
        return

    # Definir quais formatos de imagem serão processados.
    extensoes_validas = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    imagens = [
        arquivo for arquivo in PASTA_IMAGENS.iterdir()
        if arquivo.is_file() and arquivo.suffix.lower() in extensoes_validas
    ]

    # Ordenar os arquivos naturalmente para evitar a sequência 1, 10, 2.
    imagens.sort(key=lambda arquivo: ordenacao_natural(arquivo.name))

    if not imagens:
        print("Nenhuma imagem encontrada na pasta.")
        return

    # Criar listas para reunir os resultados de cada mecanismo de OCR.
    resultados_tesseract = []
    resultados_easyocr = []

    print(f"\nTotal de imagens encontradas: {len(imagens)}")

    for indice, arquivo in enumerate(imagens, start=1):

        print(f"\nProcessando {indice}/{len(imagens)}: {arquivo.name}")

        # Carregar a imagem atual do disco.
        imagem = cv2.imread(str(arquivo))

        if imagem is None:
            print("Não foi possível abrir a imagem.")
            continue


        # Detectar regiões que podem corresponder a placas de veículos.
        placas = detectar_placas(imagem)

        # Criar uma cópia para desenhar as placas detectadas sem alterar o original.
        imagem_marcada = imagem.copy()

        if not placas:

            print("Nenhuma placa candidata foi detectada.")

            # Registrar os textos reconhecidos nos relatórios correspondentes.
            resultados_tesseract.append(
                f"Imagem: {arquivo.name}\n"
                "Placa: Não detectada\n\n"
            )

            resultados_easyocr.append(
                f"Imagem: {arquivo.name}\n"
                "Placa: Não detectada\n\n"
            )

            continue


        # Processar individualmente cada região candidata encontrada.
        for numero, (x, y, w, h, area) in enumerate(placas, start=1):

            print(f"\n  Analisando placa candidata {numero}...")


            # Adicionar uma pequena margem ao redor da região detectada.
            margem_x = int(w * 0.04)
            margem_y = int(h * 0.06)

            x1 = max(0, x - margem_x)
            y1 = max(0, y - margem_y)

            x2 = min(imagem.shape[1], x + w + margem_x)
            y2 = min(imagem.shape[0], y + h + margem_y)

            # Recortar a placa da imagem original usando as coordenadas ajustadas.
            placa = imagem[y1:y2, x1:x2]

            if placa.size == 0:
                print("  Recorte inválido. Pulando candidato.")
                continue

            # 2.2. PRÉ-PROCESSAMENTO ESPECÍFICO PARA TESSERACT

            imagem_tesseract = preparar_imagem_tesseract(placa)

            # Pré-processamento utilizado pelo EasyOCR
            imagem_ocr = preparar_imagem_ocr(placa)


            # Executar o reconhecimento de caracteres com Tesseract
            texto_tesseract = ""

            try:

                texto_tesseract = pytesseract.image_to_string(
                    imagem_tesseract,
                    lang="eng",
                    config=(
                        "--oem 3 "
                        "--psm 7 "
                        "-c tessedit_char_whitelist="
                        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                    )
            )

                # Remover espaços e caracteres inválidos do resultado
                texto_tesseract = limpar_texto(texto_tesseract)

            except Exception as erro:

                texto_tesseract = "Erro: " + str(erro)

            except Exception as erro:

                texto_tesseract = "Erro: " + str(erro)


            texto_easyocr = ""

            try:

                # Executar o EasyOCR na imagem preparada.
                leitura = leitor_easyocr.readtext(
                    imagem_ocr,
                    detail=1,
                    paragraph=False
                )

                textos_grandes = []

                altura_minima = int(imagem_ocr.shape[0] * 0.25)

                for resultado in leitura:

                    # Separar a caixa delimitadora, o texto e a confiança retornados.
                    caixa = resultado[0]
                    texto = resultado[1]
                    confianca = resultado[2]

                    coordenadas_y = [ponto[1] for ponto in caixa]

                    altura_texto = (
                        max(coordenadas_y) - min(coordenadas_y)
                    )

                    if altura_texto >= altura_minima and confianca >= 0.20:

                        texto = limpar_texto(texto)

                        if texto:
                            textos_grandes.append(texto)

                texto_easyocr = "".join(textos_grandes)

            except Exception as erro:

                texto_easyocr = "Erro: " + str(erro)


            # Considerar válido o resultado que contenha texto e não seja erro.
            tesseract_valido = (
                bool(texto_tesseract)
                and not texto_tesseract.startswith("Erro:")
            )

            easyocr_valido = (
                bool(texto_easyocr)
                and not texto_easyocr.startswith("Erro:")
            )


            if not tesseract_valido and not easyocr_valido:
                print("  Placa ignorada: nenhum texto reconhecido.")

                continue

                continue


            # Salvar o recorte original da placa aprovada.
            nome_placa = f"{arquivo.stem}_placa_{numero}.jpg"

            caminho_placa = PASTA_PLACAS / nome_placa

            cv2.imwrite(str(caminho_placa), placa)


            # Salvar também a versão pré-processada usada pelos mecanismos de OCR.
            caminho_segmentada = (
                PASTA_SEGMENTADAS /
                f"{arquivo.stem}_placa_{numero}.jpg"
            )

            cv2.imwrite(
                str(caminho_segmentada),
                imagem_ocr
            )


            # Desenhar um retângulo ao redor da placa na cópia da imagem original.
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

            print(f"  Placa {numero} aprovada!")
            print(f"  Tesseract: {texto_tesseract}")
            print(f"  EasyOCR: {texto_easyocr}")


        # Salvar a imagem original com as regiões detectadas destacadas.
        caminho_marcada = (
            PASTA_SEGMENTADAS /
            f"{arquivo.stem}_detectada.jpg"
        )

        cv2.imwrite(
            str(caminho_marcada),
            imagem_marcada
        )


    # Gravar o relatório de resultados do Tesseract em um arquivo TXT.
    with open(
        ARQUIVO_TESSERACT,
        "w",
        encoding="utf-8"
    ) as arquivo_txt:

        arquivo_txt.write(
            "RESULTADOS DO OCR - TESSERACT\n\n"
        )

        arquivo_txt.writelines(resultados_tesseract)

    # Gravar o relatório de resultados do EasyOCR em um arquivo TXT.
    with open(
        ARQUIVO_EASYOCR,
        "w",
        encoding="utf-8"
    ) as arquivo_txt:

        arquivo_txt.write(
            "RESULTADOS DO OCR - EASYOCR\n\n"
        )

        arquivo_txt.writelines(resultados_easyocr)


    # Exibir os caminhos dos arquivos gerados e indicar o fim do processamento.
    print("\n====================================")
    print("PROCESSAMENTO FINALIZADO!")
    print("====================================")

    print(f"\nResultados Tesseract: {ARQUIVO_TESSERACT}")
    print(f"Resultados EasyOCR: {ARQUIVO_EASYOCR}")

    print(f"\nPlacas recortadas: {PASTA_PLACAS}")
    print(f"Imagens segmentadas: {PASTA_SEGMENTADAS}")



# =====================================================
# 7. PONTO DE ENTRADA DO PROGRAMA
# =====================================================

if __name__ == "__main__":

    processar_dataset()
