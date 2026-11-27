# Processamento_Placas

Esse é um programa em python criado para avaliação em aula de processamento digital de imagens pelo aluno:

**Raul Pereira (RA: 230024043)**

Para rodar o arquivo basta colocar as imagens em .jpg na pasta placas_exercício. As outras pastas e arquivo .txt são criados automaticamente

Para utilizar esse código é necessário rodar no terminal:
- pip install opencv-python numpy pytesseract easyocr
- python -m pip install --upgrade certifi
- python -m pip install --upgrade requests urllib3
- Baixar o tesseract pelo "https://github.com/UB-Mannheim/tesseract/wiki"

### Resultado alcançado

A detecção das placas houve dificuldades, algumas formas foram criadas para tentar identificar a placa mais facilmente porém não foi muito eficiente deixando algumas placas não identificadas e outras que identificavam outras áreas da imagem.

Os resultados dos OCRs não foram de 100% também, EASYocr perde algumas letras enquanto o Tesseract teve resultados muito baixos, menos de 50%.
Foi tentando Binarização, escala de cinza, alinhamento das placas e entre outras técnicas e no final a que deu resultados maiores foram as utilizadas nesse arquivo.
