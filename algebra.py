import os
from PIL import Image   # só para abrir a imagem do disco

# caminhos das pastas (ajuste para o que você tem)
DIR_TREINO = "/Users/anadahora/Downloads/Base/Treino"
DIR_TESTE  = "/Users/anadahora/Downloads/Base/Teste"


def ler_imagem_cinza(caminho):
    """
    Lê uma imagem e devolve uma matriz (lista de listas) de inteiros 0..255.
    Isso é exatamente ver a imagem como função f(x,y).
    """
    img = Image.open(caminho).convert("L")  # converte para escala de cinza
    largura, altura = img.size
    pixels = img.load()

    matriz = []
    for y in range(altura):
        linha = []
        for x in range(largura):
            linha.append(pixels[x, y])
        matriz.append(linha)

    return matriz
# deslocamentos (Δy, Δx) dos 8 vizinhos ao redor do pixel central
# começando da direita e indo no sentido anti-horário
VIZINHOS = [
    (0, 1),    # direita
    (-1, 1),   # direita-cima
    (-1, 0),   # cima
    (-1, -1),  # esquerda-cima
    (0, -1),   # esquerda
    (1, -1),   # esquerda-baixo
    (1, 0),    # baixo
    (1, 1)     # direita-baixo
]


def lbp_basico(imagem):
    """
    Recebe uma matriz imagem[y][x] (tons de cinza) e devolve outra matriz
    lbp[y][x] com o código LBP (0..255) em cada pixel.

    Aqui implementamos literalmente:
    - translação (via y+dy, x+dx)
    - comparação ponto a ponto
    - combinação linear dos bits.
    """
    altura = len(imagem)
    largura = len(imagem[0])

    # inicializa matriz de saída com zeros
    lbp = []
    for y in range(altura):
        linha = []
        for x in range(largura):
            linha.append(0)
        lbp.append(linha)

    # evita bordas (onde nem todos os 8 vizinhos existem)
    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            centro = imagem[y][x]
            codigo = 0

            for i, (dy, dx) in enumerate(VIZINHOS):
                vizinho = imagem[y + dy][x + dx]

                # comparação ponto a ponto: vizinho >= centro ?
                if vizinho >= centro:
                    bit = 1
                else:
                    bit = 0

                # somamos bit * 2^(7 - i)
                peso = 2 ** (7 - i)
                codigo = codigo + bit * peso

            lbp[y][x] = codigo

    return lbp
def histograma_lbp(matriz_lbp):
    """
    Recebe uma matriz com valores 0..255 e devolve um vetor de 256 posições,
    onde cada posição k conta quantas vezes o valor k aparece.

    Depois normalizamos para somar 1 (vira um vetor de probabilidade).
    """
    # inicializa histograma com zeros
    hist = []
    for k in range(256):
        hist.append(0)

    altura = len(matriz_lbp)
    largura = len(matriz_lbp[0])
    total = 0

    for y in range(altura):
        for x in range(largura):
            v = matriz_lbp[y][x]
            if 0 <= v <= 255:
                hist[v] = hist[v] + 1
                total = total + 1

    # normalização (cada componente dividido pelo total de pixels)
    if total > 0:
        for k in range(256):
            hist[k] = hist[k] / float(total)

    return hist
def extrair_classe_do_nome(nome_arquivo):
    """
    Classe = número logo depois da letra 'c' no nome.
    Ex.: 'c001_006.png' -> 1
         'c003 007.png' -> 3
    """
    # pega só o nome, sem o caminho
    nome = os.path.basename(nome_arquivo)

    # assume que o primeiro caractere é 'c' e depois vêm dígitos
    i = 1
    digitos = ""
    while i < len(nome) and nome[i].isdigit():
        digitos = digitos + nome[i]
        i = i + 1

    return int(digitos)
def carregar_base(pasta):
    """
    Percorre todos os arquivos .png de uma pasta, na ordem alfabética,
    e para cada imagem:

    - lê como matriz de cinza
    - calcula LBP
    - calcula histograma (descritor)
    - extrai classe do nome

    Retorna:
    - lista de descritores (cada um é um vetor de 256 floats)
    - lista de rótulos (inteiros)
    - lista de nomes de arquivo
    """
    arquivos = []
    for nome in os.listdir(pasta):
        if nome.lower().endswith(".png"):
            arquivos.append(nome)

    arquivos.sort()

    descritores = []
    rotulos = []
    nomes = []

    for nome in arquivos:
        caminho = os.path.join(pasta, nome)

        img = ler_imagem_cinza(caminho)
        lbp = lbp_basico(img)
        desc = histograma_lbp(lbp)
        classe = extrair_classe_do_nome(nome)

        descritores.append(desc)
        rotulos.append(classe)
        nomes.append(nome)

    return descritores, rotulos, nomes
def distancia_euclidiana(v1, v2):
    """
    Distância euclidiana entre dois vetores 1D do mesmo tamanho.
    """
    soma = 0.0
    for a, b in zip(v1, v2):
        diff = a - b
        soma = soma + diff * diff
    return soma ** 0.5


def classificar_1nn(desc_teste, descritores_treino, rotulos_treino):
    """
    Recebe:
      - desc_teste: vetor de 256 floats
      - descritores_treino: lista de vetores
      - rotulos_treino: lista de inteiros

    Retorna a classe prevista pelo 1-vizinho mais próximo.
    """
    melhor_indice = 0
    melhor_dist = distancia_euclidiana(desc_teste, descritores_treino[0])

    # começa do 1 porque o 0 já foi usado acima
    for i in range(1, len(descritores_treino)):
        d = distancia_euclidiana(desc_teste, descritores_treino[i])
        if d < melhor_dist:
            melhor_dist = d
            melhor_indice = i

    return rotulos_treino[melhor_indice]


def avaliar_classificador(descritores_treino, rotulos_treino,
                          descritores_teste, rotulos_teste):
    """
    Classifica todos os exemplos de teste usando 1-NN e calcula a acurácia.
    """
    total = len(rotulos_teste)
    acertos = 0

    for i in range(total):
        y_pred = classificar_1nn(descritores_teste[i],
                                 descritores_treino,
                                 rotulos_treino)
        if y_pred == rotulos_teste[i]:
            acertos = acertos + 1

    acuracia = 100.0 * acertos / float(total)
    return acuracia
def classificar_todos(descritores_treino, rotulos_treino,
                      descritores_teste, rotulos_teste, nomes_teste):
    """
    Para cada imagem de teste, calcula a classe prevista pelo 1-NN
    e devolve uma lista de dicionários com:
      - nome
      - classe_verdadeira
      - classe_prevista
      - acerto (True/False)
    """
    resultados = []
    acertos = 0

    for i in range(len(descritores_teste)):
        desc = descritores_teste[i]
        y_true = rotulos_teste[i]
        nome   = nomes_teste[i]

        y_pred = classificar_1nn(desc, descritores_treino, rotulos_treino)
        acertou = (y_pred == y_true)
        if acertou:
            acertos = acertos + 1

        resultados.append({
            "nome": nome,
            "classe_verdadeira": y_true,
            "classe_prevista": y_pred,
            "acertou": acertou
        })

    acuracia = 100.0 * acertos / float(len(descritores_teste))
    return resultados, acuracia


def salvar_resultados_em_arquivo(caminho_arquivo, resultados, acuracia):
    """
    Salva em um arquivo de texto os resultados da classificação
    de cada imagem e a acurácia final.
    """
    with open(caminho_arquivo, "w", encoding="utf-8") as f:
        f.write("Resultados da classificação 1-NN com descritores LBP\n")
        f.write("=====================================================\n\n")

        f.write("nome_imagem;classe_verdadeira;classe_prevista;acertou\n")

        for r in resultados:
            linha = (
                r["nome"] + ";" +
                str(r["classe_verdadeira"]) + ";" +
                str(r["classe_prevista"]) + ";" +
                ("1" if r["acertou"] else "0") +
                "\n"
            )
            f.write(linha)

        f.write("\nAcurácia global: %.2f%%\n" % acuracia)




if __name__ == "__main__":
    # Carrega base de treino
    desc_treino, y_treino, nomes_treino = carregar_base(DIR_TREINO)
    print("Número de imagens de treino:", len(desc_treino))

    # Carrega base de teste
    desc_teste, y_teste, nomes_teste = carregar_base(DIR_TESTE)
    print("Número de imagens de teste:", len(desc_teste))

    # Classifica todas as imagens de teste
    resultados, acuracia = classificar_todos(
        desc_treino, y_treino,
        desc_teste,  y_teste,
        nomes_teste
    )

    print("Acurácia na base de teste: %.2f%%" % acuracia)

    # Salva em arquivo
    nome_arquivo_saida = "resultados_classificacao.txt"
    salvar_resultados_em_arquivo(nome_arquivo_saida, resultados, acuracia)
    print("Resultados salvos em:", nome_arquivo_saida)
