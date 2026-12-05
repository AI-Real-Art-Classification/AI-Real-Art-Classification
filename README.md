# AI Real Art Classification

Classificação de imagens **reais** vs. **geradas por IA** (DALL-E Recognition Dataset) usando **características clássicas de processamento de imagens** (espaciais, frequência, estatísticas, textura e bordas) e **7 classificadores de aprendizado de máquina**. Não há redes convolucionais: a ideia é extrair medidas interpretáveis de cada imagem e entregá-las a modelos tabulares.

> Projeto realizado durante a matéria de Processamento de Imagens 2026.2 da Universidade Estadual do Ceará (UECE).
<br>Tem o objetivo de nos capacitar em aplicações de melhoria de imagens para treinamento de modelos de IA.

> **Dataset:** DALL-E Recognition Dataset ([Base de Dados](https://www.kaggle.com/datasets/superpotato9/dalle-recognition-dataset)).

---

## Resultados (conjunto de teste, 2054 imagens)

Partição 80/20 estratificada, 20 características, imagens JPG/JPEG de ambas as classes.

| Modelo | Acurácia |
|---|---|
| XGBoost | **0,849** |
| CatBoost | 0,847 |
| MLP | 0,842 |
| SVC | 0,835 |
| Gradient Boosting | 0,832 |
| Random Forest | 0,822 |
| KNN | 0,787 |

Melhor modelo (XGBoost): acurácia balanceada 0,849, F1 macro 0,848, AUC 0,926 (real: precisão 0,874 / recall 0,815; fake: precisão 0,826 / recall 0,882). O classificador trivial que sempre responde "fake" teria 0,499.

---

## Pipeline do projeto

1. **Leitura e padronização do dataset**
   - Ler `dataset/real` e `dataset/fake`.
   - Identificar formatos, dimensões e imagens inválidas.
   - Registrar estatísticas antes e depois do processamento.

2. **Pré-processamento**
   - Converter para RGB ou escala de cinza, conforme a técnica.
   - Aplicar Center Crop de 224 × 224.
   - Garantir dimensões padronizadas.
   - Salvar as imagens processadas.

3. **Extração de características (Feature Extraction)**
   - Características espaciais.
   - Características de frequência.
   - Características estatísticas.
   - Características de textura.
   - Características de bordas.

4. **Construção do DataFrame**
   - Uma linha por imagem.
   - Uma coluna por característica extraída.
   - Uma coluna `classe`, contendo `fake` ou `real`.

5. **Treinamento dos classificadores**
   - Separação treino e teste.
   - Normalização das características (normalização robusta com IQR).
   - Treinamento dos diferentes algoritmos (KNN, SVC, Random Forest, Gradient Boosting, CatBoost, XGBoost e MLP).

6. **Avaliação dos modelos**
   - Matrizes de confusão.
   - Métricas individuais por classe (precisão, recall e F1-score de `real` e de `fake`).
   - Comparação geral dos classificadores.
   - Gráficos e interpretação dos resultados.

Além das 6 etapas, o notebook tem duas etapas complementares: **7. figuras para o artigo** (correlação e separabilidade das classes) e **8. predição em uma imagem avulsa** com os modelos salvos.

```mermaid
flowchart LR
    A[1. Leitura e<br/>padronização] --> B[2. Pré-processamento<br/>center crop 224x224]
    B --> C[3. Extração de<br/>características]
    C --> D[4. DataFrame]
    D --> E[5. Treinamento<br/>7 classificadores]
    E --> F[6. Avaliação]
    D -.-> G[7. Figuras<br/>para o artigo]
    E -.-> H[8. Predição em<br/>imagem avulsa]
```

---

## Como cada etapa foi feita

### 1. Leitura e padronização do dataset
- Lê `dataset/real` e `dataset/fake` e usa **apenas `.jpg` e `.jpeg`**. PNG e outros formatos são contados e descartados, porque quase todas as imagens PNG são da classe `fake` e isso faria o formato do arquivo virar um atalho para o modelo.
- Resultado: 5153 JPG/JPEG em `real` e 5121 em `fake` (12 891 imagens de outros formatos descartadas). Oito imagens `real` ilegíveis são removidas, restando **10 266 imagens** (5145 real e 5121 fake).
- Registra formato, modo de cor, dimensões e tamanho de arquivo **antes** do processamento. Depois do processamento, reabre cada imagem salva e compara os dois estados (imagens já 224×224, ampliadas, falhas de decodificação).

### 2. Pré-processamento
- Corrige a orientação EXIF e converte para o modo configurado em `MODO`, **RGB** ou **L** (escala de cinza), conforme a técnica. Este projeto usa RGB. Imagens com transparência são compostas sobre fundo branco.
- **Center crop 224 × 224 direto nos pixels originais, sem redimensionar**, para preservar os artefatos de textura e frequência.
- Se o menor lado for menor que 224, a imagem é ampliada (bicúbica) até 224 e depois recortada, e o caso é marcado na coluna `ampliada`.
- Confere que todas as 10 266 imagens ficaram 224×224 RGB e as salva em PNG (sem perdas) em `dataset_processado_jpg/`, com o mapeamento para o arquivo original em `metadata_processado.csv`.

### 3. Extração de características (134 por imagem)
Tudo é implementado **à mão em NumPy**: a biblioteca de imagens (Pillow) só lê e salva arquivos.

| Prefixo | Família | Nº | Técnicas implementadas manualmente |
|---|---|---|---|
| `esp_` | Espaciais | 17 | HSV, cores únicas, blocos 4×4, simetria, correlação entre vizinhos |
| `freq_` | Frequência | 21 | DFT 2D (matriz de Fourier + janela de Hann), energia por banda radial, inclinação 1/f, picos, DCT-II por matriz de cossenos |
| `est_` | Estatísticas | 35 | média, desvio, assimetria, curtose, entropia, percentis (R, G, B, cinza), correlação entre canais, resíduo de ruído (gaussiana) |
| `tex_` | Textura | 40 | LBP uniforme (P=8/R=1 e P=16/R=2, interpolação bilinear) e GLCM (32 níveis, 4 ângulos, distâncias 1 e 3) |
| `bord_` | Bordas | 21 | Sobel, Canny (supressão de não-máximos e histerese), histograma de orientações, Laplaciano |

A extração roda em paralelo (`joblib`) e guarda o resultado em cache (`features_X.csv`).

### 4. Construção do DataFrame
- Uma linha por imagem (índice `idx`, o mesmo de `metadata_processado.csv`), uma coluna por característica e a coluna `classe` (`real` ou `fake`). Checa NaN/inf e características constantes e salva em `features.csv`.
- Faz a análise univariada (AUC de cada característica isolada).
- O modelo final usa apenas as **20 características** mais importantes nos modelos de árvore de uma rodada anterior com as 134 (flag `USAR_SELECAO`):

`esp_sat_media`, `freq_banda1`, `est_g_media`, `tex_lbp16_4`, `esp_simetria_h`, `bord_canny_dens_s1`, `est_corr_rg`, `tex_lbp8_8`, `tex_lbp16_5`, `tex_lbp8_9`, `freq_resid_std`, `est_g_p5`, `est_cinza_media`, `esp_centro_borda`, `est_res_autocorr`, `tex_lbp16_10`, `tex_lbp16_13`, `est_corr_gb`, `tex_lbp16_12`, `tex_lbp8_6`

### 5. Treinamento dos classificadores
- **Separação treino e teste:** 80/20 estratificada (8212 treino, 2054 teste) com semente fixa. Classe positiva: `fake = 1`.
- **Normalização robusta (IQR):** imputação pela mediana e `RobustScaler`, ou seja, `(x - mediana) / IQR`. É ajustada **só no treino** e aplicada ao teste, para não vazar informação.
- **Algoritmos**, com hiperparâmetros fixos (sem busca em grade): KNN (k=7), SVC (RBF), Random Forest (300 árvores), Gradient Boosting (200), CatBoost (500 iterações), XGBoost (400 árvores) e MLP (256-128). Os que suportam usam ponderação de classes.
- Salva os modelos, o pré-processador (`preprocessador_robusto.joblib`) e a partição em `dataset_processado_jpg/modelos/`.

### 6. Avaliação dos modelos
No conjunto de teste: matrizes de confusão, curvas ROC, precisão, recall e F1 por classe, acurácia balanceada, F1 macro, AUC, viés de classe, ganho sobre o classificador trivial e importância das características por modelo e por família. O notebook termina com um resumo textual de interpretação.

### 7. Figuras para o artigo (complementar)
Mapa de calor de correlação (com a classe), ranking de todas as combinações de 2 e 3 características por separabilidade (distância de Mahalanobis e acurácia balanceada de um LDA em validação cruzada), dispersões 2D e 3D e histogramas das 3 melhores características. As figuras são salvas em `dataset_processado_jpg/figuras/`.

### 8. Predição em uma imagem avulsa (complementar)
Carrega o pré-processador e os modelos salvos e classifica uma imagem fora do dataset, aplicando o mesmo pré-processamento e a mesma extração do treino.

---

## Como rodar

### 1. Pré-requisitos
- [uv](https://docs.astral.sh/uv/) instalado.
- Python 3.10 ou superior (o projeto foi desenvolvido com Python 3.14).

### 2. Dependências

```bash
uv sync
```

Isso cria o ambiente virtual `.venv` com as dependências do `pyproject.toml` (NumPy, pandas, Matplotlib, Pillow, scikit-learn, XGBoost, CatBoost, joblib, tqdm e Jupyter).

### 3. Dataset
Coloque as imagens nesta estrutura, na raiz do projeto:

```
dataset/
├── real/     # imagens reais
└── fake/     # imagens geradas por IA
```

Só os arquivos `.jpg`/`.jpeg` são usados. Os demais formatos e arquivos que não são imagem (`.txt`, `.json`) são ignorados automaticamente. A pasta `dataset/` é grande e não deve ser versionada.

### 4. Executar o notebook

Abra o notebook e rode **Run All**, de cima para baixo. A extração de características (etapa 3) leva cerca de 3 minutos para 10 266 imagens e fica em cache (`features_X.csv`). As configurações de cada etapa estão no início da própria célula (`DATA_DIR`, `OUT_DIR`, `TAMANHO`, `N_WORKERS`, `RECALCULAR`, `USAR_SELECAO` etc.).

> Lembre-se de selecionar o kernel do ambiente virtual para conseguir rodar o notebook.

### 5. Classificar uma imagem avulsa (etapa 8)
1. Copie os arquivos de `dataset_processado_jpg/modelos/` para a pasta `models_Trained/`. O `preprocessador_robusto.joblib` é obrigatório junto com os modelos.
2. Coloque a imagem na raiz do projeto e ajuste `IMAGEM` (e `MODELS_DIR`, se usar outro caminho) na célula da etapa 8.
3. Se o notebook foi reaberto, rode antes as células de configuração (etapa 1), do center crop (etapa 2) e da extração de características (etapa 3). Não é preciso treinar de novo.

### Estrutura gerada

```
dataset_processado_jpg/
├── real/, fake/            # imagens 224x224 processadas
├── metadata_*.csv          # metadados originais e mapa original -> processada
├── features.csv, features_X.csv
├── modelos/                # modelos, preprocessador e partição treino/teste
├── metricas_modelos.csv, predicoes_teste.csv
└── figuras/                # figuras da etapa 7
```

## Tecnologias
Python, NumPy, pandas, Matplotlib, Pillow, scikit-learn, XGBoost, CatBoost, joblib, Jupyter. Dependências gerenciadas com [uv](https://docs.astral.sh/uv/).


<h2 align="center">👨‍💻 Project Contributors</h2>

<div align="center">

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/HumDavid">
        <img src="https://github.com/HumDavid.png" width="100px;" alt="HumDavid"/>
        <br />
        <sub><b>HumDavid</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/GlaucoCiprianoMoreira">
        <img src="https://github.com/GlaucoCiprianoMoreira.png" width="100px;" alt="Glauco"/>
        <br />
        <sub><b>Glauco Cipriano</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/GuilhermeGaspar">
        <img src="https://github.com/GuilhermeGasparr.png" width="100px;" alt="Guilherme"/>
        <br />
        <sub><b>Guilherme Gasparr</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/JoaquimEmanuell">
        <img src="https://github.com/JoaquimEmanuell.png" width="100px;" alt="Joaquim"/>
        <br />
        <sub><b>Joaquim Emanuell</b></sub>
      </a>
    </td>
  </tr>
</table>

</div>
