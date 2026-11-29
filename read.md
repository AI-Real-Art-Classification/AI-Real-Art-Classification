Pipeline do projeto
1. Leitura e padronização do dataset
- Ler dataset/real e dataset/fake.
- Identificar formatos, dimensões e imagens inválidas.
- Registrar estatísticas antes e depois do processamento.

2. Pré-processamento
- Converter para RGB ou escala de cinza, conforme a técnica.
- Aplicar Center Crop de 224 × 224.
- Garantir dimensões padronizadas.
- Salvar as imagens processadas.

3. Extração de características (Feature Extraction)
- Características espaciais.
- Características de frequência.
- Características estatísticas.
- Características de textura.
- Características de bordas.

4. Construção do DataFrame
- Uma linha por imagem.
- Uma coluna por característica extraída.
- Uma coluna classe, contendo fake ou real.

5. Treinamento dos classificadores
- Separação treino e teste.
- Normalização das features (uso de normalização robusta com IQR).
- Treinamento dos diferentes algoritmos (KNN, SVC, Random Forest, Gradient Boosting, CatBoosting, XGBoosting, MLP).

6. Avaliação dos modelos
- Matrizes de confusão.
- Métricas individuais por classe (Recall real/fake, precisão real/fake e F1-Score real/fake).
- Comparação geral dos classificadores.
- Gráficos e interpretação dos resultados.