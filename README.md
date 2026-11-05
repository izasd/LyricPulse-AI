# LyricPulse AI

Plataforma web do TCC sobre classificacao de generos musicais a partir de letras em portugues
brasileiro. O MVP tera uma API FastAPI, um painel em HTML/CSS/JavaScript e uma visualizacao de proximidade
lexical entre os nove generos do benchmark.

## Estado atual

As Etapas 0, 1, 2 e 2.1 estao implementadas: a estrutura do projeto, a API REST, o painel e o
catalogo completo de modelos. O painel web permite escolher entre os ensembles de Regressao Logistica, SVM
linear, CNN, BiLSTM com embeddings aprendidos desde a inicializacao aleatoria, BiLSTM com GloVe e
BERTimbau com fine-tuning completo. A revisao visual final em uma janela comum de notebook e os
analiticos permanecem nas etapas seguintes.

O prototipo visual em `docs/lyricpulse_prototipos.html` orienta a navegacao e a hierarquia do
painel. Os numeros, endpoints e recursos demonstrativos do prototipo nao representam o contrato
final da aplicacao.

## Requisitos

- Windows com PowerShell;
- Python 3.13.0;
- artefatos locais dos ensembles finais gerados com scikit-learn 1.9.0, PyTorch 2.12 e
  Transformers 5.14.1;
- projeto experimental `brazilian-lyrics-genre-classification` disponivel localmente, ou um
  diretorio equivalente com os mesmos manifestos e artefatos.

As versoes de NumPy, SciPy, scikit-learn e joblib foram fixadas para corresponder ao ambiente que
gerou e validou os artefatos atuais. Os modelos e os dados permanecem fora deste repositorio.

## Instalacao

No PowerShell, a partir da raiz deste repositorio:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Configuracao dos modelos

Defina `LYRICPULSE_MODEL_DIR` como a raiz do projeto experimental ou de um pacote local com a
mesma estrutura. O caminho nao e salvo pela aplicacao nem deve ser enviado ao Git.

```powershell
$env:LYRICPULSE_MODEL_DIR = "C:\caminho\para\brazilian-lyrics-genre-classification"
python -m app.inference.check
```

Por padrao, o adaptador procura o catalogo
`docs/manifests/ufmg_web_model_catalog_v1.json`. Outro catalogo relativo pode ser informado por
`LYRICPULSE_MODEL_CATALOG`, sem permitir que ele saia da raiz configurada:

```powershell
$env:LYRICPULSE_MODEL_CATALOG = "docs\manifests\ufmg_web_model_catalog_v1.json"
```

O BERTimbau usa `auto` por padrao: escolhe CUDA quando o PyTorch instalado possui suporte a GPU e
usa CPU nos demais ambientes. A escolha pode ser fixada como `cpu` ou `cuda`:

```powershell
$env:LYRICPULSE_TRANSFORMER_DEVICE = "auto"
```

Se o catalogo nao existir, a aplicacao mantem compatibilidade com um unico manifesto configurado
por `LYRICPULSE_MODEL_MANIFEST`.

Uma validacao bem-sucedida informa apenas nome do modelo, quantidade de membros, classes e tamanho
total. Caminhos locais e conteudo de letras nao aparecem na saida.

Use somente os artefatos confiaveis e validados do projeto experimental, pois arquivos joblib
podem executar codigo durante o carregamento.

## Executar a plataforma

Com o ambiente virtual ativo e `LYRICPULSE_MODEL_DIR` configurada:

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

O painel fica disponivel em `http://127.0.0.1:8000`. A documentacao OpenAPI fica em
`http://127.0.0.1:8000/docs` e o schema JSON em `http://127.0.0.1:8000/openapi.json`.

Endpoints implementados:

- `GET /health`: informa se o catalogo e o modelo recomendado estao prontos;
- `GET /v1/model`: descreve o modelo recomendado, para compatibilidade;
- `GET /v1/models`: lista os modelos selecionaveis e suas metricas documentadas;
- `POST /v1/classify`: recebe `lyrics` e, opcionalmente, `model_id`, com limite de 50.000 caracteres.

Exemplo com texto sintetico:

```powershell
$body = @{
  lyrics = "texto sintetico para validar a API"
  model_id = "svm_linear_tfidf"
} | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/v1/classify" `
  -ContentType "application/json" `
  -Body $body
```

A API carrega o modelo recomendado ao iniciar e os demais na primeira selecao, mantendo-os em
memoria nas requisicoes seguintes. A CNN reconstrui localmente os cinco modelos PyTorch e usa o
vocabulario proprio de cada fold antes do soft voting. As duas BiLSTMs usam o mesmo adaptador e
sua arquitetura bidirecional: uma aprende os embeddings desde a inicializacao aleatoria e a outra
parte dos vetores NILC GloVe de 100 dimensoes, ajustados durante o treinamento. Se o catalogo, um
manifesto ou algum artefato obrigatorio estiver ausente, a API retorna um codigo seguro sem
revelar o caminho local. O BERTimbau completo carrega um checkpoint por vez, combina as cinco
probabilidades e libera o modelo antes do fold seguinte. Esse fluxo evita manter os cinco
Transformers simultaneamente na RAM ou VRAM e nao depende de download nem do cache da Hugging
Face durante a inferencia.

O painel e os endpoints usam o mesmo servidor. A interface envia a letra e o identificador do
modelo escolhido, limpa o campo depois da submissao e nao cria historico de consultas no navegador.

## Verificacoes

```powershell
python -m pytest
```

Para incluir o teste de integracao com os cinco artefatos reais, mantenha
`LYRICPULSE_MODEL_DIR` configurada ao executar a suite. Quando a variavel nao existe, somente esse
teste e ignorado.

## Estrutura

```text
app/
  api/          # contrato HTTP e inicializacao da FastAPI
  inference/    # manifesto, carregamento e inferencia do ensemble
  analytics/    # metricas consolidadas e similaridade lexical
  ui/           # painel HTML/CSS/JavaScript servido pela API
tests/          # verificacoes unitarias e de integracao
```

## Privacidade e interpretacao

A unica caracteristica usada pelos classificadores e o texto da letra, processado em memoria e
descartado depois da resposta. A selecao de `model_id` apenas escolhe o artefato de inferencia.
A Regressao Logistica, a CNN, as duas BiLSTMs e o BERTimbau completo retornam medias de
probabilidades; o SVM retorna margens de decisao, que nao devem ser lidas como probabilidades.
Nenhuma saida constitui classificacao musical definitiva.
A similaridade prevista para o MVP mede proximidade lexical em representacoes TF-IDF.
