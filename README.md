# LyricPulse AI

Plataforma web do Trabalho de Conclusao de Curso *LyricPulse AI: classificacao automatica de
generos musicais brasileiros a partir de letras* (Bacharelado em Sistemas de Informacao, Ifes,
Campus Cachoeiro de Itapemirim, 2026). Possui uma API FastAPI, um painel em HTML/CSS/JavaScript e
uma visualizacao de proximidade lexical entre os nove generos do benchmark. Os experimentos, o
treinamento e os manifestos dos modelos ficam no repositorio
[brazilian-lyrics-genre-classification](https://github.com/izasd/brazilian-lyrics-genre-classification).

## Estado atual

A plataforma esta concluida e foi demonstrada localmente. O painel permite escolher entre os
ensembles de Regressao Logistica, SVM linear, CNN, BiLSTM com embeddings aprendidos desde a
inicializacao aleatoria, BiLSTM com GloVe e BERTimbau com fine-tuning completo. A proximidade
lexical e as matrizes de confusao agregadas do teste final sao exibidas sem publicar letras.

A interface tem as telas Painel, Classificar (com opcoes de modelo e **Carregar arquivo**),
Similaridade (matriz, mapa de proximidade e ranking por genero), Sobre o modelo e API & Docs. O
visual segue um prototipo de telas fornecido pelo orientador, que nao faz parte deste repositorio.
As telas mostram somente dados reais da API e dos artefatos agregados; recursos do prototipo sem
base experimental, como termos influentes ou deteccao de conteudo explicito, nao foram incluidos.
As capturas finais da demonstracao foram feitas em 24/11/2026 e estao no texto do TCC.

## Requisitos

- Windows com PowerShell;
- Python 3.13.0;
- artefatos locais dos ensembles finais gerados com scikit-learn 1.9.0, PyTorch 2.12 e
  Transformers 5.14.1;
- projeto experimental
  [brazilian-lyrics-genre-classification](https://github.com/izasd/brazilian-lyrics-genre-classification)
  disponivel localmente, com os modelos treinados, ou um diretorio equivalente com os mesmos
  manifestos e artefatos. Os modelos nao sao distribuidos e precisam ser treinados com os
  comandos daquele repositorio.

As versoes de NumPy, SciPy, scikit-learn e joblib foram fixadas para corresponder ao ambiente que
gerou e validou os artefatos atuais. Os modelos e os dados permanecem fora deste repositorio.

## Instalacao

No PowerShell, a partir da raiz deste repositorio:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt -c constraints-windows-py313.txt
```

O arquivo `constraints-windows-py313.txt` fixa tambem as dependencias indiretas da instalacao
validada em Windows/Python 3.13.0 em 11/11/2026. Nessa verificacao, um ambiente virtual novo, sem
herdar pacotes do sistema, instalou os requisitos e passou nos 42 testes Python com os seis
modelos reais. Para atualizar dependencias, revisar os requisitos e gerar novamente as restricoes
somente depois de validar um novo ambiente.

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
`http://127.0.0.1:8000/docs` e o schema JSON em `http://127.0.0.1:8000/openapi.json`. O `/docs`
usa os arquivos locais do Swagger UI em `app/ui/static/vendor/swagger-ui` e funciona sem internet;
o ReDoc nao e publicado.

O [guia de demonstracao](docs/guia_demonstracao.md) descreve uma sequencia para apresentar a
classificacao, os modelos selecionaveis, os resultados por genero e a similaridade lexical, com
texto sintetico e orientacoes para as capturas da entrega.

Endpoints implementados:

- `GET /health`: informa se o catalogo e o modelo recomendado estao prontos;
- `GET /v1/model`: descreve o modelo recomendado, para compatibilidade;
- `GET /v1/models`: lista os modelos selecionaveis e suas metricas documentadas;
- `GET /v1/analytics/similarity`: retorna a matriz e o ranking de proximidade lexical;
- `GET /v1/analytics/evaluation`: retorna metricas e matrizes agregadas do teste final;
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
modelo escolhido e limpa o campo depois da submissao. O botao **Carregar arquivo** le um `.txt` no
proprio navegador (UTF-8 ou Windows-1252) e apenas preenche o campo; nada e enviado antes do clique
em Classificar. O Painel mostra um resumo das classificacoes da aba atual (modelo, genero, escore,
palavras e tempo de resposta), mantido somente em memoria, sem o texto da letra e sem
`localStorage`; ele desaparece ao recarregar a pagina.

Antes da inferencia, a API normaliza a entrada em `app/inference/text.py`: remove acentos e
pontuacao e reduz espacos repetidos. Isso aproxima o texto colado do formato da coluna "Letra
Tratada" usada no treinamento, que nao tem pontuacao e, na pratica, nao tem acentos. A
normalizacao nao altera nenhum modelo.

## Similaridade lexical

O artefato `app/analytics/lexical_similarity_v1.json` foi calculado somente com as 4.273 letras do
conjunto de desenvolvimento do benchmark UFMG. O teste congelado de 1.099 letras nao participa do
ajuste do TF-IDF, dos centroides nem da matriz. O JSON publicado contem apenas hashes, contagens e
valores agregados.

Para reproduzir o artefato com o dataset local do projeto experimental:

```powershell
python scripts/generate_similarity_artifact.py `
  --dataset ..\brazilian-lyrics-genre-classification\data\processed\ufmg_benchmark_cv5.csv `
  --manifest ..\brazilian-lyrics-genre-classification\docs\manifests\ufmg_benchmark_cv5.csv
```

O gerador valida os hashes congelados, usa TF-IDF de palavras e bigramas, calcula um centroide por
genero e aplica similaridade do cosseno. A saida representa proximidade lexical no conjunto de
desenvolvimento, nao similaridade musical.

## Resultados experimentais

O artefato `app/analytics/experimental_evaluation_v1.json` reune somente resultados agregados dos
seis ensembles aprovados. Ele contem metricas, contagens e matrizes de confusao do teste congelado
de 1.099 letras e 129 artistas. O teste nao foi usado para escolher configuracoes, e nenhuma letra,
previsao individual ou identificador de artista e publicado.

Para reproduzir o artefato a partir das saidas auditadas do projeto experimental:

```powershell
python scripts/generate_evaluation_artifact.py `
  --output-manifest ..\brazilian-lyrics-genre-classification\docs\manifests\ufmg_final_test_outputs_v1.json `
  --metrics-root ..\brazilian-lyrics-genre-classification\results\metrics\fixed_test\ufmg_final_test_ensemble_v1 `
  --predictions-root ..\brazilian-lyrics-genre-classification\results\predictions\fixed_test\ufmg_final_test_ensemble_v1
```

O gerador confere o hash do manifesto final, exige a auditoria aprovada e valida cada acuracia
contra as predicoes antes de salvar o JSON agregado.

## Verificacoes

Com o ambiente virtual ativo, execute os testes independentes dos modelos locais:

```powershell
python -m pip check
python -m pytest -m "not integration"
```

Os testes de comportamento da interface usam somente os recursos padrao do Node.js 22. Nao e
necessario instalar pacotes npm, e o Node.js nao e necessario para executar a plataforma:

```powershell
node --test tests/ui.test.cjs
```

Para verificar o catalogo real e executar os seis ensembles pela API, configure
`LYRICPULSE_MODEL_DIR` conforme a secao de configuracao e execute:

```powershell
$env:LYRICPULSE_TRANSFORMER_DEVICE = "cpu"
python -m pytest
```

As integracoes usam texto sintetico, sem executar treinamento nem consultar o dataset de teste.
Elas verificam todos os modelos do catalogo, os nove escores por resposta, a diferenca entre
probabilidades e margens do SVM e a correspondencia com as metricas agregadas aprovadas.
Sem `LYRICPULSE_MODEL_DIR`, os testes marcados como `integration` sao ignorados.

Os testes da interface executam o JavaScript com uma superficie DOM simulada. Eles verificam a
troca de modelo e de matriz, a sincronia entre as opcoes de modelo e o seletor, o descarte do texto
apos envio, os estados de carregamento, o tratamento de API indisponivel, a rejeicao de respostas
incompletas, os totais do Painel, o resumo da sessao sem letras, a leitura e a rejeicao de arquivos
e o mapa de proximidade. A revisao visual no navegador e uma verificacao adicional.

Em 16/11/2026, com os seis modelos reais, a suite Python passou com 52 testes (42 independentes dos
modelos e 10 de integracao) e a suite da interface passou com 21 testes.

O workflow `.github/workflows/ci.yml` executa, a cada envio, os testes independentes dos modelos
(PyTorch para CPU, sem os artefatos) e os testes da interface com Node.js 22.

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
A similaridade implementada mede proximidade lexical em representacoes TF-IDF, nao similaridade
musical. Os rotulos de genero sao herdados da base de origem, que atribui o genero ao artista, e
nao a cada musica; por isso, parte das letras tem rotulo que nao corresponde ao conteudo
(Execucoes 37, 38 e 41 do registro de treinamento do projeto experimental).

## Componentes de terceiros

- Fontes Syne e DM Mono, sob SIL Open Font License 1.1 (`app/ui/static/fonts/OFL-*.txt`).
- Swagger UI 5.17.14, sob Apache License 2.0 (`app/ui/static/vendor/swagger-ui/LICENSE`).

## Licenca

O codigo desta plataforma esta sob a licenca MIT (arquivo `LICENSE`). Os componentes de terceiros
acima mantem as proprias licencas. Os modelos treinados e os dados nao fazem parte do repositorio.
