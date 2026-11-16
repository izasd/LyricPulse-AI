# Demonstracao Local do LyricPulse AI

## Preparacao

Na raiz do repositorio da plataforma, com o ambiente instalado conforme o README:

```powershell
.\.venv\Scripts\Activate.ps1
$env:LYRICPULSE_MODEL_DIR = (Resolve-Path '..\brazilian-lyrics-genre-classification').Path
$env:LYRICPULSE_TRANSFORMER_DEVICE = 'cpu'
python -m app.inference.check
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

O caminho acima pressupoe que os dois repositorios estao lado a lado. Para outra organizacao,
ajustar `LYRICPULSE_MODEL_DIR` para a raiz que contem o catalogo e os artefatos locais.

Abrir `http://127.0.0.1:8000` e aguardar o indicador "API e modelos prontos". Manter o terminal
do servidor aberto durante a demonstracao. Ao terminar, encerrar o servidor com `Ctrl+C`.

## Sequencia de Apresentacao

1. Na tela **Classificar**, mostrar o seletor. Estao disponiveis Regressao Logistica, SVM linear,
   CNN, BiLSTM com embeddings aprendidos, BiLSTM com GloVe e BERTimbau completo. A Regressao
   Logistica inicia como recomendada, conforme a comparacao no conjunto de desenvolvimento.
2. Enviar o texto original sintetico abaixo com o modelo recomendado:

   ```text
   texto sintetico para validar a demonstracao local
   ```

   O texto serve para demonstrar o funcionamento do sistema. A classe retornada para esse texto
   nao constitui uma avaliacao da qualidade da classificacao de letras reais.
3. Conferir que o campo foi limpo e que a resposta mostra genero previsto, nove escores,
   identificacao do modelo e avisos de interpretacao.
4. Selecionar o SVM e reenviar o mesmo texto. Mostrar a indicacao de escores de decisao, que
   podem ser negativos. Nos outros cinco modelos, a interface apresenta probabilidades medias.
5. Selecionar CNN, as duas BiLSTMs e BERTimbau completo, uma opcao de cada vez. Reenviar o texto
   quando for necessario demonstrar a inferencia. Aguardar a resposta antes de trocar de modelo;
   a primeira carga e o BERTimbau podem levar mais tempo.
6. Abrir **Sobre o modelo**. Conferir que nome, representacao e resultados acompanham a opcao
   selecionada. Mostrar F1 macro no desenvolvimento e os resultados experimentais do teste final.
7. Na matriz de confusao, explicar: cada linha corresponde ao genero real e cada coluna, ao genero
   previsto; os percentuais sao calculados por linha. A diagonal mostra os acertos. Passar o
   cursor sobre uma celula para consultar tambem a contagem de letras. O ranking indica as
   confusoes mais frequentes, na direcao real para previsto.
8. Abrir **Similaridade**. Mostrar a matriz dos nove generos e o ranking dos pares mais proximos.
   A analise usa as 4.273 letras de desenvolvimento e mede proximidade lexical por TF-IDF e
   similaridade do cosseno. Os dados do teste final nao participaram da construcao dos centroides.
9. Abrir **API & Docs** e o link **Abrir OpenAPI**. Mostrar os contratos de entrada e saida e a
   selecao do modelo pelo campo `model_id`.

## Capturas para a Entrega

Revisar as telas em uma janela de notebook e salvar as capturas em `results/demonstracao/`, que
permanece fora do Git. Usar somente o texto sintetico acima e recortar a area da aplicacao para
evitar que abas, contas ou notificacoes pessoais aparecam.

| Nome sugerido | Conteudo |
| --- | --- |
| `01_classificacao.png` | Modelo recomendado e resultado com nove escores |
| `02_selecao_modelos.png` | Catalogo com as seis opcoes |
| `03_resultados_generos.png` | Matriz de confusao e ranking, com o nome do modelo visivel |
| `04_similaridade.png` | Matriz lexical, pares mais proximos e contexto dos dados |
| `05_openapi.png` | Documentacao das rotas e contrato de classificacao |

Estas capturas documentam a plataforma. Sua inclusao no texto do TCC depende de revisao separada
pela autora.

## Conferencia Final

- O seletor altera o modelo executado e a representacao descrita.
- O nome do modelo esta visivel junto ao resultado e a matriz correspondente.
- O campo da letra fica vazio depois de enviar a consulta.
- Uma entrada vazia apresenta uma mensagem compreensivel.
- O SVM identifica suas margens de decisao corretamente.
- As matrizes indicam conjunto de origem, orientacao e significado dos valores.
- O OpenAPI abre no mesmo servidor local.
