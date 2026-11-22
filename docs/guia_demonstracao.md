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

Abrir `http://127.0.0.1:8000` e aguardar o indicador "API online · 6 modelos". Manter o terminal
do servidor aberto durante a demonstracao. Ao terminar, encerrar o servidor com `Ctrl+C`.

## Sequencia de Apresentacao

1. A plataforma abre no **Painel**. Mostrar as 5.372 letras do benchmark (4.273 de
   desenvolvimento e 1.099 de teste), os nove generos, o F1 macro do modelo recomendado e a
   distribuicao das letras de desenvolvimento por genero. O ranking de F1 no teste e descritivo:
   a Regressao Logistica foi escolhida no desenvolvimento, nao pelo teste.
2. Clicar em **+ Classificar letra** ou abrir **Classificar**. Mostrar as seis opcoes de modelo:
   Regressao Logistica, SVM linear, CNN, BiLSTM com embeddings aprendidos, BiLSTM com GloVe e
   BERTimbau completo. A Regressao Logistica inicia como recomendada.
3. Enviar o texto original sintetico abaixo com o modelo recomendado:

   ```text
   texto sintetico para validar a demonstracao local
   ```

   O texto serve para demonstrar o funcionamento do sistema. A classe retornada para esse texto
   nao constitui uma avaliacao da qualidade da classificacao de letras reais.
4. Conferir que o campo foi limpo e que a resposta mostra genero previsto, nove escores coloridos
   por genero, tempo de resposta, quantidade de palavras, modelo e avisos de interpretacao.
5. Opcional: usar **Carregar arquivo** com um `.txt` que contenha somente o texto sintetico. O
   arquivo e lido no navegador e apenas preenche o campo; nada e enviado antes de **Classificar**.
6. Selecionar o SVM e reenviar o mesmo texto. Mostrar a indicacao de margens de decisao, que
   podem ser negativas. Nos outros cinco modelos, a interface apresenta probabilidades medias.
7. Selecionar CNN, as duas BiLSTMs e BERTimbau completo, uma opcao de cada vez. Reenviar o texto
   quando for necessario demonstrar a inferencia. Aguardar a resposta antes de trocar de modelo;
   a primeira carga e o BERTimbau podem levar mais tempo.
8. Voltar ao **Painel** e mostrar o resumo das classificacoes da sessao. Ele guarda somente modelo,
   genero, escore, palavras e tempo, sem o texto, e desaparece ao recarregar a pagina.
9. Abrir **Sobre o modelo**. O seletor no topo usa a mesma escolha da tela Classificar. Conferir
   que nome, representacao, versao e resultados acompanham a opcao selecionada. Mostrar F1 macro
   no desenvolvimento e os resultados experimentais do teste final.
10. Na matriz de confusao, explicar: cada linha corresponde ao genero real e cada coluna, ao genero
    previsto; os percentuais sao calculados por linha. A diagonal mostra os acertos. Passar o
    cursor sobre uma celula para consultar tambem a contagem de letras. O ranking indica as
    confusoes mais frequentes, na direcao real para previsto.
11. Abrir **Similaridade**. Mostrar a matriz dos nove generos, o mapa de proximidade e o ranking
    dos tres generos mais proximos de cada um. Trocar o genero central pelo seletor ou clicando em
    um circulo. A analise usa as 4.273 letras de desenvolvimento e mede proximidade lexical por
    TF-IDF e similaridade do cosseno; o teste final nao participou dos centroides. Comentar a
    ressalva sobre os rotulos herdados ao interpretar a proximidade entre MPB, rap e rock.
12. Abrir **API & Docs**. Mostrar os endpoints, a resposta real de exemplo e as requisicoes em
    cURL e PowerShell. Abrir **Abrir documentacao** para o OpenAPI, que funciona sem internet.

## Capturas para a Entrega

Revisar as telas em uma janela de notebook e salvar as capturas em `results/demonstracao/`, que
permanece fora do Git. Usar somente o texto sintetico acima e recortar a area da aplicacao para
evitar que abas, contas ou notificacoes pessoais aparecam.

| Nome sugerido | Conteudo |
| --- | --- |
| `00_painel.png` | Totais do benchmark, distribuicao por genero e ranking de F1 |
| `01_classificacao.png` | Modelo recomendado e resultado com nove escores |
| `02_selecao_modelos.png` | Opcoes de modelo com as seis escolhas |
| `03_resultados_generos.png` | Matriz de confusao e ranking, com o nome do modelo visivel |
| `04_similaridade.png` | Matriz lexical, mapa de proximidade e ranking por genero |
| `05_openapi.png` | Documentacao das rotas e contrato de classificacao |

Estas capturas documentam a plataforma. Sua inclusao no texto do TCC depende de revisao separada
pela autora.

## Conferencia Final

- As opcoes de modelo e o seletor de Sobre o modelo mostram sempre a mesma escolha.
- O seletor altera o modelo executado e a representacao descrita.
- O nome do modelo esta visivel junto ao resultado e a matriz correspondente.
- O campo da letra fica vazio depois de enviar a consulta.
- Uma entrada vazia apresenta uma mensagem compreensivel.
- O SVM identifica suas margens de decisao corretamente.
- As matrizes indicam conjunto de origem, orientacao e significado dos valores.
- O OpenAPI abre no mesmo servidor local, inclusive sem internet.
- O resumo da sessao no Painel nao mostra o texto das letras.
