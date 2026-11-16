"use strict";

const pageMetadata = {
  classify: {
    title: "Classificar letra",
    subtitle: "Envie uma letra e obtenha o gênero previsto",
  },
  model: {
    title: "Sobre o modelo",
    subtitle: "Método, resultados experimentais, limitações e privacidade",
  },
  similarity: {
    title: "Similaridade entre gêneros",
    subtitle: "Proximidade lexical calculada no conjunto de desenvolvimento",
  },
  api: {
    title: "API REST & Documentação",
    subtitle: "Contrato atual e documentação OpenAPI",
  },
};

const elements = {
  body: document.body,
  menuButton: document.querySelector("#menu-button"),
  navButtons: [...document.querySelectorAll(".nav-item[data-page]")],
  pages: [...document.querySelectorAll(".page")],
  pageTitle: document.querySelector("#page-title"),
  pageSubtitle: document.querySelector("#page-subtitle"),
  serviceBadge: document.querySelector("#service-badge"),
  serviceLabel: document.querySelector("#service-label"),
  form: document.querySelector("#classification-form"),
  modelSelect: document.querySelector("#model-select"),
  modelSelectDescription: document.querySelector("#model-select-description"),
  lyricsInput: document.querySelector("#lyrics-input"),
  characterCount: document.querySelector("#character-count"),
  formMessage: document.querySelector("#form-message"),
  classifyButton: document.querySelector("#classify-button"),
  clearButton: document.querySelector("#clear-button"),
  resultEmpty: document.querySelector("#result-empty"),
  resultLoading: document.querySelector("#result-loading"),
  resultContent: document.querySelector("#result-content"),
  predictedGenre: document.querySelector("#predicted-genre"),
  topScore: document.querySelector("#top-score"),
  scoreList: document.querySelector("#score-list"),
  scoreMethod: document.querySelector("#score-method"),
  resultWarnings: document.querySelector("#result-warnings"),
  resultModel: document.querySelector("#result-model"),
  evaluationLoading: document.querySelector("#evaluation-loading"),
  evaluationError: document.querySelector("#evaluation-error"),
  evaluationContent: document.querySelector("#evaluation-content"),
  evaluationMatrix: document.querySelector("#evaluation-matrix"),
  evaluationConfusions: document.querySelector("#evaluation-confusions"),
  similarityLoading: document.querySelector("#similarity-loading"),
  similarityError: document.querySelector("#similarity-error"),
  similarityContent: document.querySelector("#similarity-content"),
  similarityMatrix: document.querySelector("#similarity-matrix"),
  similarityRanking: document.querySelector("#similarity-ranking"),
};

const modelsById = new Map();
let evaluationArtifact = null;
let similarityLoaded = false;
let similarityLoading = false;
let serviceReady = false;
let isClassifying = false;

const modelRepresentations = {
  logreg_tfidf: "TF-IDF de palavras e bigramas",
  svm_linear_tfidf: "TF-IDF de palavras e bigramas",
  cnn: "Embeddings de palavras aprendidos no treinamento",
  bilstm_random: "Embeddings de palavras aprendidos no treinamento",
  bilstm_glove: "Embeddings GloVe ajustados no treinamento",
  bertimbau_full: "Subtokens e representações contextuais do BERTimbau",
};

function showPage(pageName) {
  const metadata = pageMetadata[pageName];
  if (!metadata) return;

  elements.pages.forEach((page) => {
    page.classList.toggle("active", page.id === `page-${pageName}`);
  });
  elements.navButtons.forEach((button) => {
    const active = button.dataset.page === pageName;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  elements.pageTitle.textContent = metadata.title;
  elements.pageSubtitle.textContent = metadata.subtitle;
  elements.body.classList.remove("menu-open");
  elements.menuButton.setAttribute("aria-expanded", "false");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function setServiceStatus(kind, label) {
  elements.serviceBadge.classList.remove("checking", "error");
  if (kind) elements.serviceBadge.classList.add(kind);
  elements.serviceLabel.textContent = label;
}

function updateClassificationAvailability() {
  const model = selectedModel();
  elements.classifyButton.disabled = isClassifying || !serviceReady || !model?.available;
  elements.modelSelect.disabled = isClassifying || !serviceReady;
}

function formatMetric(value) {
  return Number.isFinite(value) ? value.toFixed(4).replace(".", ",") : "—";
}

function setText(selector, value) {
  const element = document.querySelector(selector);
  if (element) element.textContent = value;
}

function renderModel(model) {
  setText("#model-strip-name", model.name);
  setText("#model-strip-version", model.version);
  setText("#model-strip-classes", String(model.classes.length));
  setText("#model-strip-members", String(model.members));
  setText("#model-class-list", model.classes.join(", "));
  setText("#model-method-title", model.name);
  setText("#model-method-description", model.description);
  setText("#model-representation", modelRepresentations[model.id] || "Representação textual do modelo selecionado");
  setText(
    "#model-aggregation",
    model.output_kind === "probability"
      ? "Média das probabilidades de cinco folds"
      : "Média dos escores de decisão de cinco folds",
  );

  const metrics = model.metrics || {};
  setText("#metric-development-f1", formatMetric(metrics.development_f1_macro_mean));
  setText("#metric-development-std", formatMetric(metrics.development_f1_macro_std));
  setText("#metric-test-f1", formatMetric(metrics.frozen_test_f1_macro));
  setText("#metric-test-accuracy", formatMetric(metrics.frozen_test_accuracy));

  const warningContainer = document.querySelector("#model-warnings");
  warningContainer.replaceChildren();
  (model.warnings || []).forEach((warning) => {
    const item = document.createElement("div");
    item.className = "explanation-item";
    item.textContent = warning;
    warningContainer.appendChild(item);
  });
  renderEvaluation(model.id);
}

function selectedModel() {
  return modelsById.get(elements.modelSelect.value) || null;
}

function renderModelSelector(catalog) {
  modelsById.clear();
  elements.modelSelect.replaceChildren();
  catalog.models.forEach((model) => {
    modelsById.set(model.id, model);
    const option = document.createElement("option");
    option.value = model.id;
    option.disabled = !model.available;
    option.textContent = `${model.name}${model.recommended ? " · recomendado" : ""}`;
    elements.modelSelect.appendChild(option);
  });
  elements.modelSelect.value = catalog.default_model_id;
  const model = selectedModel();
  if (model) {
    elements.modelSelectDescription.textContent = model.description;
    renderModel(model);
  }
  updateClassificationAvailability();
}

function isValidCatalog(catalog) {
  if (!catalog || !Array.isArray(catalog.models) || catalog.models.length === 0) return false;
  const validModels = catalog.models.every((model) =>
    model && [model.id, model.name, model.version, model.description].every((value) => typeof value === "string")
    && typeof model.available === "boolean"
    && ["probability", "decision_score"].includes(model.output_kind)
    && Array.isArray(model.classes) && model.classes.length === 9
    && model.classes.every((genre) => typeof genre === "string")
    && new Set(model.classes).size === 9);
  return validModels && new Set(catalog.models.map((model) => model.id)).size === catalog.models.length
    && catalog.models.some((model) => model.id === catalog.default_model_id && model.available);
}

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function errorMessage(payload, fallback) {
  const message = payload?.error?.message;
  return typeof message === "string" && message ? message : fallback;
}

async function initializeStatus() {
  serviceReady = false;
  updateClassificationAvailability();
  try {
    const [healthResponse, modelsResponse] = await Promise.all([
      fetch("/health", { headers: { Accept: "application/json" }, cache: "no-store" }),
      fetch("/v1/models", { headers: { Accept: "application/json" }, cache: "no-store" }),
    ]);
    const health = await readJson(healthResponse);
    const catalog = await readJson(modelsResponse);

    if (!healthResponse.ok || !health?.model_ready) {
      setServiceStatus("error", "Modelo indisponível");
      setText("#model-strip-name", "Informações indisponíveis");
      return;
    }
    if (!modelsResponse.ok || !isValidCatalog(catalog)) {
      setServiceStatus("error", "Catálogo indisponível");
      setText("#model-strip-name", "Não foi possível carregar os modelos");
      return;
    }
    serviceReady = true;
    setServiceStatus("", "API e modelos prontos");
    renderModelSelector(catalog);
  } catch {
    serviceReady = false;
    setServiceStatus("error", "API indisponível");
    setText("#model-strip-name", "Não foi possível carregar o modelo");
  } finally {
    updateClassificationAvailability();
  }
}

function setResultState(state) {
  elements.resultEmpty.classList.toggle("hidden", state !== "empty");
  elements.resultLoading.classList.toggle("hidden", state !== "loading");
  elements.resultContent.classList.toggle("hidden", state !== "content");
}

function renderScores(scores, predictedGenre, scoreType) {
  elements.scoreList.replaceChildren();
  const entries = Object.entries(scores).sort((left, right) => right[1] - left[1]);
  const values = entries.map(([, score]) => score);
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const range = maximum - minimum;
  entries
    .forEach(([genre, score]) => {
      const row = document.createElement("div");
      row.className = `score-row${genre === predictedGenre ? " winner" : ""}`;

      const label = document.createElement("span");
      label.className = "score-label";
      label.textContent = displayGenre(genre);

      const track = document.createElement("div");
      track.className = "score-track";
      const fill = document.createElement("div");
      fill.className = "score-fill";
      const width = scoreType === "probability"
        ? score * 100
        : (range === 0 ? 100 : 8 + (92 * (score - minimum)) / range);
      fill.style.width = `${Math.max(0, Math.min(100, width))}%`;
      track.appendChild(fill);

      const value = document.createElement("span");
      value.className = "score-value";
      value.textContent = score.toFixed(4).replace(".", ",");

      row.append(label, track, value);
      elements.scoreList.appendChild(row);
    });
}

function renderWarnings(warnings) {
  elements.resultWarnings.replaceChildren();
  warnings.forEach((warning) => {
    const item = document.createElement("div");
    item.className = "warning-item";
    item.textContent = warning;
    elements.resultWarnings.appendChild(item);
  });
}

function renderResult(result) {
  const topScore = result.scores[result.predicted_genre];
  elements.predictedGenre.textContent = displayGenre(result.predicted_genre);
  elements.topScore.textContent = Number(topScore).toFixed(4).replace(".", ",");
  elements.resultModel.textContent = `${result.model.name} · ${result.model.version}`;
  elements.scoreMethod.textContent = result.score_type === "probability"
    ? "probabilidades médias · 5 folds"
    : "escores de decisão médios · 5 folds";
  renderScores(result.scores, result.predicted_genre, result.score_type);
  renderWarnings(result.warnings || []);
  setResultState("content");
}

function isValidClassification(result, model) {
  if (!result || !result.scores || !result.model || !model) return false;
  if (result.model.id !== model.id || result.score_type !== model.output_kind
      || result.model.score_type !== result.score_type
      || typeof result.model.name !== "string" || typeof result.model.version !== "string"
      || !model.classes.includes(result.predicted_genre)
      || !Array.isArray(result.warnings)
      || !result.warnings.every((warning) => typeof warning === "string")) return false;
  const scores = Object.values(result.scores);
  if (Object.keys(result.scores).length !== model.classes.length
      || !model.classes.every((genre) => Number.isFinite(result.scores[genre]))) return false;
  if (result.score_type === "probability"
      && (scores.some((score) => score < 0 || score > 1)
      || Math.abs(scores.reduce((sum, score) => sum + score, 0) - 1) > 1e-4)) return false;
  return result.scores[result.predicted_genre] === Math.max(...scores);
}

function displayGenre(genre) {
  if (genre.toLocaleLowerCase("pt-BR") === "mpb") return "MPB";
  return genre.charAt(0).toLocaleUpperCase("pt-BR") + genre.slice(1);
}

function formatPercentage(value) {
  return `${(Number(value) * 100).toFixed(1).replace(".", ",")}%`;
}

function shortGenre(genre) {
  return displayGenre(genre.replace("gospel/religioso", "gospel"));
}

function renderEvaluationMatrix(evaluation) {
  const table = document.createElement("table");
  table.className = "evaluation-table";

  const caption = document.createElement("caption");
  caption.className = "sr-only";
  caption.textContent = "Matriz de confusão normalizada por gênero real";
  table.appendChild(caption);

  const header = document.createElement("tr");
  header.appendChild(document.createElement("th"));
  evaluationArtifact.labels.forEach((genre) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = shortGenre(genre);
    cell.title = displayGenre(genre);
    header.appendChild(cell);
  });
  const head = document.createElement("thead");
  head.appendChild(header);
  table.appendChild(head);

  const body = document.createElement("tbody");
  evaluation.normalized_confusion_matrix.forEach((row, rowIndex) => {
    const tableRow = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = displayGenre(evaluationArtifact.labels[rowIndex]);
    tableRow.appendChild(label);

    row.forEach((rawValue, columnIndex) => {
      const value = Number(rawValue);
      const count = evaluation.confusion_matrix[rowIndex][columnIndex];
      const diagonal = rowIndex === columnIndex;
      const alpha = 0.05 + (0.87 * Math.sqrt(value));
      const color = diagonal ? "29, 158, 117" : "127, 119, 221";
      const cell = document.createElement("td");
      const countLabel = count === 1 ? "letra" : "letras";
      cell.style.backgroundColor = `rgba(${color}, ${alpha})`;
      if (value >= 0.45) cell.classList.add("strong");
      if (diagonal) cell.classList.add("diagonal");
      cell.textContent = formatPercentage(value);
      cell.title = `${displayGenre(evaluationArtifact.labels[rowIndex])} → ${displayGenre(evaluationArtifact.labels[columnIndex])}: ${count} ${countLabel} (${formatPercentage(value)})`;
      cell.setAttribute("aria-label", cell.title);
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  });
  table.appendChild(body);
  elements.evaluationMatrix.replaceChildren(table);
}

function renderEvaluationConfusions(evaluation) {
  elements.evaluationConfusions.replaceChildren();
  evaluation.top_confusions.slice(0, 6).forEach((confusion, index) => {
    const item = document.createElement("div");
    item.className = "confusion-item";

    const position = document.createElement("span");
    position.className = "pair-position";
    position.textContent = String(index + 1).padStart(2, "0");

    const content = document.createElement("div");
    content.className = "confusion-content";
    const heading = document.createElement("strong");
    heading.textContent = `${displayGenre(confusion.actual)} → ${displayGenre(confusion.predicted)}`;
    const detail = document.createElement("span");
    detail.textContent = `${confusion.count} letras · ${formatPercentage(confusion.rate)} do gênero real`;
    const track = document.createElement("div");
    track.className = "confusion-track";
    const fill = document.createElement("div");
    fill.className = "confusion-fill";
    fill.style.width = `${Math.max(0, Math.min(100, confusion.rate * 100))}%`;
    track.appendChild(fill);
    content.append(heading, detail, track);
    item.append(position, content);
    elements.evaluationConfusions.appendChild(item);
  });
}

function renderEvaluation(modelId) {
  if (!evaluationArtifact) return;
  const evaluation = evaluationArtifact.models[modelId];
  if (!evaluation) {
    elements.evaluationLoading.classList.add("hidden");
    elements.evaluationContent.classList.add("hidden");
    elements.evaluationError.classList.remove("hidden");
    return;
  }
  const model = modelsById.get(modelId);

  setText("#evaluation-model-name", model?.name || modelId);
  setText("#evaluation-notice", evaluationArtifact.notice);
  setText(
    "#evaluation-test-rows",
    Number(evaluationArtifact.source.rows).toLocaleString("pt-BR"),
  );
  setText("#evaluation-test-groups", String(evaluationArtifact.source.groups));
  setText("#metric-test-f1", formatMetric(evaluation.metrics.f1_macro));
  setText("#metric-test-accuracy", formatMetric(evaluation.metrics.accuracy));
  renderEvaluationMatrix(evaluation);
  renderEvaluationConfusions(evaluation);
  elements.evaluationLoading.classList.add("hidden");
  elements.evaluationError.classList.add("hidden");
  elements.evaluationContent.classList.remove("hidden");
}

async function initializeEvaluation() {
  try {
    const response = await fetch("/v1/analytics/evaluation", {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    const artifact = await readJson(response);
    if (!response.ok || !artifact) throw new Error("evaluation unavailable");
    evaluationArtifact = artifact;
    renderEvaluation(elements.modelSelect.value);
  } catch {
    elements.evaluationLoading.classList.add("hidden");
    elements.evaluationContent.classList.add("hidden");
    elements.evaluationError.classList.remove("hidden");
  }
}

function formatSimilarity(value) {
  return Number(value).toFixed(3).replace(".", ",");
}

function renderSimilarityMatrix(artifact) {
  const offDiagonal = artifact.matrix.flatMap((row, rowIndex) =>
    row.filter((_value, columnIndex) => rowIndex !== columnIndex));
  const minimum = Math.min(...offDiagonal);
  const maximum = Math.max(...offDiagonal);
  const range = maximum - minimum || 1;
  const table = document.createElement("table");
  table.className = "similarity-table";

  const caption = document.createElement("caption");
  caption.className = "sr-only";
  caption.textContent = "Similaridade do cosseno entre centroides TF-IDF por gênero";
  table.appendChild(caption);

  const header = document.createElement("tr");
  header.appendChild(document.createElement("th"));
  artifact.genres.forEach((genre) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = displayGenre(genre.replace("gospel/religioso", "gospel"));
    cell.title = displayGenre(genre);
    header.appendChild(cell);
  });
  const head = document.createElement("thead");
  head.appendChild(header);
  table.appendChild(head);

  const body = document.createElement("tbody");
  artifact.matrix.forEach((row, rowIndex) => {
    const tableRow = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = displayGenre(artifact.genres[rowIndex]);
    tableRow.appendChild(label);

    row.forEach((rawValue, columnIndex) => {
      const value = Number(rawValue);
      const cell = document.createElement("td");
      const diagonal = rowIndex === columnIndex;
      const strength = diagonal ? 1 : (value - minimum) / range;
      const alpha = diagonal ? 0.92 : 0.1 + (0.68 * strength);
      cell.style.backgroundColor = `rgba(29, 158, 117, ${alpha})`;
      if (diagonal || strength > 0.7) cell.classList.add("strong");
      if (diagonal) cell.classList.add("diagonal");
      cell.textContent = formatSimilarity(value);
      cell.title = `${displayGenre(artifact.genres[rowIndex])} × ${displayGenre(artifact.genres[columnIndex])}: ${formatSimilarity(value)}`;
      cell.setAttribute("aria-label", cell.title);
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  });
  table.appendChild(body);
  elements.similarityMatrix.replaceChildren(table);
}

function renderSimilarityRanking(artifact) {
  elements.similarityRanking.replaceChildren();
  artifact.ranking.slice(0, 6).forEach((pair, index) => {
    const item = document.createElement("div");
    item.className = "similarity-pair";

    const position = document.createElement("span");
    position.className = "pair-position";
    position.textContent = String(index + 1).padStart(2, "0");

    const content = document.createElement("div");
    content.className = "pair-content";
    const heading = document.createElement("div");
    heading.className = "pair-heading";
    const genres = document.createElement("strong");
    genres.textContent = `${displayGenre(pair.genre_a)} × ${displayGenre(pair.genre_b)}`;
    const score = document.createElement("span");
    score.textContent = formatSimilarity(pair.similarity);
    heading.append(genres, score);

    const track = document.createElement("div");
    track.className = "pair-track";
    const fill = document.createElement("div");
    fill.className = "pair-fill";
    fill.style.width = `${Math.max(0, Math.min(100, pair.similarity * 100))}%`;
    track.appendChild(fill);
    content.append(heading, track);
    item.append(position, content);
    elements.similarityRanking.appendChild(item);
  });
}

function renderSimilarity(artifact) {
  setText("#similarity-document-count", Number(artifact.source.documents).toLocaleString("pt-BR"));
  setText("#similarity-genre-count", String(artifact.source.genres));
  setText("#similarity-source", `${artifact.source.dataset_id} · ${artifact.source.split}`);
  setText(
    "#similarity-source-detail",
    `${Number(artifact.source.documents).toLocaleString("pt-BR")} letras; teste congelado excluído do cálculo`,
  );
  setText("#similarity-representation", artifact.method.representation);
  setText(
    "#similarity-vocabulary",
    `${Number(artifact.method.vocabulary_size).toLocaleString("pt-BR")} termos no vocabulário`,
  );
  setText("#similarity-notice", artifact.notice);
  renderSimilarityMatrix(artifact);
  renderSimilarityRanking(artifact);
  elements.similarityLoading.classList.add("hidden");
  elements.similarityError.classList.add("hidden");
  elements.similarityContent.classList.remove("hidden");
}

async function initializeSimilarity() {
  if (similarityLoaded || similarityLoading) return;
  similarityLoading = true;
  elements.similarityLoading.classList.remove("hidden");
  elements.similarityError.classList.add("hidden");
  try {
    const response = await fetch("/v1/analytics/similarity", {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    const artifact = await readJson(response);
    if (!response.ok || !artifact) throw new Error("similarity unavailable");
    renderSimilarity(artifact);
    similarityLoaded = true;
  } catch {
    elements.similarityLoading.classList.add("hidden");
    elements.similarityContent.classList.add("hidden");
    elements.similarityError.classList.remove("hidden");
  } finally {
    similarityLoading = false;
  }
}

async function classifyLyrics(event) {
  event.preventDefault();
  if (isClassifying) return;
  elements.formMessage.textContent = "";
  const lyrics = elements.lyricsInput.value;
  const model = selectedModel();

  if (!serviceReady || !model?.available) {
    elements.formMessage.textContent = "Aguarde a disponibilidade de um modelo para classificar.";
    return;
  }

  if (!lyrics.trim()) {
    elements.formMessage.textContent = "Digite ou cole uma letra antes de classificar.";
    elements.lyricsInput.focus();
    return;
  }

  if (lyrics.length > elements.lyricsInput.maxLength) {
    elements.formMessage.textContent = "A letra excede o limite de caracteres permitido.";
    return;
  }

  elements.lyricsInput.value = "";
  elements.characterCount.textContent = "0 / 50.000";
  isClassifying = true;
  updateClassificationAvailability();
  elements.classifyButton.textContent = "Classificando…";
  setResultState("loading");

  try {
    const response = await fetch("/v1/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ lyrics, model_id: model.id }),
    });
    const payload = await readJson(response);
    if (!response.ok || !payload) {
      throw new Error(errorMessage(payload, "A classificação não pôde ser concluída."));
    }
    if (!isValidClassification(payload, model)) {
      throw new Error("A API retornou um resultado incompleto ou inválido. Tente novamente.");
    }
    renderResult(payload);
  } catch (error) {
    elements.formMessage.textContent = error instanceof Error
      ? error.message
      : "A classificação não pôde ser concluída.";
    setResultState("empty");
  } finally {
    isClassifying = false;
    updateClassificationAvailability();
    elements.classifyButton.replaceChildren("Classificar ", document.createTextNode("→"));
  }
}

elements.navButtons.forEach((button) => {
  button.addEventListener("click", () => {
    showPage(button.dataset.page);
    if (button.dataset.page === "similarity") initializeSimilarity();
  });
});

elements.menuButton.addEventListener("click", () => {
  const open = elements.body.classList.toggle("menu-open");
  elements.menuButton.setAttribute("aria-expanded", String(open));
});

elements.lyricsInput.addEventListener("input", () => {
  elements.characterCount.textContent = `${elements.lyricsInput.value.length.toLocaleString("pt-BR")} / 50.000`;
  elements.formMessage.textContent = "";
});

elements.clearButton.addEventListener("click", () => {
  elements.lyricsInput.value = "";
  elements.characterCount.textContent = "0 / 50.000";
  elements.formMessage.textContent = "";
  elements.lyricsInput.focus();
});

elements.modelSelect.addEventListener("change", () => {
  const model = selectedModel();
  if (!model) return;
  elements.modelSelectDescription.textContent = model.description;
  renderModel(model);
  updateClassificationAvailability();
  setResultState("empty");
});

elements.form.addEventListener("submit", classifyLyrics);
initializeStatus();
initializeEvaluation();
