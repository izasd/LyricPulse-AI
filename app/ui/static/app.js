"use strict";

const MAX_CHARACTERS = 50000;
const MAX_FILE_BYTES = 400000;
const MAX_HISTORY_ROWS = 20;

const pageMetadata = {
  dashboard: {
    title: "Visão geral",
    subtitle: "Benchmark, modelos e classificações desta sessão",
  },
  classify: {
    title: "Classificar letra",
    subtitle: "Envie uma letra e obtenha o gênero previsto",
  },
  similarity: {
    title: "Similaridade entre gêneros",
    subtitle: "Proximidade lexical calculada no conjunto de desenvolvimento",
  },
  model: {
    title: "Sobre o modelo",
    subtitle: "Método, resultados experimentais, limitações e privacidade",
  },
  api: {
    title: "API REST & Documentação",
    subtitle: "Endpoints, exemplos e documentação OpenAPI",
  },
};

const elements = {
  body: document.body,
  menuButton: document.querySelector("#menu-button"),
  navButtons: [...document.querySelectorAll(".nav-item[data-page]")],
  gotoButtons: [...document.querySelectorAll("[data-goto]")],
  pages: [...document.querySelectorAll(".page")],
  pageTitle: document.querySelector("#page-title"),
  pageSubtitle: document.querySelector("#page-subtitle"),
  topbarClassify: document.querySelector("#topbar-classify"),
  serviceBadge: document.querySelector("#service-badge"),
  serviceLabel: document.querySelector("#service-label"),
  form: document.querySelector("#classification-form"),
  modelSelect: document.querySelector("#model-select"),
  modelOptions: document.querySelector("#model-options"),
  modelSelectDescription: document.querySelector("#model-select-description"),
  lyricsInput: document.querySelector("#lyrics-input"),
  characterCount: document.querySelector("#character-count"),
  formMessage: document.querySelector("#form-message"),
  fileStatus: document.querySelector("#file-status"),
  classifyButton: document.querySelector("#classify-button"),
  uploadButton: document.querySelector("#upload-button"),
  fileInput: document.querySelector("#file-input"),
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
  similarityGenreRanking: document.querySelector("#similarity-genre-ranking"),
  mapCenter: document.querySelector("#map-center"),
  proximityMap: document.querySelector("#proximity-map"),
  dashDistribution: document.querySelector("#dash-distribution"),
  dashModelRanking: document.querySelector("#dash-model-ranking"),
  historyEmpty: document.querySelector("#history-empty"),
  historyWrap: document.querySelector("#history-wrap"),
  historyBody: document.querySelector("#history-body"),
};

const modelsById = new Map();
const modelRadios = new Map();
const sessionHistory = [];
let defaultModelId = null;
let evaluationArtifact = null;
let similarityArtifact = null;
let similarityLoaded = false;
let similarityLoading = false;
let mapCenter = null;
let serviceReady = false;
let isClassifying = false;
let classificationCount = 0;

// Display names with accents; the API keeps the manifest names as the source of truth.
const modelPresentation = {
  logreg_tfidf: {
    label: "Regressão Logística",
    detail: "TF-IDF · probabilidades",
    description: "Modelo principal do TCC: TF-IDF de palavras e bigramas com Regressão Logística e média das probabilidades dos cinco folds.",
  },
  svm_linear_tfidf: {
    label: "SVM linear",
    detail: "TF-IDF · margens de decisão",
    description: "Baseline TF-IDF com SVM linear; combina as margens de decisão dos cinco folds, que não são probabilidades.",
  },
  cnn: {
    label: "CNN",
    detail: "embeddings aprendidos",
    description: "CNN textual com vocabulário próprio em cada fold e média das probabilidades dos cinco modelos.",
  },
  bilstm_random: {
    label: "BiLSTM",
    detail: "embeddings aprendidos",
    description: "BiLSTM com embeddings aprendidos durante o treinamento e média das probabilidades dos cinco folds.",
  },
  bilstm_glove: {
    label: "BiLSTM + GloVe",
    detail: "embeddings GloVe NILC",
    description: "BiLSTM com embeddings GloVe NILC ajustados no treinamento e média das probabilidades dos cinco folds.",
  },
  bertimbau_full: {
    label: "BERTimbau completo",
    detail: "fine-tuning · 128 subtokens",
    description: "BERTimbau com fine-tuning completo, até 128 subtokens iniciais e média das probabilidades dos cinco folds. A primeira consulta pode demorar.",
  },
};

const modelRepresentations = {
  logreg_tfidf: "TF-IDF de palavras e bigramas",
  svm_linear_tfidf: "TF-IDF de palavras e bigramas",
  cnn: "Embeddings de palavras aprendidos no treinamento",
  bilstm_random: "Embeddings de palavras aprendidos no treinamento",
  bilstm_glove: "Embeddings GloVe ajustados no treinamento",
  bertimbau_full: "Subtokens e representações contextuais do BERTimbau",
};

const genreCodes = {
  "forró": "FRÓ",
  "gospel/religioso": "GSP",
  mpb: "MPB",
  pop: "POP",
  rap: "RAP",
  rock: "RCK",
  "romântico": "ROM",
  samba: "SMB",
  sertanejo: "SRT",
};

const knownGenreClasses = new Set([
  "forro", "gospel-religioso", "mpb", "pop", "rap", "rock", "romantico", "samba", "sertanejo",
]);

function createElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function clampPercent(value) {
  return Math.max(0, Math.min(100, value));
}

function now() {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function setText(selector, value) {
  const element = document.querySelector(selector);
  if (element) element.textContent = value;
}

function normalizeGenre(genre) {
  return String(genre).normalize("NFC");
}

function genreClass(genre) {
  const slug = normalizeGenre(genre)
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  return knownGenreClasses.has(slug) ? `g-${slug}` : "g-default";
}

function displayGenre(genre) {
  const value = normalizeGenre(genre);
  if (value.toLocaleLowerCase("pt-BR") === "mpb") return "MPB";
  return value.charAt(0).toLocaleUpperCase("pt-BR") + value.slice(1);
}

function shortGenre(genre) {
  return displayGenre(normalizeGenre(genre).replace("gospel/religioso", "gospel"));
}

function genreCode(genre) {
  const value = normalizeGenre(genre);
  return genreCodes[value] || value.slice(0, 3).toLocaleUpperCase("pt-BR");
}

function formatMetric(value) {
  return Number.isFinite(value) ? value.toFixed(4).replace(".", ",") : "—";
}

function formatPercentage(value) {
  return `${(Number(value) * 100).toFixed(1).replace(".", ",")}%`;
}

function formatSimilarity(value) {
  return Number(value).toFixed(3).replace(".", ",");
}

function formatScore(score, scoreType) {
  if (scoreType === "probability") return formatPercentage(score);
  const sign = score >= 0 ? "+" : "−";
  return `${sign}${Math.abs(score).toFixed(3).replace(".", ",")}`;
}

function countWords(text) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  return words.length;
}

function modelLabelFor(modelId) {
  return modelPresentation[modelId]?.label || modelsById.get(modelId)?.name || modelId;
}

function modelLabel(model) {
  return modelPresentation[model.id]?.label || model.name;
}

function modelDescription(model) {
  return modelPresentation[model.id]?.description || model.description;
}

function modelDetail(model) {
  if (modelPresentation[model.id]) return modelPresentation[model.id].detail;
  return model.output_kind === "probability" ? "probabilidades" : "margens de decisão";
}

function friendlyVersion(version) {
  const match = /_v(\d+)$/.exec(version || "");
  return match ? `v${match[1]}` : version;
}

// Navigation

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
  if (pageName === "similarity") initializeSimilarity();
}

function setServiceStatus(kind, label) {
  elements.serviceBadge.classList.remove("checking", "error");
  if (kind) elements.serviceBadge.classList.add(kind);
  elements.serviceLabel.textContent = label;
}

// Model selection

function selectedModel() {
  return modelsById.get(elements.modelSelect.value) || null;
}

function updateClassificationAvailability() {
  const model = selectedModel();
  elements.classifyButton.disabled = isClassifying || !serviceReady || !model?.available;
  elements.modelSelect.disabled = isClassifying || !serviceReady;
  modelRadios.forEach((input, modelId) => {
    input.disabled = isClassifying || !serviceReady || !modelsById.get(modelId)?.available;
  });
}

function renderModel(model) {
  setText("#model-class-list", model.classes.map(displayGenre).join(", "));
  setText("#model-method-title", modelLabel(model));
  setText("#model-method-description", modelDescription(model));
  setText("#model-representation", modelRepresentations[model.id] || "Representação textual do modelo selecionado");
  setText(
    "#model-aggregation",
    model.output_kind === "probability"
      ? "Média das probabilidades de cinco folds"
      : "Média das margens de decisão de cinco folds",
  );
  setText("#model-version", `${friendlyVersion(model.version)} · ${model.version}`);

  const metrics = model.metrics || {};
  setText("#metric-development-f1", formatMetric(metrics.development_f1_macro_mean));
  setText("#metric-development-std", formatMetric(metrics.development_f1_macro_std));
  setText("#metric-test-f1", formatMetric(metrics.frozen_test_f1_macro));
  setText("#metric-test-accuracy", formatMetric(metrics.frozen_test_accuracy));

  const warningContainer = document.querySelector("#model-warnings");
  warningContainer.replaceChildren();
  (model.warnings || []).forEach((warning) => {
    warningContainer.appendChild(createElement("div", "explanation-item", warning));
  });
  renderEvaluation(model.id);
}

function createModelOption(model) {
  const option = createElement("label", `model-option${model.available ? "" : " unavailable"}`);
  const input = createElement("input");
  input.type = "radio";
  input.name = "model_choice";
  input.value = model.id;
  input.disabled = !model.available;
  input.addEventListener("change", () => {
    if (input.checked) selectModel(model.id);
  });

  const body = createElement("span", "model-option-body");
  body.append(
    createElement("strong", "", modelLabel(model)),
    createElement("span", "", model.available ? modelDetail(model) : "indisponível neste ambiente"),
  );
  option.append(input, body);
  if (model.recommended) option.appendChild(createElement("em", "model-badge", "recomendado"));
  modelRadios.set(model.id, input);
  return option;
}

function applyModelSelection() {
  const model = selectedModel();
  if (!model) return;
  modelRadios.forEach((input, modelId) => {
    input.checked = modelId === model.id;
  });
  elements.modelSelectDescription.textContent = modelDescription(model);
  renderModel(model);
  updateClassificationAvailability();
}

function selectModel(modelId) {
  if (!modelsById.has(modelId) || elements.modelSelect.value === modelId) return;
  elements.modelSelect.value = modelId;
  applyModelSelection();
  setResultState("empty");
}

function renderModelSelector(catalog) {
  modelsById.clear();
  modelRadios.clear();
  elements.modelSelect.replaceChildren();
  elements.modelOptions.replaceChildren();
  defaultModelId = catalog.default_model_id;
  catalog.models.forEach((model) => {
    modelsById.set(model.id, model);
    const option = createElement("option", "", `${modelLabel(model)}${model.recommended ? " · recomendado" : ""}`);
    option.value = model.id;
    option.disabled = !model.available;
    elements.modelSelect.appendChild(option);
    elements.modelOptions.appendChild(createModelOption(model));
  });
  elements.modelSelect.value = catalog.default_model_id;
  applyModelSelection();
  updateClassificationAvailability();
  renderDashboard();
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
      elements.modelSelectDescription.textContent = "Nenhum modelo está pronto para classificar.";
      return;
    }
    if (!modelsResponse.ok || !isValidCatalog(catalog)) {
      setServiceStatus("error", "Catálogo indisponível");
      elements.modelSelectDescription.textContent = "Não foi possível carregar os modelos.";
      return;
    }
    serviceReady = true;
    const available = catalog.models.filter((model) => model.available).length;
    setServiceStatus("", `API online · ${available} ${available === 1 ? "modelo" : "modelos"}`);
    renderModelSelector(catalog);
  } catch {
    serviceReady = false;
    setServiceStatus("error", "API indisponível");
    elements.modelSelectDescription.textContent = "Não foi possível conectar à API.";
  } finally {
    updateClassificationAvailability();
  }
}

// Classification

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
  entries.forEach(([genre, score]) => {
    const row = createElement("div", `score-row ${genreClass(genre)}${genre === predictedGenre ? " winner" : ""}`);
    const track = createElement("div", "score-track");
    const fill = createElement("div", "score-fill");
    // Probabilities use an absolute scale; SVM margins are rescaled for display only.
    const width = scoreType === "probability"
      ? score * 100
      : (range === 0 ? 100 : 8 + (92 * (score - minimum)) / range);
    fill.style.width = `${clampPercent(width)}%`;
    track.appendChild(fill);
    row.append(
      createElement("span", "score-label", displayGenre(genre)),
      track,
      createElement("span", "score-value", formatScore(score, scoreType)),
    );
    elements.scoreList.appendChild(row);
  });
}

function renderWarnings(warnings) {
  elements.resultWarnings.replaceChildren();
  warnings.forEach((warning) => {
    elements.resultWarnings.appendChild(createElement("div", "warning-item", warning));
  });
}

function renderResult(result, details = {}) {
  const topScore = result.scores[result.predicted_genre];
  const probability = result.score_type === "probability";
  elements.predictedGenre.textContent = displayGenre(result.predicted_genre);
  elements.predictedGenre.className = `genre-tag ${genreClass(result.predicted_genre)}`;
  elements.topScore.textContent = formatScore(Number(topScore), result.score_type);
  setText("#top-score-label", probability ? "probabilidade média estimada" : "maior margem de decisão média");
  elements.resultModel.textContent = `${modelLabelFor(result.model.id)} · ${friendlyVersion(result.model.version)}`;
  elements.resultModel.title = result.model.version;
  elements.scoreMethod.textContent = probability
    ? "probabilidades médias · 5 folds"
    : "escores de decisão médios · 5 folds";
  setText("#result-time", Number.isFinite(details.elapsed) ? `${details.elapsed.toLocaleString("pt-BR")} ms` : "—");
  setText("#result-words", Number.isFinite(details.words) ? details.words.toLocaleString("pt-BR") : "—");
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

function updateCharacterCount() {
  elements.characterCount.textContent = `${elements.lyricsInput.value.length.toLocaleString("pt-BR")} / 50.000`;
}

async function classifyLyrics(event) {
  event.preventDefault();
  if (isClassifying) return;
  elements.formMessage.textContent = "";
  elements.fileStatus.textContent = "";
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

  if (lyrics.length > MAX_CHARACTERS) {
    elements.formMessage.textContent = "A letra excede o limite de 50.000 caracteres.";
    return;
  }

  const words = countWords(lyrics);
  elements.lyricsInput.value = "";
  updateCharacterCount();
  isClassifying = true;
  updateClassificationAvailability();
  elements.classifyButton.textContent = "Classificando…";
  setResultState("loading");

  try {
    const started = now();
    const response = await fetch("/v1/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ lyrics, model_id: model.id }),
    });
    const payload = await readJson(response);
    const elapsed = Math.round(now() - started);
    if (!response.ok || !payload) {
      throw new Error(errorMessage(payload, "A classificação não pôde ser concluída."));
    }
    if (!isValidClassification(payload, model)) {
      throw new Error("A API retornou um resultado incompleto ou inválido. Tente novamente.");
    }
    renderResult(payload, { elapsed, words });
    addHistoryEntry(payload, elapsed, words);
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

// File upload: the file is read in the browser and only fills the text field.

function decodeLyricsFile(buffer) {
  const bytes = new Uint8Array(buffer);
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    // Text files saved by older Windows editors often use Windows-1252.
    return new TextDecoder("windows-1252").decode(bytes);
  }
}

async function loadLyricsFile(file) {
  if (!file) return;
  elements.formMessage.textContent = "";
  elements.fileStatus.textContent = "";
  try {
    if (!/\.txt$/i.test(file.name) && file.type && !file.type.startsWith("text/")) {
      elements.formMessage.textContent = "Selecione um arquivo de texto (.txt).";
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      elements.formMessage.textContent = "O arquivo é grande demais para uma letra (limite de 50.000 caracteres).";
      return;
    }
    const text = decodeLyricsFile(await file.arrayBuffer()).replace(/^﻿/, "");
    if (!text.trim()) {
      elements.formMessage.textContent = "O arquivo está vazio.";
      return;
    }
    if (text.length > MAX_CHARACTERS) {
      elements.formMessage.textContent = "O arquivo excede o limite de 50.000 caracteres.";
      return;
    }
    elements.lyricsInput.value = text;
    updateCharacterCount();
    elements.fileStatus.textContent = `Arquivo “${file.name}” carregado. Revise o texto antes de classificar.`;
  } catch {
    elements.formMessage.textContent = "Não foi possível ler o arquivo.";
  } finally {
    elements.fileInput.value = "";
  }
}

// Session summary: keeps only metadata, never the lyrics.

function addHistoryEntry(result, elapsed, words) {
  classificationCount += 1;
  sessionHistory.unshift({
    order: classificationCount,
    time: new Date(),
    model: modelLabelFor(result.model.id),
    genre: result.predicted_genre,
    score: result.scores[result.predicted_genre],
    scoreType: result.score_type,
    elapsed,
    words,
  });
  if (sessionHistory.length > MAX_HISTORY_ROWS) sessionHistory.pop();
  renderHistory();
}

function renderHistory() {
  const empty = sessionHistory.length === 0;
  elements.historyEmpty.classList.toggle("hidden", !empty);
  elements.historyWrap.classList.toggle("hidden", empty);
  elements.historyBody.replaceChildren();
  sessionHistory.forEach((entry) => {
    const row = createElement("tr");
    const genreCell = createElement("td");
    genreCell.appendChild(createElement("span", `genre-tag ${genreClass(entry.genre)}`, displayGenre(entry.genre)));
    const scoreCell = createElement("td");
    scoreCell.appendChild(createElement("span", "pill pill-hi", formatScore(entry.score, entry.scoreType)));
    row.append(
      createElement("td", "mono", String(entry.order)),
      createElement("td", "mono", entry.time.toLocaleTimeString("pt-BR", { hour: "2-digit", minute: "2-digit", second: "2-digit" })),
      createElement("td", "", entry.model),
      genreCell,
      scoreCell,
      createElement("td", "mono", entry.words.toLocaleString("pt-BR")),
      createElement("td", "mono", `${entry.elapsed.toLocaleString("pt-BR")} ms`),
    );
    elements.historyBody.appendChild(row);
  });
}

// Dashboard

function createBarRow({ label, meta, width, fillClass, rowClass, badge }) {
  const row = createElement("div", `bar-row${rowClass ? ` ${rowClass}` : ""}`);
  const head = createElement("div", "bar-row-head");
  const name = createElement("span", "bar-row-name", label);
  if (badge) name.appendChild(createElement("em", "model-badge", badge));
  head.append(name, createElement("span", "bar-row-meta", meta));
  const track = createElement("div", "bar-track");
  const fill = createElement("div", `bar-fill${fillClass ? ` ${fillClass}` : ""}`);
  fill.style.width = `${clampPercent(width)}%`;
  track.appendChild(fill);
  row.append(head, track);
  return row;
}

function renderGenreDistribution() {
  if (!similarityArtifact?.documents_by_genre) return;
  const entries = Object.entries(similarityArtifact.documents_by_genre)
    .map(([genre, count]) => [genre, Number(count)])
    .sort((left, right) => right[1] - left[1]);
  const total = entries.reduce((sum, [, count]) => sum + count, 0);
  const maximum = Math.max(...entries.map(([, count]) => count));
  elements.dashDistribution.replaceChildren(...entries.map(([genre, count]) => createBarRow({
    label: displayGenre(genre),
    meta: `${formatPercentage(count / total)} · ${count.toLocaleString("pt-BR")}`,
    width: (count / maximum) * 100,
    rowClass: genreClass(genre),
  })));
  setText("#dash-distribution-meta", `${total.toLocaleString("pt-BR")} letras`);
}

function renderModelRanking() {
  if (!evaluationArtifact?.models) return;
  const entries = Object.entries(evaluationArtifact.models)
    .map(([modelId, evaluation]) => [modelId, Number(evaluation.metrics.f1_macro)])
    .sort((left, right) => right[1] - left[1]);
  const maximum = Math.max(...entries.map(([, value]) => value)) || 1;
  elements.dashModelRanking.replaceChildren(...entries.map(([modelId, value]) => createBarRow({
    label: modelLabelFor(modelId),
    meta: formatMetric(value),
    width: (value / maximum) * 100,
    fillClass: modelId === defaultModelId ? "fill-brand" : "fill-accent",
    badge: modelId === defaultModelId ? "recomendado" : "",
  })));
}

function renderDashboard() {
  const development = similarityArtifact ? Number(similarityArtifact.source.documents) : null;
  const test = evaluationArtifact ? Number(evaluationArtifact.source.rows) : null;
  if (development !== null && test !== null) {
    setText("#dash-total-lyrics", (development + test).toLocaleString("pt-BR"));
    setText(
      "#dash-total-detail",
      `${development.toLocaleString("pt-BR")} desenvolvimento · ${test.toLocaleString("pt-BR")} teste`,
    );
  }
  const labels = evaluationArtifact?.labels || similarityArtifact?.genres;
  if (labels) setText("#dash-genres", String(labels.length));
  if (modelsById.size) {
    setText("#dash-models", String([...modelsById.values()].filter((model) => model.available).length));
  }
  const recommended = evaluationArtifact?.models?.[defaultModelId];
  if (recommended) {
    setText("#dash-recommended-f1", formatMetric(Number(recommended.metrics.f1_macro)));
    setText("#dash-recommended-name", `${modelLabelFor(defaultModelId)} · teste congelado`);
  }
  renderGenreDistribution();
  renderModelRanking();
}

// Experimental evaluation

function renderEvaluationMatrix(evaluation) {
  const table = createElement("table", "evaluation-table");
  table.appendChild(createElement("caption", "sr-only", "Matriz de confusão normalizada por gênero real"));

  const header = createElement("tr");
  header.appendChild(createElement("th"));
  evaluationArtifact.labels.forEach((genre) => {
    const cell = createElement("th", "", shortGenre(genre));
    cell.scope = "col";
    cell.title = displayGenre(genre);
    header.appendChild(cell);
  });
  const head = createElement("thead");
  head.appendChild(header);
  table.appendChild(head);

  const body = createElement("tbody");
  evaluation.normalized_confusion_matrix.forEach((row, rowIndex) => {
    const tableRow = createElement("tr");
    const label = createElement("th", "", displayGenre(evaluationArtifact.labels[rowIndex]));
    label.scope = "row";
    tableRow.appendChild(label);

    row.forEach((rawValue, columnIndex) => {
      const value = Number(rawValue);
      const count = evaluation.confusion_matrix[rowIndex][columnIndex];
      const diagonal = rowIndex === columnIndex;
      const alpha = 0.05 + (0.87 * Math.sqrt(value));
      const color = diagonal ? "29, 158, 117" : "127, 119, 221";
      const cell = createElement("td", "", formatPercentage(value));
      const countLabel = count === 1 ? "letra" : "letras";
      cell.style.backgroundColor = `rgba(${color}, ${alpha})`;
      if (value >= 0.45) cell.classList.add("strong");
      if (diagonal) cell.classList.add("diagonal");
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
    const item = createElement("div", "confusion-item");
    const content = createElement("div", "confusion-content");
    const track = createElement("div", "confusion-track");
    const fill = createElement("div", "confusion-fill");
    fill.style.width = `${clampPercent(confusion.rate * 100)}%`;
    track.appendChild(fill);
    content.append(
      createElement("strong", "", `${displayGenre(confusion.actual)} → ${displayGenre(confusion.predicted)}`),
      createElement("span", "", `${confusion.count} letras · ${formatPercentage(confusion.rate)} do gênero real`),
      track,
    );
    item.append(createElement("span", "pair-position", String(index + 1).padStart(2, "0")), content);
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

  setText("#evaluation-model-name", modelLabelFor(modelId));
  setText("#evaluation-notice", evaluationArtifact.notice);
  setText("#evaluation-test-rows", Number(evaluationArtifact.source.rows).toLocaleString("pt-BR"));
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
    renderDashboard();
  } catch {
    elements.evaluationLoading.classList.add("hidden");
    elements.evaluationContent.classList.add("hidden");
    elements.evaluationError.classList.remove("hidden");
  }
}

// Lexical similarity

function offDiagonalValues(artifact) {
  return artifact.matrix.flatMap((row, rowIndex) =>
    row.filter((_value, columnIndex) => rowIndex !== columnIndex).map(Number));
}

function similarityColor(strength) {
  const light = [225, 245, 238];
  const dark = [8, 80, 65];
  const mixed = light.map((channel, index) => Math.round(channel + ((dark[index] - channel) * strength)));
  return `rgb(${mixed.join(", ")})`;
}

function renderSimilarityMatrix(artifact) {
  const values = offDiagonalValues(artifact);
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const range = maximum - minimum || 1;
  const table = createElement("table", "similarity-table");
  table.appendChild(createElement("caption", "sr-only", "Similaridade do cosseno entre centroides TF-IDF por gênero"));

  const header = createElement("tr");
  header.appendChild(createElement("th"));
  artifact.genres.forEach((genre) => {
    const cell = createElement("th", "", genreCode(genre));
    cell.scope = "col";
    cell.title = displayGenre(genre);
    cell.setAttribute("abbr", displayGenre(genre));
    header.appendChild(cell);
  });
  const head = createElement("thead");
  head.appendChild(header);
  table.appendChild(head);

  const body = createElement("tbody");
  artifact.matrix.forEach((row, rowIndex) => {
    const tableRow = createElement("tr");
    const label = createElement("th", "", displayGenre(artifact.genres[rowIndex]));
    label.scope = "row";
    tableRow.appendChild(label);

    row.forEach((rawValue, columnIndex) => {
      const value = Number(rawValue);
      const diagonal = rowIndex === columnIndex;
      const cell = createElement("td", "", diagonal ? "—" : formatSimilarity(value));
      if (diagonal) {
        cell.classList.add("diagonal");
      } else {
        const strength = (value - minimum) / range;
        cell.style.backgroundColor = similarityColor(strength);
        if (strength > 0.6) cell.classList.add("strong");
      }
      cell.title = `${displayGenre(artifact.genres[rowIndex])} × ${displayGenre(artifact.genres[columnIndex])}: ${formatSimilarity(value)}`;
      cell.setAttribute("aria-label", cell.title);
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  });
  table.appendChild(body);
  elements.similarityMatrix.replaceChildren(table);
  setText("#similarity-min", formatSimilarity(minimum));
  setText("#similarity-max", formatSimilarity(maximum));
}

function neighborsOf(artifact, genre) {
  const index = artifact.genres.indexOf(genre);
  if (index < 0) return [];
  return artifact.genres
    .map((other, otherIndex) => ({ genre: other, value: Number(artifact.matrix[index][otherIndex]) }))
    .filter((_entry, otherIndex) => otherIndex !== index)
    .sort((left, right) => right.value - left.value);
}

function renderProximityMap(center) {
  const artifact = similarityArtifact;
  const neighbors = artifact ? neighborsOf(artifact, center) : [];
  if (!neighbors.length) return;
  const values = neighbors.map((entry) => entry.value);
  const minimum = Math.min(...values);
  const range = (Math.max(...values) - minimum) || 1;

  const centerNode = createElement("div", "bubble-center", shortGenre(center));
  centerNode.title = displayGenre(center);
  // Alternate slots so the nearest genres are spread around the center.
  const slots = [0, 4, 2, 6, 1, 5, 3, 7];
  const nodes = neighbors.map((neighbor, position) => {
    const strength = (neighbor.value - minimum) / range;
    const slot = neighbors.length === slots.length ? slots[position] : position;
    const angle = ((-90 + (slot * 360) / neighbors.length) * Math.PI) / 180;
    const distance = 0.66 + ((1 - strength) * 0.32);
    const size = Math.round(40 + (strength * 22));
    const node = createElement("button", `bubble-node ${genreClass(neighbor.genre)}`);
    node.type = "button";
    node.style.left = `${(50 + (Math.cos(angle) * distance * 38)).toFixed(1)}%`;
    node.style.top = `${(50 + (Math.sin(angle) * distance * 38)).toFixed(1)}%`;
    node.title = `${displayGenre(center)} × ${displayGenre(neighbor.genre)}: ${formatSimilarity(neighbor.value)}. Clique para centralizar.`;
    node.setAttribute("aria-label", node.title);
    const dot = createElement("span", "bubble-dot", formatSimilarity(neighbor.value));
    dot.style.width = `${size}px`;
    dot.style.height = `${size}px`;
    node.append(dot, createElement("span", "bubble-label", shortGenre(neighbor.genre)));
    node.addEventListener("click", () => setMapCenter(neighbor.genre));
    return node;
  });
  elements.proximityMap.replaceChildren(
    createElement("div", "map-ring outer"),
    createElement("div", "map-ring inner"),
    centerNode,
    ...nodes,
  );
  setText("#map-center-name", displayGenre(center));
}

function setMapCenter(genre) {
  if (!similarityArtifact || !similarityArtifact.genres.includes(genre)) return;
  mapCenter = genre;
  elements.mapCenter.value = genre;
  renderProximityMap(genre);
}

function renderMapCenterOptions(artifact) {
  elements.mapCenter.replaceChildren(...artifact.genres.map((genre) => {
    const option = createElement("option", "", displayGenre(genre));
    option.value = genre;
    return option;
  }));
  const preferred = artifact.genres.find((genre) => normalizeGenre(genre) === "sertanejo");
  setMapCenter(mapCenter || preferred || artifact.genres[0]);
}

function renderGenreRanking(artifact) {
  const values = offDiagonalValues(artifact).sort((left, right) => left - right);
  const lowCut = values[Math.floor(values.length / 3)];
  const highCut = values[Math.floor((2 * values.length) / 3)];
  elements.similarityGenreRanking.replaceChildren(...artifact.genres.map((genre) => {
    const column = createElement("div", "ranking-column");
    const tag = createElement("button", `genre-tag ranking-tag ${genreClass(genre)}`, displayGenre(genre));
    tag.type = "button";
    tag.title = `Centralizar o mapa em ${displayGenre(genre)}`;
    tag.addEventListener("click", () => setMapCenter(genre));
    column.appendChild(tag);
    neighborsOf(artifact, genre).slice(0, 3).forEach((neighbor, index) => {
      const level = neighbor.value >= highCut ? "pill-hi" : (neighbor.value >= lowCut ? "pill-mid" : "pill-lo");
      const row = createElement("div", "ranking-row");
      row.append(
        createElement("span", "", `${index + 1}. ${displayGenre(neighbor.genre)}`),
        createElement("span", `pill ${level}`, formatSimilarity(neighbor.value)),
      );
      column.appendChild(row);
    });
    return column;
  }));
}

function renderSimilarity(artifact) {
  similarityArtifact = artifact;
  setText("#similarity-document-count", Number(artifact.source.documents).toLocaleString("pt-BR"));
  setText("#similarity-genre-count", String(artifact.source.genres));
  setText("#similarity-representation", artifact.method.representation);
  setText(
    "#similarity-vocabulary",
    `${Number(artifact.method.vocabulary_size).toLocaleString("pt-BR")} termos no vocabulário; centroide por gênero e similaridade do cosseno.`,
  );
  renderSimilarityMatrix(artifact);
  renderMapCenterOptions(artifact);
  renderGenreRanking(artifact);
  elements.similarityLoading.classList.add("hidden");
  elements.similarityError.classList.add("hidden");
  elements.similarityContent.classList.remove("hidden");
  renderDashboard();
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

// Events

elements.navButtons.forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.page));
});

elements.gotoButtons.forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.goto));
});

elements.topbarClassify.addEventListener("click", () => {
  showPage("classify");
  elements.lyricsInput.focus();
});

elements.menuButton.addEventListener("click", () => {
  const open = elements.body.classList.toggle("menu-open");
  elements.menuButton.setAttribute("aria-expanded", String(open));
});

elements.lyricsInput.addEventListener("input", () => {
  updateCharacterCount();
  elements.formMessage.textContent = "";
});

elements.clearButton.addEventListener("click", () => {
  elements.lyricsInput.value = "";
  updateCharacterCount();
  elements.formMessage.textContent = "";
  elements.fileStatus.textContent = "";
  elements.lyricsInput.focus();
});

elements.uploadButton.addEventListener("click", () => elements.fileInput.click());

elements.fileInput.addEventListener("change", () => {
  loadLyricsFile(elements.fileInput.files?.[0]);
});

elements.modelSelect.addEventListener("change", () => {
  if (!selectedModel()) return;
  applyModelSelection();
  setResultState("empty");
});

elements.mapCenter.addEventListener("change", () => setMapCenter(elements.mapCenter.value));

elements.form.addEventListener("submit", classifyLyrics);

if (typeof window.location?.origin === "string" && window.location.origin.startsWith("http")) {
  document.querySelectorAll("[data-api-origin]").forEach((node) => {
    node.textContent = window.location.origin;
  });
}

renderHistory();
initializeStatus();
initializeEvaluation();
initializeSimilarity();
