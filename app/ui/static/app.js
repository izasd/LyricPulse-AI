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
};

const modelsById = new Map();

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
  elements.modelSelect.disabled = false;
  const model = selectedModel();
  if (model) {
    elements.modelSelectDescription.textContent = model.description;
    renderModel(model);
  }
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
    setServiceStatus("", "API e modelos prontos");
    if (modelsResponse.ok && catalog) renderModelSelector(catalog);
  } catch {
    setServiceStatus("error", "API indisponível");
    setText("#model-strip-name", "Não foi possível carregar o modelo");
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
      label.textContent = genre;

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
  elements.predictedGenre.textContent = result.predicted_genre;
  elements.topScore.textContent = Number(topScore).toFixed(4).replace(".", ",");
  elements.resultModel.textContent = `${result.model.name} · ${result.model.version}`;
  elements.scoreMethod.textContent = result.score_type === "probability"
    ? "probabilidades médias · 5 folds"
    : "escores de decisão médios · 5 folds";
  renderScores(result.scores, result.predicted_genre, result.score_type);
  renderWarnings(result.warnings || []);
  setResultState("content");
}

async function classifyLyrics(event) {
  event.preventDefault();
  elements.formMessage.textContent = "";
  const lyrics = elements.lyricsInput.value;
  const modelId = elements.modelSelect.value;

  if (!lyrics.trim()) {
    elements.formMessage.textContent = "Digite ou cole uma letra antes de classificar.";
    elements.lyricsInput.focus();
    return;
  }

  elements.lyricsInput.value = "";
  elements.characterCount.textContent = "0 / 50.000";
  elements.classifyButton.disabled = true;
  elements.modelSelect.disabled = true;
  elements.classifyButton.textContent = "Classificando…";
  setResultState("loading");

  try {
    const response = await fetch("/v1/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ lyrics, model_id: modelId }),
    });
    const payload = await readJson(response);
    if (!response.ok || !payload) {
      throw new Error(errorMessage(payload, "A classificação não pôde ser concluída."));
    }
    renderResult(payload);
  } catch (error) {
    elements.formMessage.textContent = error instanceof Error
      ? error.message
      : "A classificação não pôde ser concluída.";
    setResultState("empty");
  } finally {
    elements.classifyButton.disabled = false;
    elements.modelSelect.disabled = false;
    elements.classifyButton.replaceChildren("Classificar ", document.createTextNode("→"));
  }
}

elements.navButtons.forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.page));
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
  setResultState("empty");
});

elements.form.addEventListener("submit", classifyLyrics);
initializeStatus();
