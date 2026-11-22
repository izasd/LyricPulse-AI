const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const script = fs.readFileSync(path.join(root, "app/ui/static/app.js"), "utf8");
const evaluation = JSON.parse(fs.readFileSync(path.join(root, "app/analytics/experimental_evaluation_v1.json"), "utf8"));
const similarity = JSON.parse(fs.readFileSync(path.join(root, "app/analytics/lexical_similarity_v1.json"), "utf8"));

// Minimal DOM surface for exercising asynchronous UI behavior without browser dependencies.
class Element {
  constructor() {
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.textContent = "";
    this.value = "";
    this.maxLength = 50000;
    this.disabled = false;
    const classes = new Set();
    this.classList = {
      add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      contains: (name) => classes.has(name),
      toggle: (name, force = !classes.has(name)) => {
        if (force) classes.add(name);
        else classes.delete(name);
        return force;
      },
    };
  }
  append(...children) { this.children.push(...children); }
  appendChild(child) { this.append(child); }
  replaceChildren(...children) { this.children = [...children]; }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener() {}
  focus() {}
}

function jsonResponse(body, ok = true) {
  return { ok, json: async () => body };
}

function catalog() {
  return {
    default_model_id: "logreg_tfidf",
    models: Object.keys(evaluation.models).map((id) => ({
      id, name: id, version: `${id}_v1`, description: `Description ${id}`,
      classes: evaluation.labels, members: 5, available: true,
      output_kind: id === "svm_linear_tfidf" ? "decision_score" : "probability",
      metrics: {}, warnings: [],
    })),
  };
}

async function loadUI(overrides = {}) {
  const nodes = new Map();
  const node = (selector) => {
    if (!nodes.has(selector)) nodes.set(selector, new Element());
    return nodes.get(selector);
  };
  const requests = [];
  const routes = {
    "/health": () => jsonResponse({ model_ready: true }),
    "/v1/models": () => jsonResponse(catalog()),
    "/v1/analytics/evaluation": () => jsonResponse(evaluation),
    "/v1/analytics/similarity": () => jsonResponse(similarity),
    ...overrides,
  };
  const context = vm.createContext({
    document: {
      body: new Element(), querySelector: node, querySelectorAll: () => [],
      createElement: () => new Element(), createTextNode: (text) => text,
    },
    window: { scrollTo() {} },
    TextDecoder,
    fetch: async (url, options) => {
      requests.push({ url, options });
      if (!routes[url]) throw new Error(`Unexpected request ${url}`);
      return routes[url](options);
    },
  });
  vm.runInContext(script, context);
  await new Promise(setImmediate);
  return {
    node, requests,
    run: (source) => vm.runInContext(source, context),
    submit: () => vm.runInContext("classifyLyrics({ preventDefault() {} })", context),
  };
}

function prediction(modelId = "logreg_tfidf") {
  return {
    predicted_genre: "rap",
    scores: Object.fromEntries(evaluation.labels.map((genre) => [genre, genre === "rap" ? 0.6 : 0.05])),
    score_type: "probability",
    model: { id: modelId, name: modelId, version: "v1", score_type: "probability" },
    warnings: ["Resultado experimental"],
  };
}

const displayNames = {
  logreg_tfidf: "Regressão Logística", svm_linear_tfidf: "SVM linear",
  cnn: "CNN", bilstm_random: "BiLSTM",
  bilstm_glove: "BiLSTM + GloVe", bertimbau_full: "BERTimbau completo",
};

function fakeFile(name, bytes, type = "text/plain") {
  const buffer = Uint8Array.from(bytes);
  return { name, type, size: buffer.length, arrayBuffer: async () => buffer.buffer };
}

test("each selected model updates its representation and experimental matrix", async () => {
  const ui = await loadUI();
  assert.equal(ui.node("#classify-button").disabled, false);
  const representations = {
    logreg_tfidf: /TF-IDF/, svm_linear_tfidf: /TF-IDF/,
    cnn: /Embeddings/, bilstm_random: /Embeddings/,
    bilstm_glove: /GloVe/, bertimbau_full: /BERTimbau/,
  };
  for (const [id, representation] of Object.entries(representations)) {
    ui.node("#model-select").value = id;
    ui.run("renderModel(selectedModel())");
    assert.match(ui.node("#model-representation").textContent, representation);
    assert.equal(ui.node("#evaluation-model-name").textContent, displayNames[id]);
    assert.equal(ui.node("#evaluation-content").classList.contains("hidden"), false);
    assert.equal(ui.node("#evaluation-matrix").children[0].children[2].children.length, 9);
    assert.equal(ui.node("#metric-test-f1").textContent, evaluation.models[id].metrics.f1_macro.toFixed(4).replace(".", ","));
  }
});

test("unavailable API disables classification and does not submit the text", async () => {
  const ui = await loadUI({ "/health": () => { throw new Error("offline"); } });
  ui.node("#lyrics-input").value = "texto sintetico privado";
  assert.equal(ui.node("#classify-button").disabled, true);
  assert.equal(ui.node("#model-select").disabled, true);
  await ui.submit();
  assert.match(ui.node("#form-message").textContent, /disponibilidade/);
  assert.equal(ui.requests.filter((request) => request.url === "/v1/classify").length, 0);
});

test("incomplete model catalog cannot enable classification", async () => {
  const ui = await loadUI({ "/v1/models": () => jsonResponse({ models: [{}] }) });
  assert.equal(ui.node("#service-label").textContent, "Catálogo indisponível");
  assert.equal(ui.node("#classify-button").disabled, true);
  assert.equal(ui.node("#evaluation-loading").classList.contains("hidden"), true);
});

test("submission clears the field, prevents duplicates and uses the selected model", async () => {
  let complete;
  const ui = await loadUI({ "/v1/classify": () => new Promise((resolve) => { complete = resolve; }) });
  ui.node("#lyrics-input").value = "texto sintetico privado";
  const pending = ui.submit();
  assert.equal(ui.node("#lyrics-input").value, "");
  assert.equal(ui.node("#classify-button").disabled, true);
  assert.equal(ui.node("#model-select").disabled, true);
  await ui.submit();
  const sent = ui.requests.filter((request) => request.url === "/v1/classify");
  assert.equal(sent.length, 1);
  assert.deepEqual(JSON.parse(sent[0].options.body), { lyrics: "texto sintetico privado", model_id: "logreg_tfidf" });
  complete(jsonResponse(prediction()));
  await pending;
  assert.equal(ui.node("#predicted-genre").textContent, "Rap");
  assert.equal(ui.node("#score-list").children.length, 9);
  const labels = ui.node("#score-list").children.map((row) => row.children[0].textContent);
  assert.ok(labels.includes("MPB"));
  assert.ok(!labels.includes("mpb"));
  assert.equal(ui.node("#classify-button").disabled, false);
});

for (const [name, change] of Object.entries({
  missing_scores: (body) => { delete body.scores; },
  missing_class: (body) => { delete body.scores.samba; },
  wrong_model: (body) => { body.model.id = "cnn"; },
  wrong_score_type: (body) => { body.score_type = "decision_score"; },
  invalid_probability: (body) => { body.scores.rap = 2; },
  nonnumeric_score: (body) => { body.scores.rap = "0.6"; },
  missing_warnings: (body) => { delete body.warnings; },
})) {
  test(`invalid classification is not displayed: ${name}`, async () => {
    const body = prediction();
    change(body);
    const ui = await loadUI({ "/v1/classify": () => jsonResponse(body) });
    ui.node("#lyrics-input").value = "texto sintetico privado";
    await ui.submit();
    assert.match(ui.node("#form-message").textContent, /incompleto ou inválido/);
    assert.equal(ui.node("#result-content").classList.contains("hidden"), true);
    assert.equal(ui.node("#score-list").children.length, 0);
    assert.equal(ui.node("#lyrics-input").value, "");
    assert.equal(ui.node("#classify-button").disabled, false);
  });
}

test("SVM decision scores retain negative margins without probability validation", async () => {
  const body = prediction("svm_linear_tfidf");
  body.score_type = body.model.score_type = "decision_score";
  body.scores = Object.fromEntries(evaluation.labels.map((genre) => [genre, genre === "rap" ? 0.4 : -0.7]));
  const ui = await loadUI({ "/v1/classify": () => jsonResponse(body) });
  ui.node("#model-select").value = "svm_linear_tfidf";
  ui.node("#lyrics-input").value = "texto sintetico";
  await ui.submit();
  assert.equal(ui.node("#form-message").textContent, "");
  assert.match(ui.node("#score-method").textContent, /escores de decisão/);
  const values = ui.node("#score-list").children.map((row) => row.children[2].textContent);
  assert.equal(values[0], "+0,400");
  assert.ok(values.slice(1).every((value) => value === "−0,700"));
});

test("radio options and the model select stay in sync", async () => {
  const ui = await loadUI();
  assert.equal(ui.node("#model-options").children.length, 6);
  assert.equal(ui.run("modelRadios.get('logreg_tfidf').checked"), true);
  ui.run("selectModel('bertimbau_full')");
  assert.equal(ui.node("#model-select").value, "bertimbau_full");
  assert.equal(ui.run("modelRadios.get('bertimbau_full').checked"), true);
  assert.equal(ui.run("modelRadios.get('logreg_tfidf').checked"), false);
  assert.equal(ui.node("#model-method-title").textContent, "BERTimbau completo");
  assert.equal(ui.node("#model-version").textContent, "v1 · bertimbau_full_v1");
});

test("dashboard shows the benchmark totals and the descriptive model ranking", async () => {
  const ui = await loadUI();
  assert.equal(ui.node("#dash-total-lyrics").textContent, "5.372");
  assert.equal(ui.node("#dash-total-detail").textContent, "4.273 desenvolvimento · 1.099 teste");
  assert.equal(ui.node("#dash-genres").textContent, "9");
  assert.equal(ui.node("#dash-models").textContent, "6");
  assert.equal(ui.node("#dash-recommended-f1").textContent, "0,2856");
  assert.equal(ui.node("#dash-distribution").children.length, 9);
  const ranking = ui.node("#dash-model-ranking").children;
  assert.equal(ranking.length, 6);
  assert.equal(ranking[0].children[0].children[0].textContent, "Regressão Logística");
});

test("session summary keeps metadata but never the submitted lyrics", async () => {
  const ui = await loadUI({ "/v1/classify": () => jsonResponse(prediction()) });
  assert.equal(ui.node("#history-wrap").classList.contains("hidden"), true);
  ui.node("#lyrics-input").value = "texto sintetico privado da sessao";
  await ui.submit();
  assert.equal(ui.node("#history-empty").classList.contains("hidden"), true);
  assert.equal(ui.node("#history-wrap").classList.contains("hidden"), false);
  const rows = ui.node("#history-body").children;
  assert.equal(rows.length, 1);
  const texts = JSON.stringify(rows[0].children.map((cell) => [cell.textContent, ...cell.children.map((child) => child.textContent)]));
  assert.ok(!texts.includes("privado"));
  assert.match(texts, /Rap/);
  assert.equal(ui.node("#result-words").textContent, "5");
});

test("loading a text file fills the field without sending it", async () => {
  const ui = await loadUI();
  const utf8 = [...new TextEncoder().encode("Canção sintética\nsegunda linha")];
  await ui.run("loadLyricsFile")(fakeFile("letra.txt", utf8));
  assert.equal(ui.node("#lyrics-input").value, "Canção sintética\nsegunda linha");
  assert.match(ui.node("#file-status").textContent, /letra\.txt/);
  assert.equal(ui.node("#character-count").textContent, "30 / 50.000");

  await ui.run("loadLyricsFile")(fakeFile("windows.txt", [0x43, 0x61, 0x6e, 0xe7, 0xe3, 0x6f]));
  assert.equal(ui.node("#lyrics-input").value, "Canção");
  assert.equal(ui.requests.filter((request) => request.url === "/v1/classify").length, 0);
});

test("invalid files are rejected and leave the field unchanged", async () => {
  const ui = await loadUI();
  ui.node("#lyrics-input").value = "texto anterior";
  for (const file of [
    fakeFile("imagem.png", [1, 2, 3], "image/png"),
    fakeFile("vazio.txt", [32, 10]),
    fakeFile("grande.txt", new Array(400001).fill(97)),
    fakeFile("longo.txt", new Array(50001).fill(97)),
  ]) {
    ui.node("#form-message").textContent = "";
    await ui.run("loadLyricsFile")(file);
    assert.ok(ui.node("#form-message").textContent, file.name);
    assert.equal(ui.node("#lyrics-input").value, "texto anterior");
  }
});

test("proximity map and per-genre ranking follow the selected center", async () => {
  const ui = await loadUI();
  assert.equal(ui.node("#map-center-name").textContent, "Sertanejo");
  const map = ui.node("#proximity-map").children;
  assert.equal(map.length, 11);
  const nodes = map.slice(3);
  assert.ok(nodes.every((node) => node.children[1].textContent !== "Sertanejo"));
  ui.run("setMapCenter('rock')");
  assert.equal(ui.node("#map-center-name").textContent, "Rock");
  assert.equal(ui.node("#map-center").value, "rock");
  const ranking = ui.node("#similarity-genre-ranking").children;
  assert.equal(ranking.length, 9);
  assert.ok(ranking.every((column) => column.children.length === 4));
  const mpb = ranking[similarity.genres.indexOf("mpb")];
  assert.match(mpb.children[1].children[0].textContent, /^1\. Rock$/);
});

test("network failure leaves no text or partial result and allows retry", async () => {
  const ui = await loadUI({ "/v1/classify": () => { throw new Error("offline"); } });
  ui.node("#lyrics-input").value = "texto sintetico privado";
  await ui.submit();
  assert.equal(ui.node("#lyrics-input").value, "");
  assert.equal(ui.node("#result-content").classList.contains("hidden"), true);
  assert.equal(ui.node("#classify-button").disabled, false);
});

test("blank or oversized inputs are rejected before any API request", async () => {
  const ui = await loadUI();
  for (const text of ["   ", "a".repeat(50001)]) {
    ui.node("#lyrics-input").value = text;
    await ui.submit();
    assert.ok(ui.node("#form-message").textContent);
  }
  assert.equal(ui.requests.filter((request) => request.url === "/v1/classify").length, 0);
});

test("lexical similarity remains available when the models cannot load", async () => {
  const ui = await loadUI({ "/health": () => jsonResponse({ model_ready: false }, false) });
  await ui.run("initializeSimilarity()");
  assert.equal(ui.node("#similarity-content").classList.contains("hidden"), false);
  assert.equal(ui.node("#similarity-matrix").children[0].children[2].children.length, 9);
});
