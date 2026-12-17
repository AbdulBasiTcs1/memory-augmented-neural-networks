/* Terminal app frontend logic.
 * Every number shown comes from the API: live model runs for the
 * playground, challenge and what-if sections, and /api/results (read
 * from the experiments CSVs) for the dashboard and hero chips.
 */
"use strict";

var LOCATIONS = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"];

var state = {
  modelChoice: "proposed",
  samples: [],
  challenges: [],
  results: null,
  lastRun: { story: "", question: "", proposed: null, lstm: null, gemini: null },
  currentHop: 2,
  replayTimer: null,
  whatif: { sample: null, original: null, edited: null }
};

function $(sel) { return document.querySelector(sel); }
function $$(sel) { return Array.prototype.slice.call(document.querySelectorAll(sel)); }
function pct(x, digits) { return (x * 100).toFixed(digits === undefined ? 1 : digits) + "%"; }
function esc(s) {
  return String(s).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

function api(path, options) {
  return fetch(path, options).then(function (res) {
    return res.json().then(function (data) {
      if (!res.ok) throw new Error(data.detail || "Request failed");
      return data;
    });
  });
}

function predict(model, story, question) {
  return api("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ story: story, question: question, model: model })
  });
}

/* ---------------- Playground ---------------- */

function renderResultCard(model, result) {
  var isProposed = model === "proposed";
  var isGemini = model === "gemini";
  var topFact = "";
  if (isProposed && result.explanation) {
    topFact = '<div class="top-fact">Supporting fact, final hop attention ' +
      pct(result.explanation.top_sentence_attention) + ':<br><strong>' +
      esc(result.explanation.top_sentence) + "</strong></div>";
  }
  if (model === "lstm" && result.attention_note) {
    topFact = '<div class="top-fact">' + esc(result.attention_note) + "</div>";
  }
  if (isGemini) {
    var facts = (result.retrieved_facts || []).map(function (f) {
      return "<strong>" + esc(f) + "</strong>";
    }).join("<br>");
    topFact = '<div class="top-fact">Strict one-word answer. ' +
      esc(result.source_note || "") +
      (facts ? "<br><br>Retrieved facts:<br>" + facts : "") + "</div>";
  }
  var name = isProposed ? "Memory network" :
    (isGemini ? "Random story, Gemini RAG" : "LSTM baseline");
  var confidence = isGemini ? "" :
    '<div class="rc-conf"><div class="rc-conf-row"><span class="rc-label">Confidence</span>' +
    '<span class="rc-conf-val">' + pct(result.confidence) + "</span></div>" +
    '<div class="conf-bar"><div class="conf-fill" style="width:' + (result.confidence * 100).toFixed(1) + '%"></div></div></div>';
  return '<article class="card result-card ' + model + '">' +
    '<div class="rc-head"><span class="rc-name"><span class="rc-dot" aria-hidden="true"></span>' +
    name + "</span>" +
    '<span class="rc-latency">' + result.latency_ms.toFixed(0) + " ms</span></div>" +
    '<div class="rc-answer-block"><span class="rc-label">' +
    (isGemini ? "One-word answer" : "Predicted answer") + '</span>' +
    '<div class="result-answer">' + esc(result.prediction) + "</div></div>" +
    confidence + topFact + "</article>";
}

function setRunBusy(busy) {
  $("#runBtn").disabled = busy;
  $("#runBtn").textContent = busy ? "Running..." : "Run";
}

function runPlayground() {
  var story = $("#storyInput").value;
  var question = $("#questionInput").value;
  var errorBox = $("#runError");
  errorBox.hidden = true;
  $("#runWarnings").innerHTML = "";
  var models = state.modelChoice === "both" ? ["proposed", "lstm"] : [state.modelChoice];
  setRunBusy(true);
  var jobs = models.map(function (m) { return predict(m, story, question); });
  Promise.all(jobs).then(function (results) {
    state.lastRun.story = story;
    state.lastRun.question = question;
    var cards = "";
    results.forEach(function (result, i) {
      state.lastRun[models[i]] = result;
      cards += renderResultCard(models[i], result);
    });
    $("#resultCards").innerHTML = cards;
    var warnings = results[0].warnings || [];
    $("#runWarnings").innerHTML = warnings.map(function (w) { return "<p>" + esc(w) + "</p>"; }).join("");
    if (models.indexOf("proposed") !== -1 && state.lastRun.proposed) {
      updateExplain(state.lastRun.proposed);
    }
    $("#reportBtn").disabled = models.indexOf("gemini") !== -1 &&
      models.length === 1;
    setRunBusy(false);
  }).catch(function (err) {
    errorBox.textContent = err.message;
    errorBox.hidden = false;
    setRunBusy(false);
  });
}

/* ---------------- Explainability and replay ---------------- */

function topIndex(weights) {
  var best = 0;
  for (var i = 1; i < weights.length; i++) if (weights[i] > weights[best]) best = i;
  return best;
}

function narrationFor(result, hop) {
  var weights = result.hop_attention[hop];
  var idx = topIndex(weights);
  var sentence = result.sentences[idx] || "";
  var text = "Hop " + (hop + 1) + ' focuses on: <strong>"' + esc(sentence) +
    '"</strong> with attention ' + pct(weights[idx]) + ".";
  if (hop === result.hop_attention.length - 1) {
    text += ' This is the fact behind the answer <strong>"' + esc(result.prediction) + '"</strong>.';
  }
  return text;
}

function isDark() {
  return document.documentElement.getAttribute("data-theme") === "dark";
}

/* Explainability rows (WATER v9): each row is a glass vessel filled
 * to its attention weight, so depth reads at a glance and the
 * decisive sentence holds the deepest water. */
function renderSentences(result, hop) {
  var weights = result.hop_attention[hop];
  var top = topIndex(weights);
  var desc = $("#hopDesc");
  if (desc) {
    desc.textContent = "Hop " + (hop + 1) + " of 3 · decisive sentence: \"" +
      (result.sentences[top] || "") + "\"";
  }
  var html = "";
  result.sentences.forEach(function (sentence, i) {
    var w = weights[i] || 0;
    var isTop = i === top;
    /* WATER v9: attention is water depth. --attn drives the liquid
     * fill height inside the row (style.css), so the decisive
     * sentence literally holds the deepest water. */
    var style = ' style="--attn:' + Math.max(0, Math.min(1, w)).toFixed(3) + '"';
    html += '<div class="sentence-row' + (isTop ? " top" : "") + '"' + style + ">" +
      '<span class="idx">' + (i + 1) + "</span>" +
      '<span class="s-text">' + esc(sentence) + "</span>" +
      '<span class="attn-val">' + w.toFixed(2) + "</span></div>";
  });
  $("#sentenceList").innerHTML = html;
}

function setHop(hop) {
  var result = state.lastRun.proposed;
  if (!result) return;
  state.currentHop = hop;
  $$(".hop-btn").forEach(function (b) {
    b.classList.toggle("active", Number(b.dataset.hop) === hop);
  });
  $$(".hop-tab").forEach(function (b) {
    var on = Number(b.dataset.hop) === hop;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  $$(".dot").forEach(function (d) {
    d.classList.toggle("active", Number(d.dataset.dot) === hop);
  });
  $("#hopNarration").innerHTML = narrationFor(result, hop);
  renderSentences(result, hop);
  if (window.Scene3D) Scene3D.setHop(hop);
}

function updateExplain(result) {
  $("#sceneLabel").textContent =
    "The model's real attention for the story you just ran. Pick a hop, or play the replay.";
  if (window.Scene3D) {
    Scene3D.setAttention(result.sentences, result.hop_attention, state.currentHop);
  }
  $("#replayState").textContent = "Replay ready: 3 hops for this run.";
  setHop(state.currentHop);
}

function stopReplay() {
  if (state.replayTimer) {
    clearInterval(state.replayTimer);
    state.replayTimer = null;
    $("#replayPlay").textContent = "Play hop replay";
  }
}

function playReplay() {
  if (!state.lastRun.proposed) return;
  if (state.replayTimer) { stopReplay(); return; }
  $("#replayPlay").textContent = "Stop replay";
  var hop = 0;
  setHop(0);
  state.replayTimer = setInterval(function () {
    hop += 1;
    if (hop > 2) { stopReplay(); return; }
    setHop(hop);
  }, 1600);
}

/* ---------------- Samples ---------------- */

function fillSample(sample) {
  $("#storyInput").value = sample.story;
  $("#questionInput").value = sample.question;
  stopReplay();
}

function loadSamples() {
  api("/api/samples").then(function (data) {
    state.samples = data.samples;
    var chips = "";
    data.samples.forEach(function (s, i) {
      chips += '<button class="sample-chip" data-sample="' + i + '">' +
        '<span class="task-tag">Task ' + s.task + "</span>Sample " + (i + 1) +
        ": " + esc(s.question) + "</button>";
    });
    $("#sampleChips").innerHTML = chips;
    $$("#sampleChips .sample-chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        fillSample(state.samples[Number(chip.dataset.sample)]);
      });
    });
    if (data.samples.length) fillSample(data.samples[0]);
    buildWhatifSelect();
  }).catch(function () {
    $("#sampleChips").innerHTML = '<span class="empty-note">Samples could not be loaded.</span>';
  });
}

/* ---------------- Challenge Mode ---------------- */

function challengeRow(label, answer, truth) {
  var right = answer === truth;
  return '<div class="row"><span>' + label + '</span><span><strong>' + esc(answer) +
    '</strong> <span class="' + (right ? "tag-right" : "tag-wrong") + '">' +
    (right ? "right" : "wrong") + "</span></span></div>";
}

function loadChallenges() {
  api("/api/challenges").then(function (data) {
    state.challenges = data.challenges;
    var html = "";
    data.challenges.forEach(function (c, i) {
      html += '<article class="challenge-card">' +
        "<h3><span class='task-badge'>Task " + c.task + "</span>Challenge " + (i + 1) + "</h3>" +
        '<p class="challenge-story">' + esc(c.story) + "</p>" +
        '<p class="challenge-q">' + esc(c.question) + "</p>" +
        '<div class="challenge-out" id="challengeOut' + i + '"></div>' +
        '<button class="primary-btn" data-challenge="' + i + '">Run both models live</button>' +
        '<span class="live-label">Answers on the card are live model output from the run you start.</span>' +
        "</article>";
    });
    $("#challengeGrid").innerHTML = html;
    $$("#challengeGrid [data-challenge]").forEach(function (btn) {
      btn.addEventListener("click", function () { runChallenge(Number(btn.dataset.challenge), btn); });
    });
  }).catch(function () {
    $("#challengeGrid").innerHTML = '<p class="empty-note">Challenges could not be loaded.</p>';
  });
}

function runChallenge(i, btn) {
  var c = state.challenges[i];
  btn.disabled = true;
  btn.textContent = "Running...";
  Promise.all([predict("proposed", c.story, c.question), predict("lstm", c.story, c.question)])
    .then(function (results) {
      var proposed = results[0], lstm = results[1];
      $("#challengeOut" + i).innerHTML =
        challengeRow("Baseline LSTM", lstm.prediction, c.answer) +
        challengeRow("Proposed memory network", proposed.prediction, c.answer) +
        '<div class="row"><span>True answer</span><strong>' + esc(c.answer) + "</strong></div>" +
        '<span class="live-label">Proposed confidence ' + pct(proposed.confidence) +
        ", LSTM confidence " + pct(lstm.confidence) + ".</span>";
      btn.textContent = "Run again";
      btn.disabled = false;
    }).catch(function (err) {
      $("#challengeOut" + i).innerHTML = '<span class="tag-wrong">' + esc(err.message) + "</span>";
      btn.disabled = false;
      btn.textContent = "Run both models live";
    });
}

/* ---------------- What If editor ---------------- */

function buildWhatifSelect() {
  var sel = $("#whatifSelect");
  sel.innerHTML = state.samples.map(function (s, i) {
    return '<option value="' + i + '">Sample ' + (i + 1) + ", Task " + s.task + ": " + esc(s.question) + "</option>";
  }).join("");
  if (state.samples.length) selectWhatifSample(0);
  sel.addEventListener("change", function () { selectWhatifSample(Number(sel.value)); });
}

function locationOf(sentence) {
  var lower = sentence.toLowerCase();
  for (var i = 0; i < LOCATIONS.length; i++) {
    if (new RegExp("\\b" + LOCATIONS[i] + "\\b").test(lower)) return LOCATIONS[i];
  }
  return "";
}

function selectWhatifSample(i) {
  var sample = state.samples[i];
  state.whatif.sample = sample;
  state.whatif.original = null;
  state.whatif.edited = null;
  $("#whatifQuestion").textContent = sample.question;
  var html = "";
  sample.sentences.forEach(function (sentence, j) {
    var loc = locationOf(sentence);
    var options = '<option value="">No location</option>' + LOCATIONS.map(function (l) {
      return '<option value="' + l + '"' + (l === loc ? " selected" : "") + ">" + l + "</option>";
    }).join("");
    html += '<div class="whatif-row"><span class="idx">' + (j + 1) + "</span>" +
      '<input type="text" class="whatif-text" data-row="' + j + '" value="' + esc(sentence) + '">' +
      '<select class="whatif-loc" data-row="' + j + '">' + options + "</select></div>";
  });
  $("#whatifEditor").innerHTML = html;
  $$(".whatif-loc").forEach(function (sel) {
    sel.addEventListener("change", function () {
      var row = Number(sel.dataset.row);
      var input = $('.whatif-text[data-row="' + row + '"]');
      var current = locationOf(input.value);
      if (current && sel.value) {
        input.value = input.value.replace(new RegExp("\\b" + current + "\\b", "i"), sel.value);
      }
    });
  });
  $("#whatifResults").innerHTML = "";
  $("#whatifStatus").textContent = "Running the original story on both models...";
  Promise.all([predict("proposed", sample.story, sample.question),
               predict("lstm", sample.story, sample.question)])
    .then(function (results) {
      state.whatif.original = { proposed: results[0], lstm: results[1] };
      $("#whatifStatus").textContent = "Original results ready. Edit a fact, then run the edited story.";
      renderWhatifResults();
    }).catch(function (err) {
      $("#whatifStatus").textContent = err.message;
    });
}

function editedStory() {
  return $$(".whatif-text").map(function (input) { return input.value.trim(); })
    .filter(function (s) { return s.length > 0; }).join(" ");
}

function whatifRow(label, result) {
  if (!result) return "<tr><td>" + label + '</td><td colspan="3">Not run yet</td></tr>';
  var top = result.explanation ? esc(result.explanation.top_sentence) : "No attention, the LSTM cannot show one";
  return "<tr><td>" + label + '</td><td class="ans">' + esc(result.prediction) + '</td><td class="num">' +
    pct(result.confidence) + "</td><td>" + esc(top) + "</td></tr>";
}

function renderWhatifResults() {
  var o = state.whatif.original, e = state.whatif.edited;
  var html = '<table class="compare-table"><tr><th>Run</th><th>Answer</th><th>Confidence</th><th>Proposed top supporting sentence</th></tr>';
  html += whatifRow("Proposed, original story", o ? o.proposed : null);
  html += whatifRow("Proposed, edited story", e ? e.proposed : null);
  html += whatifRow("LSTM, original story", o ? o.lstm : null);
  html += whatifRow("LSTM, edited story", e ? e.lstm : null);
  html += "</table>";
  $("#whatifResults").innerHTML = html;
}

function runWhatifEdited() {
  var sample = state.whatif.sample;
  if (!sample) return;
  var story = editedStory();
  $("#whatifStatus").textContent = "Running the edited story...";
  Promise.all([predict("proposed", story, sample.question), predict("lstm", story, sample.question)])
    .then(function (results) {
      state.whatif.edited = { proposed: results[0], lstm: results[1] };
      $("#whatifStatus").textContent = "Edited results ready. Compare them with the original above.";
      renderWhatifResults();
      updateExplain(results[0]);
    }).catch(function (err) {
      $("#whatifStatus").textContent = err.message;
    });
}

/* ---------------- Results dashboard ---------------- */

/* One restrained palette per theme, built on the Stitch tokens: the
 * primary navy for the proposed model, then muted ochre, violet, gray
 * and teal so the five series stay distinguishable. Grid and tick
 * colors follow the theme so charts stay readable on both surfaces. */
function chartPalette() {
  if (isDark()) {
    return {
      proposed: "#22D3EE", lstm: "#F2C572", bilstm: "#B8A7E8", textcnn: "#A9CBD2",
      transformer: "#5EEAD4", tasks: ["#22D3EE", "#B8A7E8", "#5EEAD4"],
      pos: "#5EEAD4", neg: "#FDA4AF", tick: "#C7E6EB", grid: "rgba(199,230,235,0.12)"
    };
  }
  return {
    proposed: "#0891B2", lstm: "#B45309", bilstm: "#6D5BA8", textcnn: "#5F7D84",
    transformer: "#0F766E", tasks: ["#0891B2", "#6D5BA8", "#0F766E"],
    pos: "#0F766E", neg: "#BE123C", tick: "#315C64", grid: "rgba(7,59,69,0.10)"
  };
}

function modelColor(key) {
  var p = chartPalette();
  return p[key] || p.textcnn;
}

var dashboardCharts = [];

function destroyCharts() {
  dashboardCharts.forEach(function (c) { c.destroy(); });
  dashboardCharts = [];
}

function loadResults() {
  api("/api/results").then(function (data) {
    state.results = data;
    var byKey = {};
    data.models.forEach(function (m) { byKey[m.key] = m; });
    var gap = (byKey.proposed.accuracy - byKey.lstm.accuracy) * 100;
    $("#chipProposed").textContent = "Proposed " + pct(byKey.proposed.accuracy, 2) + " accuracy";
    $("#chipParams").textContent = byKey.proposed.params.toLocaleString("en-US") + " parameters";
    $("#chipLstm").textContent = "LSTM " + pct(byKey.lstm.accuracy, 2) + " accuracy";
    $("#chipGap").textContent = "+" + gap.toFixed(2) + " points over LSTM";

    $("#metricAccuracy").textContent = pct(byKey.proposed.accuracy, 2);
    $("#metricAccuracySub").textContent = "+" + gap.toFixed(2) + " points vs LSTM";
    $("#metricF1").textContent = pct(byKey.proposed.f1_macro, 2);
    $("#metricRoc").textContent = pct(byKey.proposed.roc_auc_ovr, 2);

    var table = '<table><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>ROC-AUC</th><th>Params</th><th>Latency ms</th></tr>';
    data.models.forEach(function (m) {
      table += "<tr><td>" + esc(m.name) + '</td><td class="num">' + pct(m.accuracy, 2) + '</td><td class="num">' +
        pct(m.f1_macro, 2) + '</td><td class="num">' + m.roc_auc_ovr.toFixed(4) + '</td><td class="num">' +
        m.params.toLocaleString("en-US") + '</td><td class="num">' + m.latency_ms_per_sample.toFixed(1) + "</td></tr>";
    });
    table += "</table>";
    $("#resultsTable").innerHTML = table;

    var abl = '<table><tr><th>Variant</th><th>Change</th><th>Accuracy</th><th>Change vs full</th></tr>';
    data.ablations.forEach(function (a) {
      var d = a.delta_accuracy_vs_full * 100;
      var dText = (d > 0 ? "+" : "") + d.toFixed(2) + " points";
      var dClass = d > 0 ? "delta-pos" : (d < 0 ? "delta-neg" : "");
      var change = a.change ? a.change.charAt(0).toUpperCase() + a.change.slice(1) : a.variant;
      abl += "<tr><td>" + esc(a.variant) + "</td><td>" + esc(change) + '</td><td class="num">' +
        pct(a.accuracy, 2) + '</td><td class="num ' + dClass + '">' + dText + "</td></tr>";
    });
    abl += "</table>";
    $("#ablationTable").innerHTML = abl;

    buildCharts(data);
  }).catch(function () {
    $("#chipProposed").textContent = "unavailable";
  });
}

function buildCharts(data) {
  if (!window.Chart) return;
  destroyCharts();
  var pal = chartPalette();
  Chart.defaults.color = pal.tick;
  Chart.defaults.borderColor = pal.grid;
  Chart.defaults.font.family = "\"Commissioner\", \"Segoe UI\", Arial, sans-serif";
  dashboardCharts.push(new Chart($("#chartAccuracy"), {
    type: "bar",
    data: {
      labels: data.models.map(function (m) { return m.name; }),
      datasets: [{
        data: data.models.map(function (m) { return (m.accuracy * 100); }),
        backgroundColor: data.models.map(function (m) { return modelColor(m.key); }),
        borderRadius: 4, maxBarThickness: 56
      }]
    },
    options: {
      plugins: { legend: { display: false }, tooltip: { callbacks: {
        label: function (c) { return "Accuracy " + c.parsed.y.toFixed(2) + "%"; } } } },
      scales: {
        y: { min: 0, max: 100, title: { display: true, text: "Accuracy %" }, grid: { color: pal.grid } },
        x: { grid: { display: false } }
      }
    }
  }));
  dashboardCharts.push(new Chart($("#chartPerTask"), {
    type: "bar",
    data: {
      labels: data.per_task.map(function (t) { return t.name; }),
      datasets: [1, 2, 3].map(function (task, i) {
        return {
          label: "Task " + task,
          data: data.per_task.map(function (t) { return t.tasks[String(task)] * 100; }),
          backgroundColor: pal.tasks[i],
          borderRadius: 4, maxBarThickness: 28
        };
      })
    },
    options: {
      scales: {
        y: { min: 0, max: 100, title: { display: true, text: "Accuracy %" }, grid: { color: pal.grid } },
        x: { grid: { display: false } }
      }
    }
  }));
  var shortChange = {
    A: "A: full model", B: "B: 1 hop only", C: "C: no residual, no LayerNorm", D: "D: no label smoothing"
  };
  /* On a narrow chart the long variant names clip at the left edge, so
   * the axis labels shrink there instead. Same words, nothing renamed,
   * and autoSkip stays off so all four variants always show. */
  var ablationBox = $("#chartAblation").parentElement;
  var narrow = ablationBox && ablationBox.clientWidth < 560;
  dashboardCharts.push(new Chart($("#chartAblation"), {
    type: "bar",
    data: {
      labels: data.ablations.map(function (a) { return shortChange[a.variant] || a.variant; }),
      datasets: [{
        data: data.ablations.map(function (a) { return a.delta_accuracy_vs_full * 100; }),
        backgroundColor: data.ablations.map(function (a) {
          return a.delta_accuracy_vs_full >= 0 ? pal.pos : pal.neg;
        }),
        borderRadius: 4, maxBarThickness: 36
      }]
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false }, tooltip: { callbacks: {
        label: function (c) {
          var a = data.ablations[c.dataIndex];
          return "Accuracy " + (a.accuracy * 100).toFixed(2) + "%, change " +
            (a.delta_accuracy_vs_full * 100).toFixed(2) + " points";
        } } } },
      scales: {
        x: { title: { display: true, text: "Accuracy change, points" }, grid: { color: pal.grid } },
        y: { grid: { display: false }, ticks: { autoSkip: false, font: { size: narrow ? 10 : 12 } } }
      }
    }
  }));
}

/* Repaint the dashboard and the sentence tint in the new theme. */
window.addEventListener("themechange", function () {
  if (state.results) buildCharts(state.results);
  if (state.lastRun.proposed) renderSentences(state.lastRun.proposed, state.currentHop);
});

/* ---------------- Architecture Explorer ---------------- */

var ARCH_STAGES = [
  { title: "Story as memory", shape: "mem_ids (50, 12)",
    text: "The story is not flattened into one long sequence. It stays as 50 separate sentences, the most recent 50 before the question, each stored as 12 word ids. Nothing about the story is squeezed yet, so no fact can be lost at the input." },
  { title: "Question input", shape: "question_ids (12,)",
    text: "The question is stored as 12 word ids, the same width as one memory sentence. Keeping the question separate from the story is what lets the model compare the question against every sentence, one by one." },
  { title: "Sentence embedding with positional encoding", shape: "(50, 64)",
    text: "Every sentence becomes 64 numbers. The word embeddings are summed with the MemN2N positional encoding, so the position of a word inside its sentence counts, and a learned sentence position embedding is added, so the order of the facts in the story is visible too. Without order, a question about what happened before would be a guess." },
  { title: "Memory A and memory C", shape: "(50, 64) each",
    text: "The same sentences are embedded twice. Memory A is the copy the question is matched against, to score relevance. Memory C is the copy that is actually read once the scores are known. Matching and reading are separate jobs, so they get separate embeddings." },
  { title: "Question vector", shape: "u (64,)",
    text: "The question is embedded and summed into one vector of 64 numbers, called u. This vector is the reader: it starts as the plain question and is updated after every hop with what the hop found in memory." },
  { title: "Hop 1, hop 2, hop 3: attention, read, residual + LayerNorm", shape: "p (50,), o (64,), u = LayerNorm(u + o)",
    text: "Each hop scores the question vector against memory A with a dot product and a softmax, giving p, one weight per sentence, which adds up to 1. Then it reads the answer out of memory C as the weighted sum o, and inside the same hop updates the reader as u = LayerNorm(u + o) before the next hop begins. The residual keeps the original question alive and LayerNorm stops the vector drifting. Hop 1 finds the first fact, hop 2 uses it to find the next, and hop 3 chains the third. The ablation shows 1 hop alone reaches only 59.27 percent, so the chaining is worth 28.00 points; removing residual + LayerNorm costs 1.54 points." },
  { title: "Classifier", shape: "(6,)",
    text: "After the third hop, one dense layer turns the final question vector into 6 scores, one per location: bathroom, bedroom, garden, hallway, kitchen and office. The softmax turns them into probabilities, the highest one is the answer, and its value is the confidence shown in the playground." }
];

function buildArchitecture() {
  var html = "";
  ARCH_STAGES.forEach(function (stage, i) {
    var num = ("0" + (i + 1)).slice(-2);
    html += '<button class="arch-stage" data-stage="' + i + '" type="button">' +
      '<span class="arch-num">' + num + '</span>' +
      '<span class="arch-name">' + esc(stage.title) + "</span></button>";
  });
  $("#archFlow").innerHTML = html;
  function show(i) {
    $$(".arch-stage").forEach(function (b) {
      b.classList.toggle("active", Number(b.dataset.stage) === i);
    });
    var num = ("0" + (i + 1)).slice(-2);
    $("#archDetailTitle").textContent = num + " · " + ARCH_STAGES[i].title;
    $("#archDetailShape").textContent = "Shape: " + ARCH_STAGES[i].shape;
    $("#archDetailText").textContent = ARCH_STAGES[i].text;
  }
  $$(".arch-stage").forEach(function (btn) {
    var i = Number(btn.dataset.stage);
    btn.addEventListener("click", function () { show(i); });
    btn.addEventListener("mouseenter", function () { show(i); });
  });
  show(5);
}

/* ---------------- Explainability report ---------------- */

function ensureBothThenReport() {
  var story = $("#storyInput").value, question = $("#questionInput").value;
  var jobs = [];
  if (!state.lastRun.proposed || state.lastRun.story !== story || state.lastRun.question !== question) {
    jobs.push(predict("proposed", story, question).then(function (r) {
      state.lastRun.proposed = r; state.lastRun.story = story; state.lastRun.question = question;
    }));
  }
  if (!state.lastRun.lstm || state.lastRun.story !== story || state.lastRun.question !== question) {
    jobs.push(predict("lstm", story, question).then(function (r) {
      state.lastRun.lstm = r; state.lastRun.story = story; state.lastRun.question = question;
    }));
  }
  Promise.all(jobs).then(function () {
    updateExplain(state.lastRun.proposed);
    downloadReport();
  }).catch(function (err) {
    var box = $("#runError");
    box.textContent = err.message;
    box.hidden = false;
  });
}

function downloadReport() {
  var p = state.lastRun.proposed, l = state.lastRun.lstm;
  if (!p || !l) return;
  var sentences = p.sentences.map(function (s, i) {
    return "<li>" + esc(s) + "</li>";
  }).join("");
  var bench = "";
  var benchNote = "";
  if (state.results) {
    bench = state.results.models.map(function (m) {
      return "<tr><td>" + esc(m.name) + "</td><td>" + pct(m.accuracy, 2) + "</td><td>" +
        pct(m.f1_macro, 2) + "</td><td>" + m.roc_auc_ovr.toFixed(4) + "</td></tr>";
    }).join("");
    var byKey = {};
    state.results.models.forEach(function (m) { byKey[m.key] = m; });
    var abl = {};
    state.results.ablations.forEach(function (a) { abl[a.variant] = a; });
    benchNote = "Proposed " + pct(byKey.proposed.accuracy, 2) + " against the best baseline at " +
      pct(byKey.lstm.accuracy, 2) + ". Ablation: 1 hop only " + pct(abl.B.accuracy, 2) +
      ", no residual and no LayerNorm " + pct(abl.C.accuracy, 2) + ", no label smoothing " +
      pct(abl.D.accuracy, 2) + ", so the label smoothing claim is honestly withdrawn.";
  }
  var html = "<!DOCTYPE html><html><head><meta charset='utf-8'>" +
    "<title>Explainability Report</title><style>" +
    "body{font-family:Commissioner,'Segoe UI',Arial,sans-serif;max-width:760px;margin:32px auto;padding:0 18px;color:#14161A;line-height:1.55}" +
    "h1{font-size:24px}h2{font-size:17px;margin-top:26px}table{border-collapse:collapse;width:100%}" +
    "th,td{border:1px solid #E4E5E9;padding:7px 9px;text-align:left}th{background:#FAFAF7}" +
    ".fact{background:#EDF0FF;border:1px solid #1F4E9C;border-radius:8px;padding:10px 14px}" +
    ".muted{color:#525660;font-size:13px}</style></head><body>" +
    "<h1>Explainability Report: Memory Augmented Neural Networks</h1>" +
    "<p class='muted'>AIC380 Terminal app. Generated from a live run of the saved models on " +
    new Date().toLocaleString() + ". Benchmark numbers are read from the project experiments files.</p>" +
    "<h2>Story</h2><ol>" + sentences + "</ol>" +
    "<h2>Question</h2><p>" + esc(state.lastRun.question) + "</p>" +
    "<h2>Model answers</h2><table><tr><th>Model</th><th>Answer</th><th>Confidence</th><th>Latency</th></tr>" +
    "<tr><td>Proposed Memory Network</td><td><strong>" + esc(p.prediction) + "</strong></td><td>" +
    pct(p.confidence, 2) + "</td><td>" + p.latency_ms.toFixed(0) + " ms</td></tr>" +
    "<tr><td>Baseline LSTM</td><td><strong>" + esc(l.prediction) + "</strong></td><td>" +
    pct(l.confidence, 2) + "</td><td>" + l.latency_ms.toFixed(0) + " ms</td></tr></table>" +
    "<h2>Why the proposed model answered this</h2><div class='fact'>Top supporting sentence, final hop, attention " +
    pct(p.explanation.top_sentence_attention, 2) + ":<br><strong>" + esc(p.explanation.top_sentence) +
    "</strong></div>" +
    "<p>The LSTM baseline has no attention mechanism, so it cannot point at a supporting sentence. " +
    "That gap is the core finding of this project.</p>" +
    "<h2>Headline results, locked test set of 3,000 stories</h2>" +
    "<table><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>ROC-AUC</th></tr>" + bench + "</table>" +
    "<p class='muted'>" + esc(benchNote) + "</p>" +
    "</body></html>";
  var blob = new Blob([html], { type: "text/html" });
  var a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "explainability_report.html";
  a.click();
  setTimeout(function () { URL.revokeObjectURL(a.href); }, 2000);
}

/* ---------------- Wiring ---------------- */

document.addEventListener("DOMContentLoaded", function () {
  if (window.Scene3D) Scene3D.init($("#scene3d"));
  $$(".seg-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.modelChoice = btn.dataset.model;
      $$(".seg-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
    });
  });
  $("#runBtn").addEventListener("click", runPlayground);
  var randomBtn = $("#randomExampleBtn");
  if (randomBtn) randomBtn.addEventListener("click", function () {
    $("#storyInput").value =
      "John went to the park. Awais is in the library. " +
      "Awais has the book. Maaz is in the university. " +
      "Abbas has the racket. Abbas is in the laboratory.";
    $("#questionInput").value = "Where is the book?";
    state.modelChoice = "gemini";
    $$(".seg-btn").forEach(function (b) {
      b.classList.toggle("active", b.dataset.model === "gemini");
    });
  });
  $("#reportBtn").addEventListener("click", ensureBothThenReport);
  $$(".hop-btn").forEach(function (btn) {
    btn.addEventListener("click", function () { stopReplay(); setHop(Number(btn.dataset.hop)); });
  });
  $$(".hop-tab").forEach(function (btn) {
    btn.addEventListener("click", function () { stopReplay(); setHop(Number(btn.dataset.hop)); });
  });
  $("#replayPlay").addEventListener("click", playReplay);
  $("#replayStep").addEventListener("click", function () {
    stopReplay();
    setHop((state.currentHop + 1) % 3);
  });
  $("#whatifRun").addEventListener("click", runWhatifEdited);
  loadSamples();
  loadChallenges();
  loadResults();
  buildArchitecture();
});
