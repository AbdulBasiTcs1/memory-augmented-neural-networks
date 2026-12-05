/* Project guide chat widget.
 * Sends questions to POST /api/chat, a local retrieval engine over
 * facts generated from the project benchmark files. Fully offline.
 */
"use strict";

(function () {
  var panel, messages, form, input;
  var started = false;

  var STARTERS = [
    "What is the accuracy of the proposed model?",
    "Did label smoothing help?",
    "Why do baselines fail?",
    "How does attention explain an answer?",
    "What is the dataset?"
  ];

  function addMsg(text, who) {
    var div = document.createElement("div");
    div.className = "msg " + who;
    div.textContent = text;
    messages.appendChild(div);
    messages.scrollTop = messages.scrollHeight;
    return div;
  }

  function ask(question) {
    if (!question.trim()) return;
    addMsg(question, "user");
    var thinking = addMsg("Thinking...", "bot");
    fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question })
    }).then(function (res) { return res.json(); })
      .then(function (data) { thinking.textContent = data.reply; })
      .catch(function () {
        thinking.textContent = "The guide could not answer right now. Please try again.";
      });
    messages.scrollTop = messages.scrollHeight;
  }

  document.addEventListener("DOMContentLoaded", function () {
    panel = document.getElementById("chatPanel");
    messages = document.getElementById("chatMessages");
    form = document.getElementById("chatForm");
    input = document.getElementById("chatInput");
    var chips = document.getElementById("chatChips");
    STARTERS.forEach(function (q) {
      var b = document.createElement("button");
      b.className = "chat-chip";
      b.type = "button";
      b.textContent = q;
      b.addEventListener("click", function () { ask(q); });
      chips.appendChild(b);
    });
    document.getElementById("chatToggle").addEventListener("click", function () {
      panel.hidden = !panel.hidden;
      if (!panel.hidden && !started) {
        started = true;
        addMsg("Hello. I am the project guide for this Memory Augmented Neural Networks project. " +
          "Ask me about the results, the architecture, the ablation study, the dataset, or the attention explanation.", "bot");
      }
      if (!panel.hidden) input.focus();
    });
    document.getElementById("chatClose").addEventListener("click", function () {
      panel.hidden = true;
    });
    form.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var q = input.value;
      input.value = "";
      ask(q);
    });
  });
})();
