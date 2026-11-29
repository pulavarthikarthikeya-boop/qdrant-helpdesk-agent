"use strict";

(function () {
  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  const dismissErrorBtn = document.getElementById("dismiss-error-btn");
  const welcomeCard = document.getElementById("welcome-card");
  const messagesContainer = document.getElementById("messages");
  const chatForm = document.getElementById("chat-form");
  const questionInput = document.getElementById("question-input");
  const sendBtn = document.getElementById("send-btn");
  const clearBtn = document.getElementById("clear-btn");

  let conversationId = null;
  let isSending = false;

  const STATUS_LABELS = {
    grounded: "Grounded",
    weak: "Weak / Partial Evidence",
    abstained: "Insufficient Evidence / Abstained",
  };

  function showError(message) {
    errorText.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.hidden = true;
    errorText.textContent = "";
  }

  function createBadge(text, className) {
    const span = document.createElement("span");
    span.className = "badge " + className;
    span.textContent = text;
    return span;
  }

  function appendUserMessage(text) {
    const bubble = document.createElement("article");
    bubble.className = "message message-user";

    const body = document.createElement("div");
    body.className = "message-body";
    body.textContent = text;

    bubble.appendChild(body);
    messagesContainer.appendChild(bubble);
    bubble.scrollIntoView({ behavior: "smooth", block: "end" });
  }

  function appendLoadingMessage() {
    const bubble = document.createElement("article");
    bubble.className = "message message-assistant message-loading";
    bubble.textContent = "Searching Qdrant knowledge base...";
    messagesContainer.appendChild(bubble);
    bubble.scrollIntoView({ behavior: "smooth", block: "end" });
    return bubble;
  }

  function renderCitations(sources) {
    if (!Array.isArray(sources) || sources.length === 0) {
      return null;
    }

    const details = document.createElement("details");
    details.className = "citations-details";

    const summary = document.createElement("summary");
    summary.textContent =
      "Sources (" + sources.length + (sources.length === 1 ? " note)" : " notes)");
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "citation-list";

    sources.forEach(function (src) {
      const card = document.createElement("div");
      card.className = "citation-card";

      const header = document.createElement("div");
      header.className = "citation-header";

      const title = document.createElement("span");
      title.textContent = "[" + src.citation_id + "] " + src.title;

      const score = document.createElement("span");
      score.className = "citation-score";
      score.textContent = "Score: " + Number(src.score).toFixed(3);

      header.appendChild(title);
      header.appendChild(score);

      const meta = document.createElement("div");
      meta.className = "citation-meta";
      meta.textContent = src.category + " • " + src.source;

      const snippet = document.createElement("p");
      snippet.className = "citation-snippet";
      snippet.textContent = src.snippet;

      card.appendChild(header);
      card.appendChild(meta);
      card.appendChild(snippet);
      list.appendChild(card);
    });

    details.appendChild(list);
    return details;
  }

  function appendAssistantMessage(data) {
    const bubble = document.createElement("article");
    bubble.className = "message message-assistant";

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const status = data.retrieval_status || "abstained";
    const statusLabel = STATUS_LABELS[status] || status;
    meta.appendChild(createBadge(statusLabel, "badge-" + status));

    if (data.engine) {
      const engineLabel = data.fallback_used
        ? data.engine + " (fallback)"
        : data.engine;
      meta.appendChild(createBadge("Engine: " + engineLabel, "badge-engine"));
    }

    if (data.retry && data.retry.attempted) {
      const retryNote = data.retry.rewritten_query
        ? 'Retry query: "' + data.retry.rewritten_query + '"'
        : "Query retried";
      const suffix = data.retry.improved ? " (improved)" : " (kept best)";
      meta.appendChild(createBadge(retryNote + suffix, "badge-retry"));
    }

    const body = document.createElement("div");
    body.className = "message-body";
    body.textContent = data.answer || "";

    bubble.appendChild(meta);
    bubble.appendChild(body);

    const citations = renderCitations(data.sources);
    if (citations) {
      bubble.appendChild(citations);
    }

    messagesContainer.appendChild(bubble);
    bubble.scrollIntoView({ behavior: "smooth", block: "end" });
  }

  async function refreshStatus() {
    try {
      const response = await fetch("/api/knowledge/stats");
      const data = await response.json();

      if (!response.ok) {
        statusPill.className = "status-pill status-not-ready";
        statusText.textContent = "Index status unavailable";
        return;
      }

      if (data.ready) {
        statusPill.className = "status-pill status-ready";
        statusText.textContent =
          "Ready • " + data.indexed_count + " indexed (" + data.qdrant_mode + ")";
      } else {
        statusPill.className = "status-pill status-not-ready";
        statusText.textContent = "Not ready • initializing";
      }
    } catch (_err) {
      statusPill.className = "status-pill status-not-ready";
      statusText.textContent = "Backend unreachable";
    }
  }

  async function extractErrorMessage(response) {
    try {
      const payload = await response.json();
      if (payload && payload.error && typeof payload.error.message === "string") {
        if (
          Array.isArray(payload.error.details) &&
          payload.error.details.length > 0 &&
          payload.error.details[0].message
        ) {
          return payload.error.message + " (" + payload.error.details[0].message + ")";
        }
        return payload.error.message;
      }
    } catch (_err) {
      // Ignore JSON parsing failure and return generic HTTP fallback.
    }
    return "Request failed with status " + response.status + ".";
  }

  async function sendQuestion(rawQuestion) {
    const question = rawQuestion.trim();
    if (!question || isSending) {
      return;
    }

    clearError();
    welcomeCard.hidden = true;
    appendUserMessage(question);
    questionInput.value = "";

    isSending = true;
    sendBtn.disabled = true;
    const loadingBubble = appendLoadingMessage();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question,
          conversation_id: conversationId,
        }),
      });

      if (!response.ok) {
        const message = await extractErrorMessage(response);
        loadingBubble.remove();
        showError(message);
        return;
      }

      const data = await response.json();
      if (data.conversation_id) {
        conversationId = data.conversation_id;
      }

      loadingBubble.remove();
      appendAssistantMessage(data);
    } catch (_err) {
      loadingBubble.remove();
      showError("Network error while contacting the help-desk server.");
    } finally {
      isSending = false;
      sendBtn.disabled = false;
      questionInput.focus();
    }
  }

  chatForm.addEventListener("submit", function (event) {
    event.preventDefault();
    sendQuestion(questionInput.value);
  });

  questionInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendQuestion(questionInput.value);
    }
  });

  clearBtn.addEventListener("click", function () {
    conversationId = null;
    messagesContainer.replaceChildren();
    welcomeCard.hidden = false;
    clearError();
    questionInput.focus();
  });

  dismissErrorBtn.addEventListener("click", clearError);

  document.querySelectorAll(".sample-btn").forEach(function (button) {
    button.addEventListener("click", function () {
      const sample = button.getAttribute("data-question") || "";
      sendQuestion(sample);
    });
  });

  refreshStatus();
})();
