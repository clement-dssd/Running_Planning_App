"use strict";

const conversation = document.querySelector("#conversation");
const conversationContent = document.querySelector("#conversation-content");
const chatForm = document.querySelector("#chat-form");
const messageInput = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const desktopWeek = document.querySelector("#desktop-week");
const mobileWeek = document.querySelector("#mobile-week");
const mobileWeekSummary = document.querySelector("#mobile-week-summary");
const requestTimeoutMs = 600000;

const coachIcon = `
  <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <path d="M5 16.5c1.8-.1 3.3-1 4.3-2.6l1.5-2.3 2.2 2.1c1.1 1.1 2.2 1.6 3.9 1.8 1.7.3 3.1.9 3.1 2.5 0 1.1-1 1.8-2.5 1.8H6.5c-1.5 0-2.3-.7-2.3-1.8 0-.6.3-1.2.8-1.5Z" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="m10.7 11.7 1.4-2.4 2.1 2.9 2.3.7" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`;

const bottomThresholdPx = 100;
const scrollBottomButton = document.querySelector("#scroll-bottom");
let stickToBottom = true;

function updateScrollState() {
  const distance = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight;
  stickToBottom = distance <= bottomThresholdPx;
  scrollBottomButton.hidden = stickToBottom;
}

function scrollToLatest(force = false) {
  if (force || stickToBottom) {
    conversation.scrollTop = conversation.scrollHeight;
    stickToBottom = true;
    scrollBottomButton.hidden = true;
  } else {
    updateScrollState();
  }
}

conversation.addEventListener("scroll", updateScrollState, { passive: true });
scrollBottomButton.addEventListener("click", () => {
  conversation.scrollTo({ top: conversation.scrollHeight, behavior: "smooth" });
});

function appendMessage(role, content, updateSummary = "") {
  const row = document.createElement("article");
  row.className = `message-row ${role === "user" ? "user" : "coach"}`;

  if (role !== "user") {
    const avatar = document.createElement("span");
    avatar.className = "coach-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.innerHTML = coachIcon;
    row.append(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = content;

  if (updateSummary) {
    const badge = document.createElement("div");
    badge.className = "plan-badge";
    const label = document.createElement("strong");
    label.textContent = "✓ Plan mis à jour";
    badge.append(label);
    const summary = document.createElement("span");
    summary.textContent = updateSummary;
    badge.append(summary);
    bubble.append(badge);
  }

  row.append(bubble);
  conversationContent.append(row);
  scrollToLatest(role === "user");
}

function appendNotice(message, isError = false) {
  const notice = document.createElement("p");
  notice.className = isError ? "error-message" : "loading-note";
  notice.textContent = message;
  conversationContent.append(notice);
  scrollToLatest();
  return notice;
}

function displayDate(value) {
  const date = new Date(`${value}T12:00:00`);
  return new Intl.DateTimeFormat("fr-FR", { weekday: "long", day: "numeric", month: "long" }).format(date);
}

function formaterAllure(secondsPerKm) {
  const totalSeconds = Math.round(Number(secondsPerKm));
  if (!Number.isFinite(totalSeconds) || totalSeconds < 0) {
    return "—";
  }
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  return `${minutes}:${seconds}/km`;
}

function formaterAllures(description) {
  return description
    .replace(
      /(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*s\/km/gi,
      (_match, minimum, maximum) =>
        `${formaterAllure(minimum.replace(",", "."))}–${formaterAllure(maximum.replace(",", "."))}`,
    )
    .replace(
      /(\d+(?:[.,]\d+)?)\s*s\/km/gi,
      (_match, seconds) => formaterAllure(seconds.replace(",", ".")),
    );
}

function displaySession(session) {
  const item = document.createElement("article");
  item.className = "session-item";

  const day = document.createElement("h3");
  day.className = "session-day";
  day.textContent = displayDate(session.date);
  item.append(day);

  const type = document.createElement("p");
  type.className = "session-meta";
  type.textContent = String(session.type_seance).replaceAll("_", " ");
  item.append(type);

  const details = document.createElement("p");
  details.className = "session-meta";
  const distance = `${Number(session.distance_km).toLocaleString("fr-FR")} km`;
  const duration = session.duree_minutes ? ` · ${session.duree_minutes} min` : "";
  details.textContent = `${distance}${duration}`;
  item.append(details);

  const pace = document.createElement("p");
  pace.className = "session-description";
  pace.textContent = formaterAllures(session.description);
  item.append(pace);

  return item;
}

function renderWeek(week) {
  const sessions = Array.isArray(week?.seances) ? week.seances : [];
  desktopWeek.replaceChildren();
  mobileWeek.replaceChildren();

  if (!week) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Aucun plan n'est disponible pour le moment.";
    desktopWeek.append(empty);
    mobileWeek.append(empty.cloneNode(true));
    mobileWeekSummary.textContent = "Aucun plan disponible";
    return;
  }

  const heading = document.createElement("p");
  heading.className = "week-number";
  heading.textContent = `Semaine ${week.numero}`;
  const mobileHeading = heading.cloneNode(true);
  desktopWeek.append(heading);
  mobileWeek.append(mobileHeading);

  if (sessions.length === 0) {
    const rest = document.createElement("p");
    rest.className = "muted";
    rest.textContent = "Aucune séance prévue cette semaine.";
    desktopWeek.append(rest);
    mobileWeek.append(rest.cloneNode(true));
    mobileWeekSummary.textContent = "Aucune séance prévue";
    return;
  }

  for (const session of sessions) {
    desktopWeek.append(displaySession(session));
    mobileWeek.append(displaySession(session));
  }

  const next = sessions[0];
  const nextPreview = `${displayDate(next.date)} · ${next.type_seance.replaceAll("_", " ")} · ${next.distance_km} km`;
  mobileWeekSummary.textContent = `${sessions.length} séance${sessions.length === 1 ? "" : "s"} · Prochaine : ${nextPreview}`;
}

async function fetchJson(url, options = {}) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), requestTimeoutMs);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.detail || "Une erreur est survenue.");
      error.status = response.status;
      throw error;
    }
    return data;
  } finally {
    window.clearTimeout(timeout);
  }
}

async function loadHistory() {
  conversationContent.replaceChildren();
  try {
    const history = await fetchJson("/chat/history");
    const messages = Array.isArray(history.messages) ? history.messages : [];
    if (messages.length === 0) {
      appendMessage("coach", "Bonjour ! Je suis là pour vous accompagner dans votre entraînement. Comment puis-je vous aider ?");
      return;
    }
    for (const message of messages) {
      appendMessage(message.role, message.content);
    }
  } catch (error) {
    appendNotice(errorMessage(error, "Impossible de charger l'historique pour le moment."), true);
  } finally {
    scrollToLatest();
  }
}

async function loadCurrentWeek() {
  try {
    const current = await fetchJson("/plans/current");
    renderWeek(current.semaine_courante);
  } catch (error) {
    if (error.status === 404) {
      renderWeek(null);
      return;
    }
    renderWeek(null);
    appendNotice(errorMessage(error, "Impossible de charger votre semaine d'entraînement."), true);
  }
}

function errorMessage(error, fallback) {
  if (error.name === "AbortError") {
    return "Le coach met plus de temps que prévu à répondre. Vérifiez votre connexion puis réessayez.";
  }
  if (error.status === 502 || error.status === 503 || error.status === 504) {
    return "Le coach est momentanément indisponible. Votre message n'a pas pu être traité, veuillez réessayer dans un instant.";
  }
  return error.message || fallback;
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = messageInput.value.trim();
  if (!message || sendButton.disabled) return;

  appendMessage("user", message);
  messageInput.value = "";
  messageInput.style.height = "auto";
  sendButton.disabled = true;
  sendButton.classList.add("is-loading");
  sendButton.setAttribute("aria-busy", "true");
  const statusNote = appendNotice("Votre coach prépare une réponse…");

  try {
    const response = await fetchJson("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    statusNote.remove();
    appendMessage(
      "coach",
      response.coach_message,
      response.plan_updated ? response.changes_summary : "",
    );
    if (response.plan_updated) await loadCurrentWeek();
  } catch (error) {
    statusNote.remove();
    appendNotice(errorMessage(error, "Votre message n'a pas pu être envoyé. Veuillez réessayer."), true);
  } finally {
    sendButton.disabled = false;
    sendButton.classList.remove("is-loading");
    sendButton.removeAttribute("aria-busy");
    messageInput.focus();
  }
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

messageInput.addEventListener("input", () => {
  messageInput.style.height = "auto";
  messageInput.style.height = `${Math.min(messageInput.scrollHeight, 140)}px`;
});

void Promise.all([loadHistory(), loadCurrentWeek()]);
