import {LABELS, argmax} from "./smoothing.js";
import {Timeline, capitalize, insertByEnd} from "./timeline.js";
import {DEFAULT_BACKEND} from "./predictors.js";

const $ = selector => document.querySelector(selector);
const statusLabel = $("#state");
const captureSource = $("#capture-source");
const emotion = $("#emotion");
const detail = $("#detail");
const scores = $("#scores");
const button = $("#toggle");
const timelineEl = $("#timeline");
const timelineCount = $("#timeline-count");
const summaryEl = $("#summary");
const modelEl = $("#model");
const csvButton = $("#export-csv");
const srtButton = $("#export-srt");
const backendSelect = $("#backend");
const offscreenUrl = chrome.runtime.getURL("offscreen.html");
const percent = new Intl.NumberFormat(undefined, {style: "percent"});

let view = {status: "idle", entries: []};
let busy = false;
let sourceRequest = 0;

function send(command, fields = {}) {
  return chrome.runtime.sendMessage({target: "worker", command, ...fields});
}

function clock(t) {
  const m = Math.floor(t / 60);
  return `${m}:${(t - 60 * m).toFixed(0).padStart(2, "0")}`;
}

function bars(list, values, kinds = LABELS) {
  list.replaceChildren(...LABELS.map((label, i) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = capitalize(label);
    const track = document.createElement("span");
    track.className = "bar";
    track.setAttribute("role", "img");
    track.setAttribute("aria-label", `${capitalize(label)} ${percent.format(values[i])}`);
    const fill = document.createElement("i");
    fill.dataset.kind = kinds[i];
    fill.style.width = `${Math.round(values[i] * 100)}%`;
    fill.style.background = "var(--kind)";
    track.append(fill);
    const number = document.createElement("span");
    number.textContent = percent.format(values[i]);
    row.append(name, track, number);
    return row;
  }));
}

function cell(entry) {
  const item = document.createElement("i");
  item.setAttribute("role", "listitem");
  const kind = entry.state === "emotion" ? entry.label : entry.state;
  item.dataset.kind = kind;
  const raw = entry.raw ? ` · this window: ${capitalize(LABELS[argmax(entry.raw)])} ${percent.format(Math.max(...entry.raw))}` : "";
  const name = {emotion: capitalize(entry.label), uncertain: "Uncertain", "no-speech": "No speech",
    skipped: "Skipped (model still busy)"}[entry.state];
  item.title = `${clock(entry.start)}–${clock(entry.end)} · ${name}${raw}`;
  return item;
}

function renderNow() {
  const active = view.status === "active";
  const current = view.current;
  document.body.toggleAttribute("data-active", active);
  button.toggleAttribute("data-active", active);
  button.disabled = busy;
  button.textContent = active ? "Stop analysis" : "Start analysis";
  backendSelect.disabled = active || busy;  // the backend is chosen per session
  statusLabel.textContent = active ? "Listening" : "Idle";

  let text, kind;
  if (current?.state === "emotion") [text, kind] = [capitalize(current.label), current.label];
  else if (current?.state === "uncertain") [text, kind] = ["Uncertain", "uncertain"];
  else if (current?.state === "no-speech") [text, kind] = ["No speech", "no-speech"];
  else [text, kind] = [active ? "Listening…" : "Ready to analyze", ""];
  emotion.textContent = text;
  emotion.dataset.kind = kind;

  const steady = "Smoothed over the last few windows. Updates about every 2 seconds.";
  detail.textContent = view.error || (active && view.catchingUp
    ? "Model catching up: this is the last estimate, not the latest audio."
    : current?.state === "uncertain"
    ? "The model's scores are too close to call."
    : current?.state === "no-speech" ? "No clear speech in the last window."
      : current?.state === "emotion" ? steady
        : view.note || (active ? "The first estimate arrives after 6 seconds of audio."
          : "Play English or French speech in this tab, then start."));

  scores.hidden = !current?.probs;
  if (current?.probs) bars(scores, current.probs);
}

async function updateCaptureSource() {
  const request = ++sourceRequest;
  const tabId = view.tabId;
  captureSource.hidden = view.status !== "active";
  if (captureSource.hidden) {
    captureSource.textContent = "";
    return;
  }
  if (!Number.isInteger(tabId)) {
    captureSource.textContent = "Capturing tab audio";
    return;
  }
  const [tab, [activeTab]] = await Promise.all([
    chrome.tabs.get(tabId).catch(() => null),
    chrome.tabs.query({active: true, currentWindow: true}).catch(() => []),
  ]);
  if (request !== sourceRequest) return;
  const location = activeTab ? (activeTab.id === tabId ? "Current tab" : "Background tab") : "Captured tab";
  const title = tab?.title?.trim();
  captureSource.textContent = title ? `${location}: ${title}` : location;
}

function renderTimeline() {
  const entries = view.entries ?? [];
  timelineEl.replaceChildren(...entries.map(cell));
  timelineEl.scrollLeft = timelineEl.scrollWidth;
  updateTimelineMeta();
}

function updateTimelineMeta() {
  const entries = view.entries ?? [];
  const skipped = view.summary?.skippedWindows ?? 0;
  timelineCount.textContent = entries.length
    ? `${clock(entries[entries.length - 1].end)} analysed${skipped ? ` · ${skipped} skipped` : ""}` : "";
  csvButton.disabled = srtButton.disabled = entries.length === 0;
  const share = view.summary?.share;
  bars(summaryEl, LABELS.map(l => share?.[l] ?? 0));
}

function renderModel() {
  const m = view.model;
  if (!m) {
    modelEl.textContent = "";
    return;
  }
  const parts = [m.backend, m.model?.backbone, m.model?.checkpoint].filter(Boolean);
  parts.push(m.calibrated ? "calibrated" : "uncalibrated: scores are raw and it never says Uncertain");
  modelEl.textContent = `Model: ${parts.join(" · ")}`;
}

function render(next) {
  const sourceChanged = next.tabId !== view.tabId || next.status !== view.status;
  view = {...next, entries: next.entries ?? []};
  renderNow();
  renderTimeline();
  renderModel();
  if (sourceChanged) {
    captureSource.textContent = "Capturing tab audio";
    updateCaptureSource();
  }
}

function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], {type}));
  const link = Object.assign(document.createElement("a"), {href: url, download: name});
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportTimeline(kind) {
  const timeline = new Timeline(LABELS);
  view.entries.forEach(entry => timeline.add(entry));
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  if (kind === "csv") download(`speech-emotion-${stamp}.csv`, timeline.toCSV(), "text/csv");
  else download(`speech-emotion-${stamp}.srt`, timeline.toSRT(), "application/x-subrip");
}

chrome.runtime.onMessage.addListener((message, sender) => {
  if (message.target !== "panel" || sender.url !== offscreenUrl || busy) return;
  if (message.event === "status") {
    render(message.view);
  } else if (message.event === "window") {
    const entries = [...view.entries];
    const index = insertByEnd(entries, message.entry);  // same window order as the offscreen timeline
    // A skip leaves the last estimate on screen; say so instead of implying it is current.
    view = {...view, status: "active", error: undefined, current: message.current, summary: message.summary,
      entries, catchingUp: message.entry.state === "skipped"};
    renderNow();
    const atEnd = timelineEl.scrollLeft + timelineEl.clientWidth >= timelineEl.scrollWidth - 12;
    timelineEl.insertBefore(cell(message.entry), timelineEl.children[index] ?? null);
    if (atEnd) timelineEl.scrollLeft = timelineEl.scrollWidth;
    updateTimelineMeta();
  }
});

chrome.tabs.onActivated.addListener(() => {
  if (view.status === "active") updateCaptureSource();
});
chrome.tabs.onUpdated.addListener((tabId, changes) => {
  if (view.status === "active" && tabId === view.tabId &&
      (changes.title !== undefined || changes.status !== undefined)) updateCaptureSource();
});

button.addEventListener("click", async () => {
  if (busy) return;
  busy = true;
  button.disabled = true;
  backendSelect.disabled = true;
  let next = view;
  try {
    if (view.status === "active") {
      next = await send("stop");
    } else {
      button.textContent = "Starting analysis…";
      const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
      next = await send("start", {tabId: tab?.id, backend: backendSelect.value});
    }
  } catch (error) {
    next = {...view, error: error.message};
  } finally {
    busy = false;
    render(next);
  }
});

csvButton.addEventListener("click", () => exportTimeline("csv"));
srtButton.addEventListener("click", () => exportTimeline("srt"));

backendSelect.addEventListener("change", () => chrome.storage.local.set({backend: backendSelect.value}));
chrome.storage.local.get({backend: DEFAULT_BACKEND}).then(({backend}) => { backendSelect.value = backend; });

send("state").then(render, error => render({status: "idle", error: error.message}));
