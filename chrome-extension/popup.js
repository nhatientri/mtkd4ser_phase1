const statusLabel = document.querySelector("#state");
const emotion = document.querySelector("#emotion");
const detail = document.querySelector("#detail");
const scores = document.querySelector("#scores");
const button = document.querySelector("#toggle");
const percent = new Intl.NumberFormat(undefined, {style: "percent"});
let current = {status: "idle"};
let busy = false;

function send(command, fields = {}) {
  return chrome.runtime.sendMessage({target: "worker", command, ...fields});
}

function title(word) {
  return word[0].toUpperCase() + word.slice(1);
}

function render(view) {
  current = view;
  const active = view.status === "active";
  const predicted = view.result?.emotion;
  document.body.toggleAttribute("data-active", active);
  button.toggleAttribute("data-active", active);
  button.disabled = busy;
  button.textContent = active ? "Stop analysis" : "Start analysis";
  statusLabel.textContent = active ? "Listening to tab" : "Idle";
  emotion.textContent = predicted ? title(predicted) : active
    ? (view.result ? "No speech detected" : "Listening…") : "Ready to analyze";
  detail.textContent = view.error || view.note || (predicted
    ? "Model estimate for the latest audio window."
    : active ? "Estimates update about every four seconds."
      : "Play speech in the current tab to get an estimate.");

  scores.hidden = !predicted;
  scores.replaceChildren();
  if (predicted) {
    for (const [name, value] of Object.entries(view.result.probs)) {
      const row = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = title(name);
      const meter = document.createElement("meter");
      meter.value = value;
      meter.setAttribute("aria-label", label.textContent);
      const number = document.createElement("span");
      number.textContent = percent.format(value);
      row.append(label, meter, number);
      scores.append(row);
    }
  }
}

async function refresh() {
  if (busy) return;
  const previous = current;
  try {
    const view = await send("state");
    if (busy || previous !== current) return;
    if (current.error && view.status === "idle" && !view.error) return;
    if (JSON.stringify(current) !== JSON.stringify(view) || button.disabled) render(view);
  } catch (error) {
    if (!busy && previous === current) render({status: "idle", error: error.message});
  }
}

button.addEventListener("click", async () => {
  if (busy) return;
  busy = true;
  button.disabled = true;
  try {
    if (current.status === "active") {
      current = await send("stop");
    } else {
      const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
      try {
        const response = await fetch("http://127.0.0.1:8765/health", {signal: AbortSignal.timeout(2000)});
        if (!response.ok) throw new Error();
      } catch {
        throw new Error("Start the local model server, then try again.");
      }
      current = await send("start", {tabId: tab?.id});
    }
  } catch (error) {
    current = {...current, error: error.message};
  } finally {
    busy = false;
    render(current);
  }
});

refresh();
setInterval(refresh, 1000);
