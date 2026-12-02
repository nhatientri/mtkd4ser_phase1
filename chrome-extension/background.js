const offscreenUrl = chrome.runtime.getURL("offscreen.html");
const panelUrl = chrome.runtime.getURL("sidepanel.html");
let operation = Promise.resolve();

// Same colours as mtkd4ser.inference.EMOTION_COLOURS; the badge text always names the emotion too.
const BADGE = {
  anger: ["ANG", "#FF6B5B"],
  happiness: ["HAP", "#FFD166"],
  neutral: ["NEU", "#E6E8EB"],
  sadness: ["SAD", "#8AB4FF"],
};
const IDLE_BADGE = ["ON", "#0d7664"];
const UNCERTAIN_BADGE = ["?", "#8c9c92"];

// The toolbar button (or its shortcut, Alt/Option+Shift+E) opens the side panel. It is handled here
// rather than with openPanelOnActionClick: when Chrome opens the panel itself, the click does NOT
// grant activeTab, so tab capture then fails (found by the real-keystroke acceptance test, CHANGE17).
// action.onClicked carries the activeTab grant. sidePanel.open must run inside the gesture, before
// any await.
chrome.sidePanel.setPanelBehavior({openPanelOnActionClick: false})
  .catch(error => console.error("setPanelBehavior failed:", error));
chrome.action.onClicked.addListener(tab => {
  // Errors show under "Errors" on chrome://extensions and in the service worker console.
  chrome.sidePanel.open({windowId: tab.windowId})
    .catch(error => console.error("Could not open the side panel from the toolbar click:", error));
});

async function showBadge([text, color]) {
  await chrome.action.setBadgeBackgroundColor({color});
  await chrome.action.setBadgeText({text});
}

async function hasOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [offscreenUrl],
  });
  return contexts.length > 0;
}

function audioCommand(command, fields = {}) {
  return chrome.runtime.sendMessage({target: "audio", command, ...fields});
}

async function state() {
  return await hasOffscreenDocument() ? audioCommand("state") : {status: "idle"};
}

async function changeCapture(message) {
  if (message.command === "stop") {
    const result = await hasOffscreenDocument() ? await audioCommand("stop") : {status: "idle"};
    await chrome.action.setBadgeText({text: ""});
    return result;
  }

  if ((await state()).status === "active") return state();
  if (!Number.isInteger(message.tabId)) throw new Error("Open a tab with playable audio first.");
  if (!await hasOffscreenDocument()) {
    await chrome.offscreen.createDocument({
      url: "offscreen.html",
      reasons: ["USER_MEDIA"],
      justification: "Analyze the selected tab's audio while preserving playback.",
    });
  }
  let streamId;
  try {
    streamId = await chrome.tabCapture.getMediaStreamId({targetTabId: message.tabId});
  } catch (error) {
    // Capture needs the toolbar button to have been clicked on this tab (activeTab).
    throw new Error(/invoked|permission/i.test(error.message)
      ? "Click the Speech Emotion toolbar button while on this tab, then press Start."
      : error.message);
  }
  const result = await audioCommand("start", {streamId, tabId: message.tabId, backend: message.backend});
  if (result.status === "active") await showBadge(IDLE_BADGE);
  return result;
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
  if (message.target !== "worker") return;
  if (sender.url === offscreenUrl && message.command === "ended") {
    chrome.action.setBadgeText({text: ""}).then(() => respond({ok: true}));
    return true;
  }
  if (sender.url === offscreenUrl && message.command === "badge") {
    const look = message.state === "emotion" ? BADGE[message.label]
      : message.state === "uncertain" ? UNCERTAIN_BADGE : IDLE_BADGE;
    showBadge(look ?? IDLE_BADGE).then(() => respond({ok: true}));
    return true;
  }
  if (sender.url !== panelUrl) return;

  if (message.command === "state") {
    operation.then(state).then(respond, error => respond({status: "idle", error: error.message}));
    return true;
  }
  if (!["start", "stop"].includes(message.command)) return;
  const task = operation.then(() => changeCapture(message));
  operation = task.catch(() => {});
  task.then(respond, error => respond({status: "idle", error: error.message}));
  return true;
});
