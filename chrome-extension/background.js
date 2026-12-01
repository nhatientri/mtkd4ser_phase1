const offscreenUrl = chrome.runtime.getURL("offscreen.html");
let operation = Promise.resolve();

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
  const streamId = await chrome.tabCapture.getMediaStreamId({targetTabId: message.tabId});
  const result = await audioCommand("start", {streamId});
  if (result.status === "active") {
    await chrome.action.setBadgeBackgroundColor({color: "#0d7664"});
    await chrome.action.setBadgeText({text: "ON"});
  }
  return result;
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
  if (message.target !== "worker") return;
  if (sender.url === offscreenUrl && message.command === "ended") {
    chrome.action.setBadgeText({text: ""}).then(() => respond({ok: true}));
    return true;
  }
  if (sender.url !== chrome.runtime.getURL("popup.html")) return;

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
