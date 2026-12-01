const server = "http://127.0.0.1:8765";
let session;
let view = {status: "idle"};

async function stop(current, note = "Analysis stopped.") {
  if (!current || session !== current) return view;
  session = undefined;
  view = {status: "idle", note};
  current.request?.abort();
  if (current.worklet) {
    current.worklet.port.onmessage = null;
    current.worklet.disconnect();
  }
  current.stream?.getTracks().forEach(track => track.stop());
  await current.context?.close();
  await chrome.runtime.sendMessage({target: "worker", command: "ended"}).catch(() => {});
  return view;
}

async function predict(current, samples) {
  if (session !== current || current.request) return;
  const controller = new AbortController();
  current.request = controller;
  const timeout = setTimeout(() => controller.abort(new Error("The model took too long. Retrying on the next window.")), 12_000);
  try {
    const response = await fetch(server + "/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-MTKD4SER-Extension": "1",
        "X-Sample-Rate": String(current.context.sampleRate),
      },
      body: samples,
      signal: controller.signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The local model could not analyze this window.");
    if (session === current) view = {status: "active", result};
  } catch (error) {
    if (session === current) {
      view = {status: "active", error: error instanceof TypeError
        ? "Local server disconnected. Restart it to resume." : error.message};
    }
  } finally {
    clearTimeout(timeout);
    current.request = undefined;
  }
}

async function start(streamId) {
  if (session) return view;
  const current = {};
  session = current;
  try {
    current.stream = await navigator.mediaDevices.getUserMedia({
      audio: {mandatory: {chromeMediaSource: "tab", chromeMediaSourceId: streamId}},
      video: false,
    });
    const track = current.stream.getAudioTracks()[0];
    track.addEventListener("ended", () => stop(current, "The tab stopped sharing audio."), {once: true});
    current.context = new AudioContext();
    const source = current.context.createMediaStreamSource(current.stream);
    source.connect(current.context.destination);
    await current.context.resume();
    await current.context.audioWorklet.addModule("pcm.js");
    if (session !== current) return view;
    current.worklet = new AudioWorkletNode(current.context, "pcm-window");
    current.worklet.port.onmessage = ({data}) => predict(current, data);
    // The worklet emits silent output. The direct source connection preserves tab audio.
    source.connect(current.worklet).connect(current.context.destination);
    view = {status: "active"};
  } catch (error) {
    await stop(current);
    view = {status: "idle", error: error.message};
  }
  return view;
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
  if (message.target !== "audio" || sender.id !== chrome.runtime.id) return;
  if (message.command === "state") {
    respond(view);
    return;
  }
  const task = message.command === "start" ? start(message.streamId) : stop(session);
  task.then(respond, error => respond({status: "idle", error: error.message}));
  return true;
});
