// Offscreen document: owns tab capture and the analysis pipeline.
// window (native rate) → resample to 16 kHz → speech gate → predictor → calibrated softmax
// → smoothing/abstain → timeline → push to the side panel and the toolbar badge.
// Audio stays in memory; only per-window results are kept, until the session ends.

import {resample, MODEL_RATE} from "./resample.js";
import {speechGate} from "./vad.js";
import {Smoother, softmax, LABELS} from "./smoothing.js";
import {Timeline} from "./timeline.js";
import {ServerPredictor, OnnxPredictor, BusyError, DEFAULT_BACKEND} from "./predictors.js";

const REQUEST_TIMEOUT_MS = 12_000;
let session;
let view = {status: "idle"};
// The in-browser model is loaded once (~0.3–0.6 s) and reused by later sessions.
let browserModel;

async function loadPredictor(backend) {
  if (backend === "server") {
    const predictor = new ServerPredictor();
    return {predictor, model: await predictor.load()};
  }
  browserModel ??= (async () => {
    const predictor = new OnnxPredictor();
    return {predictor, model: await predictor.load()};
  })().catch(error => {
    browserModel = undefined;  // allow a retry after the user exports the model
    throw error;
  });
  return browserModel;
}

function broadcast(message) {
  chrome.runtime.sendMessage({target: "panel", ...message}).catch(() => {});  // panel may be closed
}

function setView(next) {
  view = next;
  broadcast({event: "status", view: snapshot()});
}

function snapshot() {
  const timeline = session?.timeline;
  return {
    ...view,
    tabId: session?.tabId,
    model: session?.model ?? view.model,
    entries: timeline?.entries ?? view.entries ?? [],
    summary: timeline?.summary() ?? view.summary,
  };
}

function badge(display) {
  chrome.runtime.sendMessage({target: "worker", command: "badge", state: display.state, label: display.label})
    .catch(() => {});
}

async function stop(current, note = "Analysis stopped.") {
  if (!current || session !== current) return snapshot();
  const finished = snapshot();
  session = undefined;
  current.request?.abort();
  if (current.worklet) {
    current.worklet.port.onmessage = null;
    current.worklet.disconnect();
  }
  current.stream?.getTracks().forEach(track => track.stop());
  // Keep the finished session's history so it can still be exported until the next start.
  setView({status: "idle", note, model: finished.model, entries: finished.entries, summary: finished.summary,
    current: finished.current});
  await Promise.all([
    current.context?.close(),
    chrome.runtime.sendMessage({target: "worker", command: "ended"}).catch(() => {}),
  ]);
  return snapshot();
}

function record(current, entry, display) {
  current.timeline.add(entry);
  view = {...view, status: "active", error: undefined, current: display};
  broadcast({event: "window", entry, current: display, summary: current.timeline.summary()});
  badge(display);
}

async function analyse(current, {samples, endFrame, rate}) {
  if (session !== current) return;
  const start = (endFrame - samples.length) / rate;
  const end = endFrame / rate;
  // While a request is running, skip every new window (speech or not), so results are always
  // recorded in time order and a stale result never lands after newer no-speech windows. Skips are
  // recorded (state "skipped") so they show in the timeline, the CSV and evaluations; they don't
  // touch the smoother or the subtitles.
  if (current.request) {
    const entry = current.timeline.add({start, end, state: "skipped", label: null, raw: null, smoothed: null});
    broadcast({event: "window", entry, current: view.current, summary: current.timeline.summary()});
    return;
  }
  const audio = resample(samples, rate, MODEL_RATE);
  const gate = speechGate(audio, MODEL_RATE);
  if (!gate.speech) {
    const display = current.smoother.update(null);
    record(current, {start, end, state: "no-speech", label: null, raw: null, smoothed: null}, display);
    return;
  }
  const controller = new AbortController();
  current.request = controller;
  const timeout = setTimeout(() => controller.abort(new Error("The model took too long. Retrying on the next window.")),
    REQUEST_TIMEOUT_MS);
  try {
    // Only the span with speech goes to the model, never the silence around it.
    const scores = await current.predictor.predict(audio.subarray(gate.start, gate.end), controller.signal);
    if (session !== current) return;
    const raw = scores ? softmax(scores, current.model.temperature) : null;
    const display = current.smoother.update(raw);
    record(current, {start, end, state: display.state, label: display.label, raw,
      smoothed: display.probs ? [...display.probs] : null}, display);
  } catch (error) {
    if (session === current && !(error instanceof BusyError)) {
      setView({...view, status: "active", error: error.message});
    }
  } finally {
    clearTimeout(timeout);
    current.request = undefined;
  }
}

async function start({streamId, tabId, backend = DEFAULT_BACKEND}) {
  if (session) return snapshot();
  const current = {tabId, timeline: new Timeline(LABELS)};
  session = current;
  try {
    // Chrome's single-use stream ID expires quickly. Restore playback before loading the model.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {mandatory: {chromeMediaSource: "tab", chromeMediaSourceId: streamId}},
      video: false,
    });
    if (session !== current) {
      stream.getTracks().forEach(track => track.stop());
      return snapshot();
    }
    current.stream = stream;
    const track = stream.getAudioTracks()[0];
    track.addEventListener("ended", () => stop(current, "The tab stopped sharing audio.").catch(() => {}), {once: true});
    // Native rate: tab playback goes through this context, so it must not be downsampled.
    current.context = new AudioContext();
    const source = current.context.createMediaStreamSource(stream);
    source.connect(current.context.destination);
    await current.context.resume();
    if (session !== current) return snapshot();
    const {predictor, model} = await loadPredictor(backend);
    if (session !== current) return snapshot();
    Object.assign(current, {predictor, model, smoother: new Smoother({threshold: model.threshold})});
    await current.context.audioWorklet.addModule("pcm.js");
    if (session !== current) return snapshot();
    current.worklet = new AudioWorkletNode(current.context, "pcm-window");
    current.worklet.port.onmessage = ({data}) => analyse(current, data);
    // The worklet emits silent output. The direct source connection preserves tab audio.
    source.connect(current.worklet).connect(current.context.destination);
    setView({status: "active", startedAt: Date.now()});
  } catch (error) {
    if (session !== current) return snapshot();
    await stop(current);
    setView({status: "idle", error: error.message});
  }
  return snapshot();
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
  if (message.target !== "audio" || sender.id !== chrome.runtime.id) return;
  if (message.command === "state") {
    respond(snapshot());
    return;
  }
  const task = message.command === "start" ? start(message) : stop(session);
  task.then(respond, error => respond({status: "idle", error: error.message}));
  return true;
});
