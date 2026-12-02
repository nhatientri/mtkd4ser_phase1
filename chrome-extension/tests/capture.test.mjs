import assert from "node:assert/strict";
import test from "node:test";
import {OnnxPredictor} from "../predictors.js";

test("capture redeems the stream ID and restores playback before loading the model", async t => {
  let onMessage;
  let playbackConnected = false;
  let trackStopped = false;
  const track = Object.assign(new EventTarget(), {stop: () => { trackStopped = true; }});
  const stream = {getAudioTracks: () => [track], getTracks: () => [track]};
  const destination = {};

  function mockGlobal(name, value) {
    const original = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {configurable: true, value});
    t.after(() => {
      if (original) Object.defineProperty(globalThis, name, original);
      else delete globalThis[name];
    });
  }

  mockGlobal("chrome", {runtime: {
    id: "extension",
    onMessage: {addListener(listener) { onMessage = listener; }},
    async sendMessage() {},
  }});
  mockGlobal("navigator", {mediaDevices: {async getUserMedia({audio}) {
    assert.equal(audio.mandatory.chromeMediaSourceId, "capture-id");
    return stream;
  }}});
  mockGlobal("AudioContext", class {
    destination = destination;
    audioWorklet = {async addModule() {}};
    async resume() {}
    async close() {}
    createMediaStreamSource(input) {
      assert.equal(input, stream);
      return {connect(node) {
        if (node === destination) playbackConnected = true;
        return node;
      }};
    }
  });
  mockGlobal("AudioWorkletNode", class {
    port = {};
    connect() {}
    disconnect() {}
  });
  const load = t.mock.method(OnnxPredictor.prototype, "load", async () => {
    assert.equal(playbackConnected, true);
    return {threshold: 0};
  });
  await import("../offscreen.js");

  const send = (command, fields) => new Promise(resolve => {
    onMessage({target: "audio", command, ...fields}, {id: "extension"}, resolve);
  });
  const started = await send("start", {streamId: "capture-id", tabId: 42});
  assert.equal(started.status, "active", started.error);
  assert.equal(started.tabId, 42);
  assert.equal(load.mock.callCount(), 1);
  assert.equal((await send("state")).tabId, 42);
  const stopped = await send("stop");
  assert.equal(stopped.status, "idle");
  assert.equal(stopped.tabId, undefined);
  assert.equal(trackStopped, true);
});
