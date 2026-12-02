// Plays a replay track (build_track.py) through REAL tab capture in Chrome and records what the
// extension produced. See chrome-extension/EVALUATION.md.
//
//   cd chrome-extension && npm install --no-save puppeteer-core
//   node tools/replay/replay.mjs --track /tmp/replay_dev [--backend browser|server] [--chrome <path>]
//
// What it does: starts a throwaway Chrome profile with the extension, opens the track in a tab,
// triggers the toolbar action (opens the side panel), clicks Start analysis, plays the track from 0,
// waits for it to end, stops, and writes <track>/entries.json (every window, with session times and
// the offset that maps them to track time).
//
// Limits, by design of Chrome:
// - The audio plays OUT LOUD. Muted (--mute-audio) or headless Chrome captures silence.
// - A DevTools-triggered toolbar action is not a user gesture, so it doesn't grant activeTab.
//   The script passes --allowlisted-extension-id (a Chrome testing switch) instead. The real-click
//   grant is covered by the manual acceptance check in EVALUATION.md, not here.

import {createServer} from "node:http";
import {mkdtempSync, readFileSync, writeFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join, extname, resolve} from "node:path";
import {parseArgs} from "node:util";
import puppeteer from "puppeteer-core";

const {values: args} = parseArgs({options: {
  track: {type: "string"},
  backend: {type: "string", default: "browser"},
  chrome: {type: "string", default: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"},
  extension: {type: "string", default: resolve(new URL("../..", import.meta.url).pathname)},
  tail: {type: "string", default: "8"},
}});
if (!args.track) throw new Error("--track <dir from build_track.py> is required");
const trackDir = resolve(args.track);
const truth = JSON.parse(readFileSync(join(trackDir, "truth.json"), "utf8"));

// Static server for the track (127.0.0.1, random port).
const types = {".html": "text/html", ".wav": "audio/wav"};
const server = createServer((req, res) => {
  const name = req.url === "/" ? "index.html" : req.url.slice(1).split("?")[0];
  if (!["index.html", "track.wav"].includes(name)) { res.writeHead(404).end(); return; }
  res.writeHead(200, {"Content-Type": types[extname(name)]}).end(readFileSync(join(trackDir, name)));
});
await new Promise(r => server.listen(0, "127.0.0.1", r));
const pageUrl = `http://127.0.0.1:${server.address().port}/index.html`;

async function launch(extraArgs, profile) {
  // protocolTimeout: tracks run for minutes; no single DevTools call should hit the 180 s default.
  return puppeteer.launch({executablePath: args.chrome, headless: false, pipe: true, enableExtensions: true,
    protocolTimeout: 600_000,
    userDataDir: profile, args: ["--no-first-run", "--no-default-browser-check",
      "--autoplay-policy=no-user-gesture-required", ...extraArgs]});
}

const profiles = [];
const profile = () => { const p = mkdtempSync(join(tmpdir(), "mtkd-replay-")); profiles.push(p); return p; };
let browser;
try {
  // The unpacked extension id is fixed by its folder; read it once, then relaunch with the switch.
  let probe = await launch(["--headless=new"], profile());
  const id = await probe.installExtension(args.extension);
  await probe.close();

  browser = await launch([`--allowlisted-extension-id=${id}`], profile());
  await browser.installExtension(args.extension);
  const extension = (await browser.extensions()).get(id);
  const tab = (await browser.pages())[0] ?? await browser.newPage();
  await tab.goto(pageUrl);
  await tab.bringToFront();
  await tab.triggerExtensionAction(extension);
  const panel = await (await browser.waitForTarget(t => t.url().endsWith("/sidepanel.html"), {timeout: 15000})).asPage();
  const errors = [];
  panel.on("pageerror", e => errors.push(e.message));
  await panel.waitForSelector("#toggle");
  await panel.select("#backend", args.backend);
  await panel.waitForFunction(() => !document.querySelector("#toggle").disabled, {timeout: 15000});
  await panel.click("#toggle");
  // Wait until the extension itself reports an active capture (not UI wording, which may change).
  const workerState = () => panel.evaluate(() => chrome.runtime.sendMessage({target: "worker", command: "state"}));
  const deadline = Date.now() + 30000;
  let state = await workerState();
  while (state.status !== "active" && !state.error && Date.now() < deadline) {
    await new Promise(r => setTimeout(r, 500));
    state = await workerState();
  }
  if (state.status !== "active") {
    throw new Error(`capture did not start: ${state.error ?? await panel.$eval("#detail", e => e.textContent)}`);
  }
  const startView = await panel.evaluate(() => chrome.runtime.sendMessage({target: "worker", command: "state"}));
  const playAt = Date.now();
  await tab.evaluate(() => document.querySelector("#a").play());
  const offset = (playAt - startView.startedAt) / 1000;
  console.log(`capture started (${startView.model?.backend}); playing ${truth.duration.toFixed(0)} s track out loud…`);
  // Poll from Node: one long in-page wait would be a single DevTools call lasting the whole track.
  const endBy = Date.now() + (truth.duration + 60) * 1000;
  while (!(await tab.evaluate(() => document.querySelector("#a").ended))) {
    if (Date.now() > endBy) throw new Error("the track did not finish playing");
    await new Promise(r => setTimeout(r, 2000));
  }
  await new Promise(r => setTimeout(r, Number(args.tail) * 1000));  // let the last windows finish
  const view = await panel.evaluate(() => chrome.runtime.sendMessage({target: "worker", command: "state"}));
  await panel.click("#toggle");
  writeFileSync(join(trackDir, "entries.json"), JSON.stringify({
    offset, backend: view.model?.backend, model: view.model, chrome: await browser.version(),
    panelErrors: errors, entries: view.entries}, null, 1));
  console.log(`${view.entries.length} windows → ${join(trackDir, "entries.json")}; panel errors: ${errors.length}`);
} finally {
  await browser?.close();
  server.close();
  for (const p of profiles) rmSync(p, {recursive: true, force: true});
}
