// Acceptance check (EVALUATION.md §1) with a REAL user gesture, no Chrome testing switches.
// macOS only. The extension's action shortcut (Alt/Option+Shift+E, manifest "commands") is sent as an
// OS-level keystroke via System Events, which Chrome treats exactly like the user pressing it: it
// grants activeTab the same way a toolbar click does. Needs Accessibility permission for the app that
// runs this script. Audio plays out loud.
//
//   cd chrome-extension && node tools/replay/acceptance.mjs --track /tmp/replay_dev
//
// Safety: before every keystroke the script makes the test Chrome frontmost (by process id) and
// refuses to send the key if any other app is in front.

import {createServer} from "node:http";
import {execFileSync} from "node:child_process";
import {mkdtempSync, readFileSync, readdirSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join, resolve} from "node:path";
import {parseArgs} from "node:util";
import puppeteer from "puppeteer-core";

const {values: args} = parseArgs({options: {
  track: {type: "string"},
  chrome: {type: "string", default: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"},
  extension: {type: "string", default: resolve(new URL("../..", import.meta.url).pathname)},
}});
if (!args.track) throw new Error("--track <dir from build_track.py> is required");
const trackDir = resolve(args.track);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const results = [];
const check = (step, ok, detail) => { results.push({step, ok, detail}); console.log(`${ok ? "PASS" : "FAIL"}  ${step}: ${detail}`); };

const server = createServer((req, res) => {
  const name = req.url.split("?")[0] === "/" ? "index.html" : req.url.slice(1).split("?")[0];
  if (!["index.html", "track.wav"].includes(name)) { res.writeHead(404).end(); return; }
  res.writeHead(200, {"Content-Type": name.endsWith(".wav") ? "audio/wav" : "text/html"})
    .end(readFileSync(join(trackDir, name)));
});
await new Promise(r => server.listen(0, "127.0.0.1", r));
// "localhost", not 127.0.0.1: the extension has host permission for 127.0.0.1 (its server), which would
// let it see the page URL without activeTab and make check 1 meaningless.
const pageUrl = `http://localhost:${server.address().port}/index.html`;

function osa(script) {
  return execFileSync("osascript", ["-e", script], {encoding: "utf8"}).trim();
}

function pressShortcut(pid) {
  osa(`tell application "System Events" to set frontmost of (first process whose unix id is ${pid}) to true`);
  execFileSync("sleep", ["0.6"]);
  const front = osa('tell application "System Events" to get unix id of first process whose frontmost is true');
  if (Number(front) !== pid) throw new Error(`refusing to type: frontmost app is pid ${front}, not the test Chrome (${pid})`);
  osa('tell application "System Events" to keystroke "e" using {option down, shift down}');
}

const profile = mkdtempSync(join(tmpdir(), "mtkd-accept-"));
const downloads = mkdtempSync(join(tmpdir(), "mtkd-accept-dl-"));
let browser;
try {
  browser = await puppeteer.launch({executablePath: args.chrome, headless: false, pipe: true, enableExtensions: true,
    userDataDir: profile, protocolTimeout: 600_000, defaultViewport: null,
    args: ["--no-first-run", "--no-default-browser-check", "--autoplay-policy=no-user-gesture-required"]});
  const pid = browser.process().pid;
  const id = await browser.installExtension(args.extension);
  const sw = await (await browser.waitForTarget(t => t.type() === "service_worker" && t.url().includes(id))).worker();
  const tab = (await browser.pages())[0] ?? await browser.newPage();
  await tab.goto(pageUrl);
  await tab.bringToFront();
  await tab.evaluate(() => { const a = document.querySelector("#a"); a.loop = true; return a.play(); });
  await sleep(1000);
  const cdp = await browser.target().createCDPSession();
  await cdp.send("Browser.setDownloadBehavior", {behavior: "allow", downloadPath: downloads, eventsEnabled: true});

  const shortcut = await sw.evaluate(async () => (await chrome.commands.getAll()).find(c => c.name === "_execute_action")?.shortcut);
  check("0. shortcut registered", Boolean(shortcut), `"${shortcut}"`);

  // Step 1: real gesture → side panel opens, activeTab granted for this tab.
  // Ground truth for the grant: can the extension get a tab-capture stream id for the page's tab?
  const tabId = await sw.evaluate(async url => (await chrome.tabs.query({})).find(t => t.url === url || !t.url)?.id, pageUrl);
  const hasUrlAccess = () => sw.evaluate(async id => {
    try { await chrome.tabCapture.getMediaStreamId({targetTabId: id}); return true; }
    catch (e) { return false; }
  }, tabId);
  const before = await hasUrlAccess();
  pressShortcut(pid);
  const panelTarget = await browser.waitForTarget(t => t.url().endsWith("/sidepanel.html"), {timeout: 10000}).catch(() => null);
  const after = await hasUrlAccess();
  check("1. gesture opens panel and grants activeTab", Boolean(panelTarget) && !before && after,
    `panel=${Boolean(panelTarget)}, tab access before=${before} after=${after}`);
  if (!panelTarget) throw new Error("side panel did not open");
  const panel = await panelTarget.asPage();
  const errors = [];
  panel.on("pageerror", e => errors.push(e.message));
  await panel.waitForFunction(() => !document.querySelector("#toggle").disabled, {timeout: 10000});
  await panel.select("#backend", "browser");
  const state = () => panel.evaluate(() => chrome.runtime.sendMessage({target: "worker", command: "state"}));
  async function waitFor(pred, ms = 30000) {
    const end = Date.now() + ms; let s = await state();
    while (!pred(s) && Date.now() < end) { await sleep(500); s = await state(); }
    return s;
  }

  // Step 2: Start → listening, playback continues, labels arrive.
  await panel.click("#toggle");
  let s = await waitFor(x => x.status === "active" || x.error);
  const t0 = await tab.evaluate(() => document.querySelector("#a").currentTime);
  await sleep(14000);
  const play = await tab.evaluate(() => ({t: document.querySelector("#a").currentTime, paused: document.querySelector("#a").paused}));
  s = await state();
  const labelled = s.entries.filter(e => e.state === "emotion" || e.state === "uncertain").length;
  const badge = await panel.evaluate(() => chrome.action.getBadgeText({}));
  check("2. capture starts, playback continues, labels appear", s.status === "active" && !play.paused && play.t > t0 + 10 && labelled > 0,
    `status=${s.status} error=${s.error ?? "-"} panel="${await panel.$eval("#detail", e => e.textContent)}", playback ${t0.toFixed(1)}→${play.t.toFixed(1)} s, windows=${s.entries.length} (labelled ${labelled}), badge="${badge}"`);

  // Step 3: switch to another tab and back; capture stays on the original tab.
  const n3 = s.entries.length;
  const other = await browser.newPage();
  await other.goto("about:blank");
  await sleep(8000);
  await tab.bringToFront();
  s = await state();
  check("3. capture stays on the original tab", s.status === "active" && s.entries.length >= n3 + 3,
    `windows ${n3}→${s.entries.length} while another tab was in front`);
  await other.close();

  // Step 4: Stop, then export CSV and SRT.
  await panel.click("#toggle");
  s = await waitFor(x => x.status === "idle");
  await panel.click("#export-csv");
  await panel.click("#export-srt");
  await sleep(2000);
  const files = readdirSync(downloads);
  const csv = files.find(f => f.endsWith(".csv")), srt = files.find(f => f.endsWith(".srt"));
  const csvRows = csv ? readFileSync(join(downloads, csv), "utf8").trim().split("\n").length - 1 : 0;
  const srtCues = srt ? (readFileSync(join(downloads, srt), "utf8").match(/-->/g) ?? []).length : 0;
  check("4. stop, then export CSV and SRT", s.status === "idle" && csvRows === s.entries.length && srtCues > 0,
    `CSV ${csv ?? "missing"} (${csvRows} rows for ${s.entries.length} windows), SRT ${srt ?? "missing"} (${srtCues} cues)`);

  // Step 5: start again, close the captured tab → clear message, timeline still exportable.
  await panel.click("#toggle");
  s = await waitFor(x => x.status === "active" || x.error);
  await sleep(9000);
  const n5 = (await state()).entries.length;
  // Keep the window (and its side panel) alive: closing a window's only tab closes the window.
  const spare = await browser.newPage();
  await spare.goto("about:blank");
  await tab.bringToFront();
  await tab.close();
  s = await waitFor(x => x.status === "idle", 15000);
  const csvEnabled = await panel.$eval("#export-csv", b => !b.disabled);
  check("5. closing the captured tab ends capture cleanly", s.status === "idle" && /stopped sharing/i.test(s.note ?? "")
    && s.entries.length >= n5 && csvEnabled, `note="${s.note}", windows kept=${s.entries.length}, export enabled=${csvEnabled}`);

  // Step 6: server backend selected while no server is running → clear message.
  const tab2 = await browser.newPage();
  await tab2.goto(pageUrl);
  await tab2.bringToFront();
  await sleep(500);
  pressShortcut(pid);  // new tab: needs its own gesture
  await sleep(1500);
  await panel.select("#backend", "server");
  await panel.click("#toggle");
  s = await waitFor(x => x.status === "active" || x.error, 15000);
  const detail = await panel.$eval("#detail", e => e.textContent);
  check("6. server selected but not running → clear message", s.status !== "active" && /server/i.test(s.error ?? detail),
    `status=${s.status}, message="${s.error ?? detail}"`);
  await panel.select("#backend", "browser");
  check("panel errors", errors.length === 0, errors.length ? errors.join(" | ") : "none");
  console.log(`\nChrome ${await browser.version()} · ${results.filter(r => r.ok).length}/${results.length} passed`);
} catch (error) {
  console.error(`ERROR  ${error.message}`);
  process.exitCode = 1;
} finally {
  await browser?.close();
  server.close();
  rmSync(profile, {recursive: true, force: true});
  rmSync(downloads, {recursive: true, force: true});
}
// Nonzero exit when any check failed (or the run crashed), so scripts and CI see regressions.
if (results.some(r => !r.ok)) process.exitCode = 1;
