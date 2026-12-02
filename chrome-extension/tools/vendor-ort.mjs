// Copies the onnxruntime-web files the extension loads into vendor/ (gitignored).
// MV3 forbids remote code, so the runtime ships inside the extension.
//   npm install --no-save onnxruntime-web@<version in package.json> && npm run vendor
import {copyFileSync, mkdirSync, readFileSync} from "node:fs";

const dist = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
const vendor = new URL("../vendor/", import.meta.url);
const files = ["ort.all.min.mjs", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"];
mkdirSync(vendor, {recursive: true});
for (const file of files) copyFileSync(new URL(file, dist), new URL(file, vendor));
const {version} = JSON.parse(readFileSync(new URL("../package.json", dist), "utf8"));
console.log(`vendored onnxruntime-web ${version}: ${files.join(", ")}`);
