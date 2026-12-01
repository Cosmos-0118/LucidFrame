// Clean rebuild + launch:  node rebuild.mjs [options]
//
//   (default)   delete old build output, rebuild the UI, launch the app from source
//   --pack      also build the packaged app (electron-builder --dir) and launch THAT binary
//   --no-launch build only
//   --models    also delete the downloaded AI models (re-downloaded, ~180 MB)
//   --deps      also delete node_modules and reinstall (npm ci)
//
// If a file is locked (usually because the app is still running) the script stops and says which one;
// close LucidFrame and run it again.

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const root = import.meta.dirname;
const args = new Set(process.argv.slice(2));
const known = new Set(["--pack", "--no-launch", "--models", "--deps", "--help", "-h"]);
const unknown = [...args].filter((a) => !known.has(a));
if (args.has("--help") || args.has("-h") || unknown.length) {
  console.log(fs.readFileSync(import.meta.filename, "utf8").split("\n").slice(0, 11).join("\n").replaceAll("// ", "").replaceAll("//", ""));
  process.exit(unknown.length ? 1 : 0);
}

const step = (msg) => console.log(`\n▸ ${msg}`);
const bin = (name) => path.join(root, "node_modules", ".bin", process.platform === "win32" ? `${name}.cmd` : name);

function run(cmd, cmdArgs) {
  // .cmd shims need a shell on Windows; every argument here is a fixed literal.
  const r = spawnSync(cmd, cmdArgs, { cwd: root, stdio: "inherit", shell: process.platform === "win32" });
  if (r.status !== 0) {
    console.error(`\n✘ \`${[path.basename(cmd), ...cmdArgs].join(" ")}\` failed (exit ${r.status ?? r.signal}).`);
    process.exit(r.status || 1);
  }
}

function remove(target) {
  if (!fs.existsSync(target)) return;
  try {
    fs.rmSync(target, { recursive: true, force: true, maxRetries: 3, retryDelay: 300 });
    console.log(`  removed ${path.relative(root, target) || target}`);
  } catch (err) {
    console.error(`\n✘ Could not remove ${path.relative(root, target)} (${err.code}). A file is probably locked: close LucidFrame / any running Electron from this folder, then run again.`);
    process.exit(1);
  }
}

// 1. Clean ───────────────────────────────────────────────────────────────────
step("Cleaning old output");
for (const dir of ["dist", "release", path.join("node_modules", ".vite"), ".lucidframe-test"]) remove(path.join(root, dir));
if (args.has("--models")) {
  const modelsDir = path.join(root, "models");
  for (const f of fs.existsSync(modelsDir) ? fs.readdirSync(modelsDir) : []) {
    if (/\.(onnx|download)$/.test(f)) remove(path.join(modelsDir, f));
  }
}
if (args.has("--deps")) {
  remove(path.join(root, "node_modules"));
  step("Installing dependencies");
  run("npm", [fs.existsSync(path.join(root, "package-lock.json")) ? "ci" : "install"]);
}

// 2. Build ───────────────────────────────────────────────────────────────────
step("Fetching models (skipped when present)");
run(process.execPath, ["scripts/fetch-models.mjs"]);

step("Building the interface");
run(bin("vite"), ["build", "--config", "src/renderer/vite.config.js"]);

if (args.has("--pack")) {
  step("Packaging the app");
  run(bin("electron-builder"), ["--dir"]);
}
console.log("\n✔ Build finished.");
if (args.has("--no-launch")) process.exit(0);

// 3. Launch ──────────────────────────────────────────────────────────────────
function packagedBinary() {
  const out = path.join(root, "release");
  const candidates = [
    path.join(out, "win-unpacked", "LucidFrame.exe"),
    path.join(out, "win-arm64-unpacked", "LucidFrame.exe"),
    path.join(out, "linux-unpacked", "lucidframe"),
    path.join(out, "mac-arm64", "LucidFrame.app", "Contents", "MacOS", "LucidFrame"),
    path.join(out, "mac", "LucidFrame.app", "Contents", "MacOS", "LucidFrame"),
  ];
  return candidates.find((c) => fs.existsSync(c));
}

let child;
if (args.has("--pack")) {
  const exe = packagedBinary();
  if (!exe) {
    console.error("✘ Packaging finished but no app binary was found under release/.");
    process.exit(1);
  }
  step(`Launching ${path.relative(root, exe)}`);
  child = spawn(exe, [], { stdio: "inherit" });
} else {
  step("Launching from source");
  child = spawn(process.execPath, ["scripts/start.mjs"], { cwd: root, stdio: "inherit" });
}
child.on("exit", (code, signal) => process.exit(signal ? 1 : (code ?? 0)));
for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => child.kill(sig));
