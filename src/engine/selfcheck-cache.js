// Remembers GPU self-check verdicts between runs, so a model that already proved itself on this GPU, driver and
// window size skips the second (shifted) probe: one full inference, ~1.5 s for a 4x model at 512 px. The key holds
// everything that can change the answer (model file hash, provider, adapter, window size, ONNX Runtime version and the
// installed display drivers' versions), so a driver update re-runs the check. Losing the file only costs time.

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { env } from "onnxruntime-node";
import { log } from "./log.js";

const FILE = "gpu-selfcheck.json";
const MAX_ENTRIES = 200;

/** Per-user cache folder: LUCIDFRAME_CACHE_DIR (the desktop app points it at its userData), else the OS cache dir. */
export function cacheDir() {
  if (process.env.LUCIDFRAME_CACHE_DIR) return path.resolve(process.env.LUCIDFRAME_CACHE_DIR);
  if (process.platform === "win32") return path.join(process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local"), "LucidFrame", "cache");
  if (process.platform === "darwin") return path.join(os.homedir(), "Library", "Caches", "LucidFrame");
  return path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"), "lucidframe");
}

let driverId;
/** Identifies the installed GPU drivers; changes when a driver is updated. Empty if it cannot be read. */
export function gpuDriverId() {
  if (driverId !== undefined) return driverId;
  driverId = "";
  try {
    if (process.platform === "win32") {
      // Display adapter class: every adapter's DriverDesc and DriverVersion.
      const out = execFileSync("reg", ["query", "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}", "/s", "/v", "Driver*"], {
        encoding: "utf8",
        timeout: 3000,
        windowsHide: true,
        stdio: ["ignore", "pipe", "ignore"],
      });
      driverId = out
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => /^Driver(Desc|Version)\s/.test(l))
        .map((l) => l.replace(/\s+REG_SZ\s+/, "="))
        .join(";");
    } else {
      driverId = `${os.platform()} ${os.release()}`;
      if (fs.existsSync("/proc/driver/nvidia/version")) driverId += ` ${fs.readFileSync("/proc/driver/nvidia/version", "utf8").split("\n")[0]}`;
    }
  } catch {
    driverId = "";
  }
  return driverId;
}

export class SelfCheckCache {
  #file;
  #entries = null;

  constructor(dir = cacheDir()) {
    this.#file = path.join(dir, FILE);
  }

  /** Cache key for one model/provider/window, or null when the drivers can't be identified (then never cache). */
  key(model, provider, deviceId, size) {
    const drivers = gpuDriverId();
    if (!drivers || !model?.sha256) return null;
    return [model.sha256, provider, deviceId, size, env.versions?.common ?? "", drivers].join("|");
  }

  #load() {
    if (this.#entries) return this.#entries;
    try {
      const parsed = JSON.parse(fs.readFileSync(this.#file, "utf8"));
      this.#entries = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
    } catch {
      this.#entries = {};
    }
    return this.#entries;
  }

  /** @returns {"ok"|"wrong"|undefined} */
  get(key) {
    if (!key) return undefined;
    const v = this.#load()[key];
    return v === "ok" || v === "wrong" ? v : undefined;
  }

  set(key, verdict) {
    if (!key) return;
    const entries = this.#load();
    delete entries[key]; // re-insert last: oldest entries are dropped first
    entries[key] = verdict;
    const keys = Object.keys(entries);
    for (const k of keys.slice(0, Math.max(0, keys.length - MAX_ENTRIES))) delete entries[k];
    try {
      fs.mkdirSync(path.dirname(this.#file), { recursive: true });
      const tmp = `${this.#file}.${process.pid}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(entries));
      fs.renameSync(tmp, this.#file);
    } catch (err) {
      log.debug(`could not save the GPU self-check cache: ${err.message}`);
    }
  }
}
