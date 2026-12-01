import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";

document.documentElement.dataset.platform = window.lucid?.platform ?? "";

// Keep the native window buttons (drawn over the header) in step with the theme the page is showing.
const toHex = (rgb) => "#" + (rgb.match(/\d+(\.\d+)?/g) ?? []).slice(0, 3).map((n) => Math.round(Number(n)).toString(16).padStart(2, "0")).join("");
function syncTitleBar() {
  window.lucid?.setTitleBar?.({ color: toHex(probe("--panel")), symbolColor: toHex(probe("--text-2")) })?.catch(() => {});
}
/** Resolve a CSS variable to a computed rgb() string (handles hex, named, color-mix…). */
function probe(variable) {
  const el = document.createElement("span");
  el.style.color = `var(${variable})`;
  document.body.appendChild(el);
  const value = getComputedStyle(el).color;
  el.remove();
  return value;
}
syncTitleBar();
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncTitleBar);

createRoot(document.getElementById("root")).render(<App />);
