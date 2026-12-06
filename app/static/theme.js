/* Theme toggle: light and dark, one design system.
 *
 * The initial theme is set before first paint by the inline script in
 * index.html (saved choice in localStorage, otherwise the operating
 * system preference). This file only handles the toggle button: it
 * flips the data-theme attribute on <html>, saves the choice, and
 * broadcasts a "themechange" event so the charts (app.js) and the 3D
 * scene (scene3d.js) can repaint with the matching palette.
 */
"use strict";

(function () {
  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { window.localStorage.setItem("mann-theme", theme); } catch (e) { /* private mode */ }
    window.dispatchEvent(new CustomEvent("themechange", { detail: { theme: theme } }));
  }

  document.addEventListener("DOMContentLoaded", function () {
    var btn = document.getElementById("themeToggle");
    if (!btn) return;
    btn.addEventListener("click", function () {
      applyTheme(currentTheme() === "dark" ? "light" : "dark");
    });
  });

  window.ThemeControl = { current: currentTheme, apply: applyTheme };
})();
