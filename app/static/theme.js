/* Locked A2 theme control: light and dark, one design system.
 *
 * First visit is light (set before first paint in index.html). A saved
 * choice in localStorage wins on later visits. The segmented Light/Dark
 * control flips data-theme on <html>, saves the choice, keeps
 * aria-pressed in sync, and broadcasts "themechange" so charts (app.js)
 * and the 3D neuron scene (scene3d.js) repaint in the matching palette.
 */
"use strict";

(function () {
  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function syncButtons(theme) {
    document.querySelectorAll("[data-theme-choice]").forEach(function (btn) {
      var active = btn.getAttribute("data-theme-choice") === theme;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function applyTheme(theme, save) {
    theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", theme);
    if (save !== false) {
      try { window.localStorage.setItem("mann-theme", theme); } catch (e) { /* private mode */ }
    }
    syncButtons(theme);
    window.dispatchEvent(new CustomEvent("themechange", { detail: { theme: theme } }));
  }

  document.addEventListener("DOMContentLoaded", function () {
    syncButtons(currentTheme());
    document.querySelectorAll("[data-theme-choice]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyTheme(btn.getAttribute("data-theme-choice"), true);
      });
    });
  });

  window.ThemeControl = { current: currentTheme, apply: applyTheme };
})();
