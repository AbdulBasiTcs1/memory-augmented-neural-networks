/* A2 interaction layer: continuous mouse-reactive liquid glass.
 * Transform/opacity only, rAF + lerp, passive listeners.
 * Disabled for reduced motion; tilt disabled on coarse pointers. */
(function () {
  "use strict";
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var coarse = window.matchMedia("(pointer: coarse)").matches;
  var root = document.documentElement;

  /* Scroll reveal + bottom-nav active state (also under reduced motion:
     reveal becomes instant via CSS). */
  var revealEls = document.querySelectorAll(".section, .card, .arch-stage, .metric-card");
  revealEls.forEach(function (el) { el.classList.add("reveal"); });
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("revealed"); io.unobserve(e.target); }
      });
    }, { threshold: 0.08 });
    revealEls.forEach(function (el) { io.observe(el); });
    var navLinks = document.querySelectorAll(".mobile-bottom-nav a");
    var secIO = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        navLinks.forEach(function (a) {
          a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id);
        });
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    ["playground", "results", "architecture"].forEach(function (id) {
      var s = document.getElementById(id); if (s) secIO.observe(s);
    });
  } else {
    revealEls.forEach(function (el) { el.classList.add("revealed"); });
  }

  if (reduced) return;

  /* Bubbles in hero */
  var hero = document.querySelector(".hero");
  if (hero) {
    var layer = document.createElement("div");
    layer.className = "bubble-layer"; layer.setAttribute("aria-hidden", "true");
    for (var i = 0; i < 22; i++) {
      var b = document.createElement("span");
      var size = 4 + Math.random() * 16;
      b.style.width = b.style.height = size + "px";
      b.style.left = (Math.random() * 100) + "%";
      b.style.animationDuration = (9 + Math.random() * 14) + "s";
      b.style.animationDelay = (-Math.random() * 18) + "s";
      layer.appendChild(b);
    }
    hero.appendChild(layer);
  }

  /* Lerped parallax: background least, slabs most, text counter-moves. */
  var tx = 0, ty = 0, cx = 0, cy = 0, raf = null;
  function frame() {
    cx += (tx - cx) * 0.055; cy += (ty - cy) * 0.055;
    root.style.setProperty("--px", cx.toFixed(4));
    root.style.setProperty("--py", cy.toFixed(4));
    if (Math.abs(tx - cx) > 0.0004 || Math.abs(ty - cy) > 0.0004) {
      raf = requestAnimationFrame(frame);
    } else { raf = null; }
  }
  function onMove(e) {
    tx = (e.clientX / window.innerWidth - 0.5) * 2;
    ty = (e.clientY / window.innerHeight - 0.5) * 2;
    root.style.setProperty("--cursor-x", e.clientX + "px");
    root.style.setProperty("--cursor-y", e.clientY + "px");
    if (!raf) raf = requestAnimationFrame(frame);
  }
  window.addEventListener("pointermove", onMove, { passive: true });

  /* Panel specular tracking + 3D tilt */
  var tiltEls = document.querySelectorAll(
    ".hero-play, .card, .arch-stage, .stat-chip, .hero-hops div");
  tiltEls.forEach(function (el) {
    el.classList.add("tilt");
    el.addEventListener("pointermove", function (e) {
      var r = el.getBoundingClientRect();
      var mx = (e.clientX - r.left) / r.width, my = (e.clientY - r.top) / r.height;
      el.style.setProperty("--mx", (mx * 100) + "%");
      el.style.setProperty("--my", (my * 100) + "%");
      if (!coarse) {
        var max = el.classList.contains("hero-play") ? 3.2 : 4.5;
        el.style.transform = "perspective(1100px) rotateX(" + ((0.5 - my) * max).toFixed(2) +
          "deg) rotateY(" + ((mx - 0.5) * max).toFixed(2) + "deg) translateY(-2px)";
      }
    }, { passive: true });
    el.addEventListener("pointerleave", function () { el.style.transform = ""; });
  });

  /* Magnetic buttons/chips */
  if (!coarse) {
    document.querySelectorAll(".primary-btn, .ghost-btn, .sample-chip, .theme-choice, .hop-btn, .seg-btn")
      .forEach(function (el) {
        el.addEventListener("pointermove", function (e) {
          var r = el.getBoundingClientRect();
          var dx = (e.clientX - r.left - r.width / 2) * 0.14;
          var dy = (e.clientY - r.top - r.height / 2) * 0.22;
          el.style.transform = "translate(" + dx.toFixed(1) + "px," + dy.toFixed(1) + "px)";
        }, { passive: true });
        el.addEventListener("pointerleave", function () { el.style.transform = ""; });
      });
  }
})();
