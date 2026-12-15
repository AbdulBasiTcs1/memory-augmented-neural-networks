/* Wateristic glass-morphic interaction engine (Abdul verdict 2026-12-15).
 *
 * The pointer is a body moving through water:
 *  - spring-integrated parallax (--px/--py) with real velocity (--vx/--vy,
 *    --speed), so layers overshoot, settle and lag like liquid;
 *  - a caustic light field that trails the cursor with lag (--lag-x/y);
 *  - wake ripple rings + droplets shed while the mouse moves, capped;
 *  - floating memory slabs with inertia, rotation and bob;
 *  - panels tilt toward the pointer, edge light + sheen track it, and
 *    spring back on leave;
 *  - magnetic jelly buttons that squash on press;
 *  - ambient wobbling bubbles, scroll-depth water tint, liquid nav pill;
 *  - scrolling is a current (WATER v6): scroll velocity impulses a
 *    spring (--current/--current-v) so glass lags, overshoots and
 *    settles, surface layers shear against deep layers, and the
 *    refraction is stirred by the flow;
 *  - typography is liquid (WATER v7): headings carry their own fine
 *    refraction filter, stirred by cursor proximity and speed (and
 *    by the scroll current on touch), warping like type seen through
 *    a disturbed surface, then settling back to perfectly crisp;
 *  - form fields are liquid vessels (WATER v8): a caustic pool
 *    follows the pointer inside each field, the water level rises
 *    on hover/focus/filled (CSS), and typing stirs the vessel and
 *    the page refraction behind it.
 * Transform/opacity/CSS-vars only, one rAF loop, passive listeners.
 * Reduced motion: no wake/parallax/ambient. Coarse pointer: touch
 * ripple only, no tilt/magnetic.
 */
(function () {
  "use strict";
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var coarse = window.matchMedia("(pointer: coarse)").matches;
  var root = document.documentElement;

  /* ---------- Reveal + nav active state (all motion modes) ---------- */
  var revealEls = document.querySelectorAll(".section, .card, .arch-stage, .metric-card");
  revealEls.forEach(function (el) { el.classList.add("reveal"); });
  var sectionIds = ["playground", "explain", "challenges", "whatif", "results", "architecture"];
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("revealed"); io.unobserve(e.target); }
      });
    }, { threshold: 0.06 });
    revealEls.forEach(function (el) { io.observe(el); });
    var navLinks = document.querySelectorAll(".topbar nav a, .mobile-bottom-nav a");
    var secIO = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        navLinks.forEach(function (a) {
          var on = a.getAttribute("href") === "#" + e.target.id;
          a.classList.toggle("active", on);
          a.classList.toggle("nav-active", on);
        });
      });
    }, { rootMargin: "-38% 0px -55% 0px" });
    sectionIds.forEach(function (id) {
      var s = document.getElementById(id); if (s) secIO.observe(s);
    });
  } else {
    revealEls.forEach(function (el) { el.classList.add("revealed"); });
  }

  /* Theme flip = water colour change */
  window.addEventListener("themechange", function () {
    root.classList.add("theme-flip");
    setTimeout(function () { root.classList.remove("theme-flip"); }, 1200);
  });

  if (reduced) return;

  /* ---------- Ambient water layers ---------- */
  function layer(cls) {
    var d = document.createElement("div");
    d.className = cls; d.setAttribute("aria-hidden", "true");
    document.body.appendChild(d); return d;
  }
  layer("light-rays");
  layer("caustic-field");

  /* ---------- Real refraction (WATER v5) ----------
   * The water itself warps: an SVG turbulence + displacement filter on
   * the hero water and the fixed page water. Pointer motion stirs it
   * (energy from speed), a press splashes it, and it settles back with
   * a decaying oscillation like a disturbed surface. Idle water keeps
   * a faint breathing refraction so the surface is never dead glass.
   * Scale updates are throttled to ~30fps and skipped when unchanged,
   * so a settled surface costs nothing. */
  var refractNS = "http://www.w3.org/2000/svg";
  var refractSvg = document.createElementNS(refractNS, "svg");
  refractSvg.setAttribute("aria-hidden", "true");
  refractSvg.setAttribute("style",
    "position:absolute;width:0;height:0;overflow:hidden");
  refractSvg.innerHTML =
    '<defs><filter id="water-refract" x="-6%" y="-6%" width="112%" height="112%">' +
    '<feTurbulence id="water-turb" type="fractalNoise" ' +
    'baseFrequency="0.0075 0.011" numOctaves="2" seed="7" result="n"/>' +
    '<feDisplacementMap id="water-disp" in="SourceGraphic" in2="n" ' +
    'scale="3.5" xChannelSelector="R" yChannelSelector="G"/>' +
    "</filter>" +
    /* Liquid type (WATER v7): finer grain than the water filter so
       letterforms ripple instead of melting; scale rests at 0. */
    '<filter id="type-refract" x="-12%" y="-30%" width="124%" height="160%">' +
    '<feTurbulence id="type-turb" type="fractalNoise" ' +
    'baseFrequency="0.013 0.021" numOctaves="2" seed="11" result="n"/>' +
    '<feDisplacementMap id="type-disp" in="SourceGraphic" in2="n" ' +
    'scale="0" xChannelSelector="R" yChannelSelector="G"/>' +
    "</filter></defs>";
  document.body.appendChild(refractSvg);
  root.classList.add("water-refract");
  var dispEl = refractSvg.querySelector("#water-disp");
  var turbEl = refractSvg.querySelector("#water-turb");
  var typeDispEl = refractSvg.querySelector("#type-disp");
  var typeTurbEl = refractSvg.querySelector("#type-turb");
  var typeEnergy = 0, typeVel = 0, lastTypeScale = -1, lastTypeT = 0;
  var headings = [];
  function collectHeadings() {
    headings = Array.prototype.map.call(
      document.querySelectorAll(
        ".hero h1.liquid-heading,.section-head h2,.footer-title"),
      function (el) {
        var r = el.getBoundingClientRect();
        return { l: r.left + scrollX, t: r.top + scrollY,
                 r: r.right + scrollX, b: r.bottom + scrollY };
      });
  }
  collectHeadings();
  window.addEventListener("resize", collectHeadings, { passive: true });
  window.addEventListener("load", collectHeadings);
  setTimeout(collectHeadings, 1800);
  setInterval(function () { if (!document.hidden) collectHeadings(); }, 6000);
  var refractEnergy = 0, refractPhase = 0, lastDisp = -1, lastTurb = 0;
  /* Scroll current (WATER v6): displacement + velocity of the lag
     spring. Scroll events impulse it; the frame loop settles it. */
  var flowY = 0, flowVY = 0, lastFlowY = 99;
  var lastScrollY = window.scrollY || 0;
  var bubbleLayer = layer("ambient-bubbles");
  var wakeLayer = layer("wake-layer");
  /* Cursor droplet + pooled wake trail (fine pointer only): the mouse
     itself is a glass droplet moving through the water. */
  var droplet = null, trailPool = [], trailIdx = 0;
  if (!coarse) {
    droplet = document.createElement("div");
    droplet.className = "cursor-drop"; droplet.setAttribute("aria-hidden", "true");
    droplet.innerHTML = '<span class="cursor-drop-core"></span>';
    document.body.appendChild(droplet);
    for (var ti = 0; ti < 70; ti++) {
      var td = document.createElement("span");
      td.className = "trail-drop"; td.setAttribute("aria-hidden", "true");
      td.style.opacity = "0"; wakeLayer.appendChild(td); trailPool.push(td);
    }
  }
  var bubbleCount = coarse ? 14 : 26;
  for (var i = 0; i < bubbleCount; i++) {
    var b = document.createElement("span");
    var size = 4 + Math.random() * 20;
    b.style.width = b.style.height = size.toFixed(0) + "px";
    b.style.left = (Math.random() * 100) + "%";
    b.style.animationDuration = (11 + Math.random() * 16) + "s";
    b.style.animationDelay = (-Math.random() * 22) + "s";
    b.style.opacity = (0.35 + Math.random() * 0.5).toFixed(2);
    bubbleLayer.appendChild(b);
  }

  /* ---------- Spring pointer physics ---------- */
  var tx = 0, ty = 0;          // target, -1..1
  var px = 0, py = 0;          // spring position
  var vx = 0, vy = 0;          // spring velocity
  var cx = innerWidth / 2, cy = innerHeight * 0.4;   // raw cursor px
  var lagX = cx, lagY = cy;    // caustic lag position
  var lastX = cx, lastY = cy, lastT = performance.now();
  var pointerSpeed = 0;        // px/ms, smoothed
  var dropX = cx, dropY = cy, dropVX = 0, dropVY = 0;  // droplet spring
  var heading = 0, stretch = 1, dropScale = 1, dropScaleT = 1;
  var dropSeen = false, lastMoveT = performance.now(), lastPulse = 0;
  var lastTrailX = cx, lastTrailY = cy;
  var raf = null, lastFrame = 0;

  var slabs = Array.prototype.map.call(
    document.querySelectorAll(".memory-slab"), function (el, idx) {
      return { el: el, x: 0, y: 0, vx: 0, vy: 0, phase: idx * 2.4, depth: idx ? 0.8 : 1.15 };
    });

  /* ---------- Proximity displacement field (WATER v4) ----------
   * Floating glass objects part around the passing cursor like objects
   * on water: radial push + tangential swirl + wake drag along the
   * cursor's own velocity, then an under-damped spring settles them
   * back with overshoot. Displacement uses the individual translate /
   * rotate properties so it composes with tilt (transform), magnetic
   * pull (transform) and jelly squash (scale) instead of fighting
   * them. An object under the cursor itself settles (force fades
   * inside its bounds) so click targets never run away. Fine
   * pointers only; centres are cached in document coordinates and
   * re-read in one batch, never per frame. */
  var curVX = 0, curVY = 0;    // cursor velocity, px per 60fps frame
  var floaters = [];
  var FLOAT_SEL = ".stat-chip,.hero-hops div,.sample-chip,.arch-stage," +
    ".metric-card,.challenge-card";
  function collectFloaters() {
    if (coarse) return;
    var seen = new Map();
    floaters.forEach(function (f) { seen.set(f.el, f); });
    floaters = Array.prototype.map.call(
      document.querySelectorAll(FLOAT_SEL), function (el) {
        var f = seen.get(el) || { el: el, x: 0, y: 0, vx: 0, vy: 0, rot: 0, glow: -1 };
        var r = el.getBoundingClientRect();
        f.w = r.width; f.h = r.height;
        f.cx = r.left + r.width / 2 + scrollX - f.x;
        f.cy = r.top + r.height / 2 + scrollY - f.y;
        f.mass = Math.max(0.55, Math.min(1.6, r.width / 220));
        f.max = Math.min(34, 26 / f.mass);
        f.radius = Math.min(380, 230 + r.width * 0.35);
        /* Surface tension: glass floating inside a vessel (hero hops in
           the playground panel) bobs against its walls, never escapes
           the panel edge as the dark-mode audit showed it doing. */
        if (el.closest(".hero-play")) {
          f.max = Math.min(f.max, 11);
          f.radius = Math.min(f.radius, 240);
        }
        el.classList.add("floater");
        return f;
      });
  }
  collectFloaters();
  if (!coarse) {
    var collectTimer = null;
    var queueCollect = function () {
      clearTimeout(collectTimer);
      collectTimer = setTimeout(collectFloaters, 350);
    };
    if ("MutationObserver" in window) {
      new MutationObserver(function (muts) {
        /* Only re-collect when real floating glass was added; wake
           rings and trail beads mutate the DOM constantly. */
        for (var i = 0; i < muts.length; i++) {
          var nodes = muts[i].addedNodes;
          for (var j = 0; j < nodes.length; j++) {
            var n = nodes[j];
            if (n.nodeType === 1 && n.matches &&
                (n.matches(FLOAT_SEL) || n.querySelector(FLOAT_SEL))) {
              queueCollect(); return;
            }
          }
        }
      }).observe(document.body, { childList: true, subtree: true });
    }
    window.addEventListener("resize", queueCollect, { passive: true });
    window.addEventListener("load", queueCollect);
    setTimeout(collectFloaters, 1800); /* after async chips/cards render */
    setInterval(function () { if (!document.hidden) collectFloaters(); }, 6000);
  }

  function setVar(name, value) { root.style.setProperty(name, value); }
  frame._px = 99; frame._py = 99; frame._lx = -9999; frame._ly = -9999;

  function frame(now) {
    var dt = Math.min(32, now - (lastFrame || now)) / 16.667; // in 60fps units
    lastFrame = now;
    /* Spring: stiffness pulls to target, damping is water drag.
       Under-damped on purpose so layers overshoot and settle. */
    var k = 0.045, damp = 0.86;
    vx = (vx + (tx - px) * k * dt) * Math.pow(damp, dt);
    vy = (vy + (ty - py) * k * dt) * Math.pow(damp, dt);
    px += vx * dt; py += vy * dt;
    lagX += (cx - lagX) * 0.07 * dt;
    lagY += (cy - lagY) * 0.07 * dt;
    pointerSpeed *= Math.pow(0.92, dt);

    /* Scroll current: under-damped spring home, so a fast scroll
       leaves the glass lagging behind the page, overshooting past
       rest, then settling like a disturbed water column. Only
       writes CSS vars while visibly moving; settled = zero cost. */
    flowVY = (flowVY - flowY * 0.06 * dt) * Math.pow(0.88, dt);
    flowY += flowVY * dt;
    var curMax = coarse ? 10 : 16;
    if (flowY > curMax) { flowY = curMax; flowVY *= 0.4; }
    if (flowY < -curMax) { flowY = -curMax; flowVY *= 0.4; }
    if (Math.abs(flowY) < 0.05 && Math.abs(flowVY) < 0.012) {
      flowY = 0; flowVY = 0;
    }
    if (Math.abs(flowY - lastFlowY) > 0.04) {
      lastFlowY = flowY;
      setVar("--current", flowY.toFixed(2) + "px");
      setVar("--current-v",
        Math.max(-1, Math.min(1, flowVY / 2.6)).toFixed(3));
    }

    /* Refraction: stirred energy rings down like a settling surface.
       Ambient breathing keeps idle water alive at a whisper. */
    refractEnergy *= Math.pow(0.965, dt);
    refractPhase += dt * (0.22 + refractEnergy * 0.12);
    var dispScale = 3.2 + Math.sin(now / 2400) * 0.9 +
      refractEnergy * 9 * (0.78 + 0.22 * Math.sin(refractPhase));
    dispScale = Math.max(1.6, Math.min(30, dispScale));
    if (Math.abs(dispScale - lastDisp) > 0.12 && now - lastTurb > 33) {
      lastDisp = dispScale; lastTurb = now;
      dispEl.setAttribute("scale", dispScale.toFixed(2));
      /* Slow flow-field drift so the warp never looks like static glass */
      var bf = 0.0075 + Math.sin(now / 9000) * 0.0016;
      turbEl.setAttribute("baseFrequency",
        bf.toFixed(5) + " " + (bf * 1.47).toFixed(5));
    }

    /* Liquid type: proximity + speed stir the heading surface.
       Energy is a spring, so a fast sweep overshoots and rings down;
       at rest the scale returns to exactly 0 and type is crisp.
       The scroll current stirs it too, which is how touch feels it. */
    var typeTarget = Math.min(0.55, Math.abs(flowVY) * 0.24);
    if (!coarse && cx > -9000) {
      var docX = cx + scrollX, docY = cy + scrollY, near = 1e9;
      for (var hi = 0; hi < headings.length; hi++) {
        var hd = headings[hi];
        var hdx = Math.max(hd.l - docX, 0, docX - hd.r);
        var hdy = Math.max(hd.t - docY, 0, docY - hd.b);
        var hdist = Math.hypot(hdx, hdy);
        if (hdist < near) near = hdist;
      }
      var prox = Math.max(0, 1 - near / 340);
      typeTarget = Math.max(typeTarget,
        prox * prox * (0.38 + Math.min(0.85, pointerSpeed * 0.9)));
    }
    typeVel = (typeVel + (typeTarget - typeEnergy) * 0.09 * dt) *
      Math.pow(0.82, dt);
    typeEnergy += typeVel * dt;
    if (typeEnergy < 0.004 && Math.abs(typeVel) < 0.002 &&
        typeTarget === 0) { typeEnergy = 0; typeVel = 0; }
    var typeScale = typeEnergy <= 0 ? 0 :
      Math.min(17, typeEnergy * 15 *
        (0.82 + 0.18 * Math.sin(refractPhase * 1.7)));
    if ((Math.abs(typeScale - lastTypeScale) > 0.1 ||
         (typeScale === 0 && lastTypeScale !== 0)) &&
        now - lastTypeT > 33) {
      lastTypeScale = typeScale; lastTypeT = now;
      typeDispEl.setAttribute("scale", typeScale.toFixed(2));
      if (typeScale > 0.1) {
        var tbf = 0.013 + Math.sin(now / 5200) * 0.0022;
        typeTurbEl.setAttribute("baseFrequency",
          tbf.toFixed(5) + " " + (tbf * 1.62).toFixed(5));
      }
    }

    /* Only touch CSS vars when they visibly changed: idle bob must not
       force a full-page style recalc every frame. */
    if (Math.abs(px - frame._px) > 0.0006 || Math.abs(py - frame._py) > 0.0006 ||
        Math.abs(lagX - frame._lx) > 0.6 || Math.abs(lagY - frame._ly) > 0.6) {
      frame._px = px; frame._py = py; frame._lx = lagX; frame._ly = lagY;
      setVar("--px", px.toFixed(4));
      setVar("--py", py.toFixed(4));
      setVar("--vx", Math.max(-1, Math.min(1, vx * 6)).toFixed(4));
      setVar("--vy", Math.max(-1, Math.min(1, vy * 6)).toFixed(4));
      setVar("--speed", Math.min(1, pointerSpeed * 1.4).toFixed(4));
      setVar("--lag-x", lagX.toFixed(1) + "px");
      setVar("--lag-y", lagY.toFixed(1) + "px");
    }

    /* Slabs: inertia toward parallax target + idle bob + tilt by velocity */
    var t = now / 1000;
    slabs.forEach(function (s) {
      var gx = px * 30 * s.depth, gy = py * 20 * s.depth;
      s.vx = (s.vx + (gx - s.x) * 0.03 * dt) * Math.pow(0.88, dt);
      s.vy = (s.vy + (gy - s.y) * 0.03 * dt) * Math.pow(0.88, dt);
      s.x += s.vx * dt; s.y += s.vy * dt;
      var bob = Math.sin(t * 0.9 + s.phase) * 7;
      var rot = Math.sin(t * 0.6 + s.phase) * 1.4 + s.vx * 0.55;
      s.el.style.transform = "translate(" + s.x.toFixed(1) + "px," +
        (s.y + bob).toFixed(1) + "px) rotate(" + rot.toFixed(2) + "deg)";
    });

    /* Floaters: part around the cursor, swirl, wake-drag, spring back */
    curVX *= Math.pow(0.86, dt); curVY *= Math.pow(0.86, dt);
    for (var fi = 0; fi < floaters.length; fi++) {
      var f = floaters[fi];
      var fdx = (f.cx - scrollX) - cx, fdy = (f.cy - scrollY) - cy;
      var fd = Math.hypot(fdx, fdy);
      var active = Math.abs(f.x) > 0.05 || Math.abs(f.y) > 0.05 ||
        Math.abs(f.vx) > 0.02 || Math.abs(f.vy) > 0.02;
      if (fd >= f.radius && !active) continue;
      if (fd < f.radius && cx > -9000) {
        var fall = Math.pow(1 - fd / f.radius, 1.5);
        if (Math.abs(fdx) < f.w / 2 && Math.abs(fdy) < f.h / 2) fall *= 0.1;
        var ux = fdx / (fd || 1), uy = fdy / (fd || 1);
        /* Strong enough to read at half radius (~11px) and unmistakable
           near the object (~20px+); speed adds a bow wave. */
        var push = fall * (1.5 + Math.min(2.2, pointerSpeed * 1.6)) / f.mass;
        f.vx += (ux * push - uy * push * 0.38 +
          curVX * fall * 0.03 / f.mass) * dt;
        f.vy += (uy * push + ux * push * 0.38 +
          curVY * fall * 0.03 / f.mass) * dt;
      }
      f.vx = (f.vx - f.x * 0.05 * dt) * Math.pow(0.90, dt);
      f.vy = (f.vy - f.y * 0.05 * dt) * Math.pow(0.90, dt);
      f.vx = Math.max(-7, Math.min(7, f.vx));
      f.vy = Math.max(-7, Math.min(7, f.vy));
      f.x += f.vx * dt; f.y += f.vy * dt;
      var disp = Math.hypot(f.x, f.y);
      if (disp > f.max) { f.x *= f.max / disp; f.y *= f.max / disp; disp = f.max; }
      var rot = Math.max(-2.6, Math.min(2.6, f.vx * 0.55 + f.x * 0.045));
      if (disp < 0.12 && Math.abs(f.vx) < 0.05 && Math.abs(f.vy) < 0.05) {
        if (f.glow !== 0) {
          f.x = f.y = f.rot = 0; f.glow = 0;
          f.el.style.translate = ""; f.el.style.rotate = "";
          f.el.style.setProperty("--float", "0");
        }
        continue;
      }
      f.el.style.translate = f.x.toFixed(1) + "px " + f.y.toFixed(1) + "px";
      f.el.style.rotate = rot.toFixed(2) + "deg";
      var glow = Math.min(1, disp / f.max);
      if (Math.abs(glow - f.glow) > 0.03) {
        f.glow = glow;
        f.el.style.setProperty("--float", glow.toFixed(2));
      }
    }

    /* Droplet: stiffer spring than the caustic lag, stretches along its
       heading with speed, squashes back as it settles. Idle water
       breathes: a soft pulse ring when the mouse rests. */
    if (droplet && dropSeen) {
      dropVX = (dropVX + (cx - dropX) * 0.16 * dt) * Math.pow(0.72, dt);
      dropVY = (dropVY + (cy - dropY) * 0.16 * dt) * Math.pow(0.72, dt);
      dropX += dropVX * dt; dropY += dropVY * dt;
      var dsp = Math.hypot(dropVX, dropVY);
      if (dsp > 1.6) {
        var want = Math.atan2(dropVY, dropVX);
        var diff = want - heading;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        heading += diff * Math.min(1, 0.35 * dt);
      }
      var stretchT = 1 + Math.min(0.55, dsp * 0.04);
      stretch += (stretchT - stretch) * Math.min(1, 0.3 * dt);
      dropScale += (dropScaleT - dropScale) * Math.min(1, 0.22 * dt);
      droplet.style.transform = "translate(" + dropX.toFixed(1) + "px," +
        dropY.toFixed(1) + "px) translate(-50%,-50%) rotate(" +
        heading.toFixed(3) + "rad) scale(" +
        (dropScale * stretch).toFixed(3) + "," +
        (dropScale / Math.sqrt(stretch)).toFixed(3) + ")";
      if (now - lastMoveT > 2600 && now - lastPulse > 2800 &&
          !document.hidden) {
        lastPulse = now; spawnWake(cx, cy, false);
      }
    }

    var moving = Math.abs(vx) > 0.00008 || Math.abs(vy) > 0.00008 ||
      Math.abs(cx - lagX) > 0.4 || Math.abs(cy - lagY) > 0.4 ||
      flowY !== 0 || flowVY !== 0 || slabs.length;
    raf = moving ? requestAnimationFrame(frame) : null;
    if (!raf) lastFrame = 0;
  }
  function kick() { if (!raf) { lastFrame = 0; raf = requestAnimationFrame(frame); } }

  /* ---------- Wake ripples + droplets (capped) ---------- */
  var wakeCount = 0, lastWake = 0, lastWakeX = -999, lastWakeY = -999, travel = 0;
  function spawnWake(x, y, big) {
    if (wakeCount > 26) return;
    var ring = document.createElement("span");
    ring.className = "wake-ring";
    var size = big ? 190 : 90 + Math.min(90, pointerSpeed * 90);
    ring.style.width = ring.style.height = size + "px";
    ring.style.left = x + "px"; ring.style.top = y + "px";
    wakeLayer.appendChild(ring); wakeCount++;
    if (big) {
      var r2 = document.createElement("span");
      r2.className = "wake-ring r2";
      r2.style.width = r2.style.height = (size * 1.7) + "px";
      r2.style.left = x + "px"; r2.style.top = y + "px";
      wakeLayer.appendChild(r2); wakeCount++;
      setTimeout(function () { r2.remove(); wakeCount--; }, 1700);
    }
    setTimeout(function () { ring.remove(); wakeCount--; }, 1250);
    if (!big && Math.random() < 0.5 && wakeCount <= 26) {
      var drop = document.createElement("span");
      drop.className = "wake-drop";
      var ds = 5 + Math.random() * 9;
      drop.style.width = drop.style.height = ds + "px";
      drop.style.left = (x + (Math.random() - 0.5) * 46) + "px";
      drop.style.top = (y + (Math.random() - 0.5) * 30) + "px";
      wakeLayer.appendChild(drop); wakeCount++;
      setTimeout(function () { drop.remove(); wakeCount--; }, 950);
    }
  }

  function spawnTrail(x, y, speed, dx, dy) {
    if (!trailPool.length) return;
    var el = trailPool[trailIdx++ % trailPool.length];
    var size = 10 + Math.min(18, speed * 11) + Math.random() * 5;
    el.style.width = el.style.height = size.toFixed(0) + "px";
    el.style.left = x + "px"; el.style.top = y + "px";
    if (el.getAnimations) el.getAnimations().forEach(function (a) { a.cancel(); });
    var drift = 10 + speed * 14;
    el.animate([
      { transform: "translate(-50%,-50%) scale(1)", opacity: 0.98 },
      { transform: "translate(calc(-50% + " + (-dx * drift).toFixed(0) +
          "px),calc(-50% + " + (-dy * drift - 16).toFixed(0) +
          "px)) scale(0.25)", opacity: 0 }
    ], { duration: 1600 + Math.random() * 700, easing: "cubic-bezier(.2,.7,.3,1)" });
  }

  function onMove(e) {
    cx = e.clientX; cy = e.clientY;
    tx = (cx / innerWidth - 0.5) * 2;
    ty = (cy / innerHeight - 0.5) * 2;
    setVar("--cursor-x", cx + "px");
    setVar("--cursor-y", cy + "px");
    var now = performance.now();
    var dist = Math.hypot(cx - lastX, cy - lastY);
    var dtms = Math.max(1, now - lastT);
    pointerSpeed = pointerSpeed * 0.6 + (dist / dtms) * 0.4;
    /* Every motion stirs the surface; fast motion stirs it hard. */
    refractEnergy = Math.min(2.6,
      refractEnergy + Math.min(0.34, dist / dtms * 0.16));
    curVX = curVX * 0.65 + ((cx - lastX) / dtms * 16.667) * 0.35;
    curVY = curVY * 0.65 + ((cy - lastY) / dtms * 16.667) * 0.35;
    lastX = cx; lastY = cy; lastT = now;
    /* Shed wake by distance travelled: any mouse motion through the
       water leaves ripples, faster motion leaves them denser. */
    lastMoveT = now;
    if (!coarse) {
      if (!dropSeen) {
        dropSeen = true; dropX = cx; dropY = cy;
        lastTrailX = cx; lastTrailY = cy;
        root.classList.add("has-drop-cursor");
        droplet.classList.add("seen");
      }
      /* Continuous trail: interpolate beads along the travelled segment
         so even a fast flick leaves an unbroken stream in the water. */
      var seg = Math.hypot(cx - lastTrailX, cy - lastTrailY);
      if (seg >= 15) {
        var steps = Math.min(14, Math.floor(seg / 15));
        var ux = (cx - lastTrailX) / seg, uy = (cy - lastTrailY) / seg;
        for (var si = 1; si <= steps; si++) {
          spawnTrail(lastTrailX + ux * 15 * si, lastTrailY + uy * 15 * si,
            pointerSpeed, ux, uy);
        }
        lastTrailX += ux * 15 * steps; lastTrailY += uy * 15 * steps;
      }
    }
    travel += dist;
    if (!coarse && travel > 110 && now - lastWake > 80 &&
        Math.hypot(cx - lastWakeX, cy - lastWakeY) > 30) {
      spawnWake(cx, cy, false);
      travel = 0;
      lastWake = now; lastWakeX = cx; lastWakeY = cy;
    }
    kick();
  }
  window.addEventListener("pointermove", onMove, { passive: true });
  window.addEventListener("pointerdown", function (e) {
    spawnWake(e.clientX, e.clientY, true);
    refractEnergy = Math.min(3.2, refractEnergy + 1.5); /* splash */
    typeVel += 0.55; /* press splashes the type surface too */
    cx = e.clientX; cy = e.clientY; kick();
  }, { passive: true });
  if (!coarse) {
    window.addEventListener("pointerdown", function () {
      dropScaleT = 0.72; droplet.classList.add("is-down");
    }, { passive: true });
    window.addEventListener("pointerup", function () {
      droplet.classList.remove("is-down");
      dropScaleT = droplet.classList.contains("is-link") ? 1.65 :
        droplet.classList.contains("is-text") ? 0.55 : 1;
      spawnWake(cx, cy, false); /* release splash */
    }, { passive: true });
    document.addEventListener("pointerover", function (e) {
      var t = e.target;
      var isText = !!(t.closest && t.closest("input,textarea,select"));
      var isLink = !isText && !!(t.closest && t.closest(
        "a,button,.arch-stage,.sample-chip,[role='tab'],label"));
      droplet.classList.toggle("is-text", isText);
      droplet.classList.toggle("is-link", isLink);
      if (!droplet.classList.contains("is-down")) {
        dropScaleT = isText ? 0.55 : isLink ? 1.65 : 1;
      }
    }, { passive: true });
    document.documentElement.addEventListener("mouseleave", function () {
      droplet.classList.remove("seen");
      cx = cy = -9999; curVX = curVY = 0; /* floaters settle home */
      kick();
    });
    document.documentElement.addEventListener("mouseenter", function (e) {
      if (dropSeen) { droplet.classList.add("seen"); spawnWake(e.clientX, e.clientY, false); }
    });
  }

  /* ---------- Scroll = water depth + current (WATER v6) ---------- */
  var scrollTick = false;
  window.addEventListener("scroll", function () {
    /* Impulse the current spring from real scroll travel. Clamped
       so an anchor jump reads as a strong flow, not a teleport
       fling; the flow also stirs the refraction surface. */
    var delta = scrollY - lastScrollY;
    lastScrollY = scrollY;
    if (delta) {
      flowVY = Math.max(-2.6, Math.min(2.6,
        flowVY + Math.max(-260, Math.min(260, delta)) * 0.014));
      refractEnergy = Math.min(2.6,
        refractEnergy + Math.min(0.45, Math.abs(delta) / 700));
      kick();
    }
    if (scrollTick) return; scrollTick = true;
    requestAnimationFrame(function () {
      var max = document.documentElement.scrollHeight - innerHeight;
      setVar("--depth", (max > 0 ? Math.min(1, scrollY / max) : 0).toFixed(4));
      scrollTick = false;
    });
  }, { passive: true });

  /* ---------- Panel tilt + sheen tracking, spring return ---------- */
  var tiltEls = document.querySelectorAll(
    ".hero-play, .card, .arch-stage, .stat-chip, .hero-hops div, .lattice-panel");
  tiltEls.forEach(function (el) {
    el.classList.add("tilt");
    el.addEventListener("pointermove", function (e) {
      var r = el.getBoundingClientRect();
      var mx = (e.clientX - r.left) / r.width, my = (e.clientY - r.top) / r.height;
      el.style.setProperty("--mx", (mx * 100).toFixed(1) + "%");
      el.style.setProperty("--my", (my * 100).toFixed(1) + "%");
      if (!coarse) {
        var max = el.classList.contains("hero-play") ? 4.2 :
          el.classList.contains("stat-chip") ? 7 : 5.5;
        el.style.transition = "transform .18s ease-out";
        el.style.transform = "perspective(1100px) rotateX(" + ((0.5 - my) * max).toFixed(2) +
          "deg) rotateY(" + ((mx - 0.5) * max).toFixed(2) + "deg) translateY(-3px) scale(1.006)";
      }
    }, { passive: true });
    el.addEventListener("pointerleave", function () {
      el.style.transition = "transform .7s cubic-bezier(.2,1.5,.3,1)";
      el.style.transform = "";
      el.style.setProperty("--mx", "50%"); el.style.setProperty("--my", "50%");
    });
  });
  /* Sheen tracking on smaller glass too */
  document.querySelectorAll(".topbar-inner, .primary-btn, .ghost-btn, .sample-chip, .chat-toggle, .github-btn")
    .forEach(function (el) {
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect();
        el.style.setProperty("--mx", (((e.clientX - r.left) / r.width) * 100).toFixed(1) + "%");
        el.style.setProperty("--my", (((e.clientY - r.top) / r.height) * 100).toFixed(1) + "%");
      }, { passive: true });
    });

  /* ---------- Magnetic jelly buttons ---------- */
  var jellyEls = document.querySelectorAll(
    ".primary-btn, .ghost-btn, .sample-chip, .chat-chip, .theme-choice, .hop-btn, .seg-btn, .hop-tab, .github-btn, .chat-toggle");
  jellyEls.forEach(function (el) {
    if (!coarse) {
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect();
        var dx = (e.clientX - r.left - r.width / 2) * 0.16;
        var dy = (e.clientY - r.top - r.height / 2) * 0.26;
        el.style.transform = "translate(" + dx.toFixed(1) + "px," + dy.toFixed(1) + "px)";
      }, { passive: true });
      el.addEventListener("pointerleave", function () {
        el.style.transition = "transform .55s cubic-bezier(.2,1.6,.3,1)";
        el.style.transform = "";
        setTimeout(function () { el.style.transition = ""; }, 580);
      });
    }
    el.addEventListener("pointerdown", function () {
      el.classList.remove("jelly"); void el.offsetWidth; el.classList.add("jelly");
    }, { passive: true });
  });

  /* ---------- Liquid vessels (WATER v8) ----------
   * Delegated, so dynamically rendered What If fields are vessels
   * too. Pointer position feeds the in-field caustic pool; typing
   * marks the field filled (level stays up), restarts the stir
   * churn, and nudges the page refraction so the whole surface
   * feels the keystrokes. Focus is a small splash. */
  var FIELD_SEL = "textarea,input[type='text'],select,.chat-form input";
  function syncFilled(el) {
    el.classList.toggle("is-filled", !!(el.value && el.value.trim()));
  }
  document.querySelectorAll(FIELD_SEL).forEach(syncFilled);
  setTimeout(function () {
    document.querySelectorAll(FIELD_SEL).forEach(syncFilled);
  }, 1800); /* after async sample story fills the playground */
  document.addEventListener("pointermove", function (e) {
    var el = e.target.closest && e.target.closest(FIELD_SEL);
    if (!el) return;
    var r = el.getBoundingClientRect();
    el.style.setProperty("--mx",
      (((e.clientX - r.left) / r.width) * 100).toFixed(1) + "%");
    el.style.setProperty("--my",
      (((e.clientY - r.top) / r.height) * 100).toFixed(1) + "%");
  }, { passive: true });
  document.addEventListener("input", function (e) {
    var el = e.target.closest && e.target.closest(FIELD_SEL);
    if (!el) return;
    syncFilled(el);
    el.classList.remove("is-stirring"); void el.offsetWidth;
    el.classList.add("is-stirring");
    refractEnergy = Math.min(2.6, refractEnergy + 0.09);
    kick();
  }, { passive: true });
  document.addEventListener("change", function (e) {
    var el = e.target.closest && e.target.closest(FIELD_SEL);
    if (el) syncFilled(el);
  }, { passive: true });
  document.addEventListener("focusin", function (e) {
    if (e.target.closest && e.target.closest(FIELD_SEL)) {
      refractEnergy = Math.min(2.6, refractEnergy + 0.3);
      kick();
    }
  }, { passive: true });

  kick(); /* start slab bob + settle */
})();
