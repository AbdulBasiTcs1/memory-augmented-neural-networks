/* Locked A2 3D neuron core, Three.js.
 *
 * A translucent glass soma with a glowing nucleus sits at the centre.
 * Dendrite/axon branches reach out to synapse nodes; every synapse node
 * is one memory sentence. Node size/glow, attention-path opacity and
 * travelling pulse strength are driven by the proposed model's REAL
 * attention weight for that sentence in the selected hop, returned by
 * /api/predict. Before the first run, a clearly labelled preview wave
 * is shown instead (the label lives in index.html / app.js).
 */
(function () {
  var container = null;
  var renderer = null, scene = null, camera = null, group = null;
  var soma = null, nucleus = null, somaMat = null, nucleusMat = null;
  var branchMat = null, bubbleMat = null;
  var ambientLight = null, keyLight = null, fillLight = null;
  var nodes = []; // {mesh, sprite, line, lineMat, pulse, pulseMat, curve, cur, tgt, phase}
  var hopAttentions = null;
  var currentHop = 2;
  var previewPhase = 0;
  var sentenceCount = 0;
  var reducedMotion = !!(window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  var PALETTES = {
    light: {
      dim: 0x6FA8B8, hot: 0x0891B2, top: 0x22D3EE,
      soma: 0xBFEFF7, nucleus: 0x0891B2, branch: 0x5FA8B8,
      fog: 0xDFF6F7, label: "rgba(7,59,69,0.95)",
      ambient: 0xFFFFFF, ambientI: 1.05, key: 0xCFFAFE, keyI: 1.15,
      fill: 0x7DD3FC, fillI: 0.65, line: 0x0891B2, bubble: 0xFFFFFF
    },
    dark: {
      dim: 0x1E4A5A, hot: 0x22D3EE, top: 0xA5F3FC,
      soma: 0x0E3A4A, nucleus: 0x22D3EE, branch: 0x2A7F96,
      fog: 0x03141B, label: "rgba(244,254,255,0.95)",
      ambient: 0x9ADBE8, ambientI: 0.8, key: 0x67E8F9, keyI: 1.5,
      fill: 0x0EA5C6, fillI: 0.85, line: 0x22D3EE, bubble: 0xA5F3FC
    }
  };
  var theme = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  var DIM = new THREE.Color(PALETTES[theme].dim);
  var HOT = new THREE.Color(PALETTES[theme].hot);
  var TOP = new THREE.Color(PALETTES[theme].top);

  function makeLabelTexture(text) {
    var c = document.createElement("canvas");
    c.width = 96; c.height = 96;
    var ctx = c.getContext("2d");
    ctx.font = "600 46px 'Spline Sans Mono', monospace";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillStyle = PALETTES[theme].label;
    ctx.fillText(text, 48, 50);
    return new THREE.CanvasTexture(c);
  }

  function makeLabel(text) {
    var mat = new THREE.SpriteMaterial({
      map: makeLabelTexture(text), transparent: true, depthWrite: false
    });
    var sprite = new THREE.Sprite(mat);
    sprite.scale.set(1.05, 1.05, 1);
    return sprite;
  }

  function applyTheme(next) {
    theme = next === "dark" ? "dark" : "light";
    var pal = PALETTES[theme];
    DIM.setHex(pal.dim); HOT.setHex(pal.hot); TOP.setHex(pal.top);
    if (scene) scene.fog.color.setHex(pal.fog);
    if (somaMat) somaMat.color.setHex(pal.soma);
    if (nucleusMat) {
      nucleusMat.color.setHex(pal.nucleus);
      nucleusMat.emissive.setHex(pal.nucleus);
    }
    if (branchMat) branchMat.color.setHex(pal.branch);
    if (bubbleMat) bubbleMat.color.setHex(pal.bubble);
    if (ambientLight) { ambientLight.color.setHex(pal.ambient); ambientLight.intensity = pal.ambientI; }
    if (keyLight) { keyLight.color.setHex(pal.key); keyLight.intensity = pal.keyI; }
    if (fillLight) { fillLight.color.setHex(pal.fill); fillLight.intensity = pal.fillI; }
    nodes.forEach(function (n, i) {
      n.lineMat.color.setHex(pal.line);
      n.pulseMat.color.setHex(pal.top);
      var old = n.sprite.material.map;
      n.sprite.material.map = makeLabelTexture(String(i + 1));
      n.sprite.material.needsUpdate = true;
      if (old) old.dispose();
    });
  }

  /* Decorative dendrites: tapered curved tubes from the soma. */
  function buildDendrites() {
    branchMat = new THREE.MeshStandardMaterial({
      color: PALETTES[theme].branch, roughness: 0.18, metalness: 0.05,
      transparent: true, opacity: 0.72, emissive: PALETTES[theme].branch,
      emissiveIntensity: 0.18
    });
    for (var i = 0; i < 14; i++) {
      var theta = (i / 14) * Math.PI * 2 + (i % 3) * 0.35;
      var y = Math.sin(i * 2.4) * 3.4;
      var end = new THREE.Vector3(Math.cos(theta) * 8.6, y, Math.sin(theta) * 5.2);
      var mid = end.clone().multiplyScalar(0.52);
      mid.y += Math.cos(i * 1.7) * 1.5;
      mid.x += Math.sin(i * 2.1) * 0.8;
      var curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0, 0, 0), mid, end
      );
      var tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 20, 0.075, 6, false), branchMat
      );
      group.add(tube);
      var tip = new THREE.Mesh(new THREE.SphereGeometry(0.17, 12, 12), branchMat);
      tip.position.copy(end);
      group.add(tip);
    }
  }

  function buildBubbles() {
    var count = 90;
    var positions = new Float32Array(count * 3);
    for (var i = 0; i < count; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 24;
      positions[i * 3 + 1] = (Math.random() - 0.5) * 15;
      positions[i * 3 + 2] = -4 - Math.random() * 7;
    }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    bubbleMat = new THREE.PointsMaterial({
      color: PALETTES[theme].bubble, size: 0.14, transparent: true,
      opacity: theme === "dark" ? 0.55 : 0.75, depthWrite: false
    });
    group.add(new THREE.Points(geo, bubbleMat));
  }

  function buildNodes(count) {
    nodes.forEach(function (n) {
      group.remove(n.mesh); group.remove(n.line);
      group.remove(n.sprite); group.remove(n.pulse);
      n.line.geometry.dispose();
      n.sprite.material.map.dispose(); n.sprite.material.dispose();
      n.mesh.material.dispose(); n.lineMat.dispose(); n.pulseMat.dispose();
    });
    nodes = [];
    sentenceCount = count;
    var geo = new THREE.SphereGeometry(0.34, 20, 20);
    var pulseGeo = new THREE.SphereGeometry(0.16, 12, 12);
    for (var j = 0; j < count; j++) {
      var y = 1 - (j / Math.max(1, count - 1)) * 2;
      var radius = Math.sqrt(Math.max(0, 1 - y * y));
      var theta = j * 2.399963;
      var pos = new THREE.Vector3(
        Math.cos(theta) * radius * 9.4, y * 6.4, Math.sin(theta) * radius * 5.4
      );
      var mat = new THREE.MeshStandardMaterial({
        color: DIM.clone(), roughness: 0.16, metalness: 0.05,
        transparent: true, opacity: 0.92
      });
      var mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(pos);
      var sprite = makeLabel(String(j + 1));
      sprite.position.copy(pos).multiplyScalar(1.14);
      /* Curved attention path from soma to synapse. */
      var mid = pos.clone().multiplyScalar(0.5);
      mid.y += Math.sin(j * 1.9) * 1.1;
      var curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0, 0, 0), mid, pos
      );
      var lineGeo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(24));
      var lineMat = new THREE.LineBasicMaterial({
        color: PALETTES[theme].line, transparent: true, opacity: 0.05
      });
      var line = new THREE.Line(lineGeo, lineMat);
      var pulseMat = new THREE.MeshBasicMaterial({
        color: PALETTES[theme].top, transparent: true, opacity: 0
      });
      var pulse = new THREE.Mesh(pulseGeo, pulseMat);
      group.add(mesh); group.add(sprite); group.add(line); group.add(pulse);
      nodes.push({
        mesh: mesh, sprite: sprite, line: line, lineMat: lineMat,
        pulse: pulse, pulseMat: pulseMat, curve: curve,
        phase: (j % 7) / 7,
        cur: { s: 0.6, o: 0.05, g: 0 }, tgt: { s: 0.6, o: 0.05, g: 0 }
      });
    }
  }

  function applyWeights(weights) {
    if (!weights) return;
    var maxW = 0;
    nodes.forEach(function (_, i) { maxW = Math.max(maxW, weights[i] || 0); });
    nodes.forEach(function (n, j) {
      var w = weights[j] || 0;
      n.tgt.s = 0.55 + w * 2.7;
      n.tgt.o = 0.03 + w * 0.94;
      n.tgt.g = maxW > 0 ? w / maxW : 0;
    });
  }

  function animate() {
    requestAnimationFrame(animate);
    if (!renderer) return;
    var t = performance.now() * 0.001;
    if (!reducedMotion) {
      group.rotation.y = Math.sin(t * 0.16) * 0.34;
      group.rotation.x = Math.sin(t * 0.21) * 0.06;
      group.position.y = Math.sin(t * 0.7) * 0.16;
    }
    if (nucleus && !reducedMotion) {
      var pulseScale = 1 + Math.sin(t * 2.1) * 0.06;
      nucleus.scale.set(pulseScale, pulseScale, pulseScale);
    }
    if (!hopAttentions && !reducedMotion) {
      previewPhase += 0.012;
      var w = [];
      for (var i = 0; i < sentenceCount; i++) {
        w.push(0.12 + 0.10 * Math.sin(previewPhase + i * 0.9));
      }
      applyWeights(w);
    }
    nodes.forEach(function (n) {
      var k = reducedMotion ? 0.35 : 0.08;
      n.cur.s += (n.tgt.s - n.cur.s) * k;
      n.cur.o += (n.tgt.o - n.cur.o) * k;
      n.cur.g += (n.tgt.g - n.cur.g) * k;
      n.mesh.scale.set(n.cur.s, n.cur.s, n.cur.s);
      var col = DIM.clone().lerp(HOT, Math.min(1, n.cur.g));
      if (n.cur.g > 0.97) col.lerp(TOP, 0.55);
      n.mesh.material.color.copy(col);
      n.mesh.material.emissive = col.clone().multiplyScalar(0.42 * n.cur.g);
      n.lineMat.opacity = n.cur.o;
      /* Pulse travels soma -> synapse; strength follows real attention. */
      var travel = reducedMotion ? 0.72 : ((t * 0.28 + n.phase) % 1);
      n.pulse.position.copy(n.curve.getPoint(travel));
      var ps = 0.35 + n.cur.g * 1.25;
      n.pulse.scale.set(ps, ps, ps);
      n.pulseMat.opacity = n.cur.g * 0.95;
    });
    renderer.render(scene, camera);
  }

  function resize() {
    if (!renderer || !container) return;
    var w = container.clientWidth, h = container.clientHeight;
    if (w === 0 || h === 0) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  function init(el) {
    container = el;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      container.innerHTML = "<p style='padding:16px;opacity:0.75'>The 3D view could not start on this device. The attention bars below show the same weights.</p>";
      return;
    }
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    renderer.setClearColor(0x000000, 0);
    container.appendChild(renderer.domElement);
    var pal = PALETTES[theme];
    scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(pal.fog, 0.010);
    camera = new THREE.PerspectiveCamera(46, 1, 0.1, 200);
    camera.position.set(0, 1.6, 24);
    camera.lookAt(0, 0, 0);
    group = new THREE.Group();
    scene.add(group);
    ambientLight = new THREE.AmbientLight(pal.ambient, pal.ambientI);
    scene.add(ambientLight);
    keyLight = new THREE.PointLight(pal.key, pal.keyI, 95);
    keyLight.position.set(10, 12, 14);
    scene.add(keyLight);
    fillLight = new THREE.PointLight(pal.fill, pal.fillI, 95);
    fillLight.position.set(-12, -6, -8);
    scene.add(fillLight);

    buildDendrites();
    buildBubbles();

    /* Glass soma + glowing nucleus. */
    somaMat = new THREE.MeshPhysicalMaterial({
      color: pal.soma, roughness: 0.08, metalness: 0.02,
      transparent: true, opacity: theme === "dark" ? 0.42 : 0.30,
      clearcoat: 1, clearcoatRoughness: 0.12
    });
    soma = new THREE.Mesh(new THREE.SphereGeometry(2.05, 40, 40), somaMat);
    group.add(soma);
    nucleusMat = new THREE.MeshStandardMaterial({
      color: pal.nucleus, roughness: 0.2, metalness: 0.1,
      emissive: pal.nucleus, emissiveIntensity: 0.85,
      transparent: true, opacity: 0.96
    });
    nucleus = new THREE.Mesh(new THREE.SphereGeometry(1.05, 32, 32), nucleusMat);
    group.add(nucleus);
    var haloMat = new THREE.MeshBasicMaterial({
      color: pal.top, transparent: true, opacity: 0.16, depthWrite: false
    });
    var halo = new THREE.Mesh(new THREE.SphereGeometry(2.45, 32, 32), haloMat);
    group.add(halo);

    buildNodes(14);
    if (reducedMotion) {
      var preview = [];
      for (var i = 0; i < sentenceCount; i++) preview.push(0.12);
      applyWeights(preview);
    }
    resize();
    window.addEventListener("resize", resize);
    if (window.ResizeObserver) new ResizeObserver(resize).observe(container);
    animate();
  }

  window.Scene3D = {
    init: init,
    setAttention: function (sentences, hops, hopIndex) {
      hopAttentions = hops;
      currentHop = hopIndex;
      if (sentences.length !== sentenceCount) buildNodes(sentences.length);
      applyWeights(hops[hopIndex]);
      resize();
    },
    setHop: function (hopIndex) {
      currentHop = hopIndex;
      if (hopAttentions) applyWeights(hopAttentions[hopIndex]);
    },
    clearAttention: function () { hopAttentions = null; },
    setTheme: function (next) { applyTheme(next); }
  };

  window.addEventListener("themechange", function (ev) {
    applyTheme(ev.detail && ev.detail.theme);
    if (somaMat) somaMat.opacity = theme === "dark" ? 0.42 : 0.30;
  });
})();
