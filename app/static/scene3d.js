/* 3D neural network visual, Three.js.
 *
 * One center node is the question vector. Every other node is one memory
 * sentence. The line to a sentence and the size and glow of its node are
 * driven by the proposed model's REAL attention weight for that sentence
 * in the selected hop, returned by /api/predict for the story the user
 * just ran. Before the first run, a clearly labelled preview animation
 * is shown instead.
 */
(function () {
  var container = null;
  var renderer = null, scene = null, camera = null, group = null;
  var centerNode = null;
  var nodes = [];        // {mesh, sprite, line, lineMat, cur: {s, o, g}, tgt: {s, o, g}}
  var hopAttentions = null;  // [hop][sentence] real weights, or null in preview
  var currentHop = 2;
  var previewPhase = 0;
  var sentenceCount = 0;

  /* One palette per theme, matched to the Stitch tokens: the primary
   * navy is the only hue (the top sentence is the largest, brightest
   * node, exactly like the Stitch lattice drawing), and the fog color
   * equals the lattice panel surface so the scene blends into the
   * panel in both themes. */
  var PALETTES = {
    light: {
      dim: 0xC3CFE0, hot: 0x1F4E9C, top: 0x1F4E9C,
      center: 0x1F4E9C, centerEmissive: 0x0A1E3F, ring: 0x1F4E9C,
      fog: 0xFFFFFF, label: "rgba(20,22,26,0.92)",
      ambient: 0xFFFFFF, ambientI: 0.95, key: 0xDCE8FA, keyI: 0.7,
      fill: 0xB9CBE8, fillI: 0.5, line: 0x1F4E9C
    },
    dark: {
      dim: 0x33455F, hot: 0xAEC6FF, top: 0xAEC6FF,
      center: 0xAEC6FF, centerEmissive: 0x1F4E9C, ring: 0xAEC6FF,
      fog: 0x181A20, label: "rgba(232,234,240,0.92)",
      ambient: 0x8899BB, ambientI: 0.75, key: 0xAEC6FF, keyI: 1.0,
      fill: 0x5B7FB8, fillI: 0.6, line: 0xAEC6FF
    }
  };
  var theme = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  var DIM = new THREE.Color(PALETTES[theme].dim);
  var HOT = new THREE.Color(PALETTES[theme].hot);
  var TOP = new THREE.Color(PALETTES[theme].top);
  var centerMat = null, ringMat = null, ambientLight = null, keyLight = null, fillLight = null;

  function makeLabelTexture(text) {
    var c = document.createElement("canvas");
    c.width = 96; c.height = 96;
    var ctx = c.getContext("2d");
    ctx.font = "500 52px 'Spline Sans Mono', monospace";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillStyle = PALETTES[theme].label;
    ctx.fillText(text, 48, 50);
    return new THREE.CanvasTexture(c);
  }

  function makeLabel(text) {
    var mat = new THREE.SpriteMaterial({ map: makeLabelTexture(text), transparent: true, depthWrite: false });
    var sprite = new THREE.Sprite(mat);
    sprite.scale.set(1.15, 1.15, 1);
    return sprite;
  }

  function applyTheme(next) {
    theme = next === "dark" ? "dark" : "light";
    var pal = PALETTES[theme];
    DIM.setHex(pal.dim);
    HOT.setHex(pal.hot);
    TOP.setHex(pal.top);
    if (scene) scene.fog.color.setHex(pal.fog);
    if (centerMat) {
      centerMat.color.setHex(pal.center);
      centerMat.emissive.setHex(pal.centerEmissive);
    }
    if (ringMat) ringMat.color.setHex(pal.ring);
    if (ambientLight) { ambientLight.color.setHex(pal.ambient); ambientLight.intensity = pal.ambientI; }
    if (keyLight) { keyLight.color.setHex(pal.key); keyLight.intensity = pal.keyI; }
    if (fillLight) { fillLight.color.setHex(pal.fill); fillLight.intensity = pal.fillI; }
    for (var i = 0; i < nodes.length; i++) {
      var n = nodes[i];
      n.lineMat.color.setHex(pal.line);
      var old = n.sprite.material.map;
      n.sprite.material.map = makeLabelTexture(String(i + 1));
      n.sprite.material.needsUpdate = true;
      if (old) old.dispose();
    }
  }

  function buildNodes(count) {
    for (var i = 0; i < nodes.length; i++) {
      group.remove(nodes[i].mesh); group.remove(nodes[i].line); group.remove(nodes[i].sprite);
      nodes[i].mesh.geometry.dispose();
      nodes[i].line.geometry.dispose();
    }
    nodes = [];
    sentenceCount = count;
    var geo = new THREE.SphereGeometry(0.3, 20, 20);
    for (var j = 0; j < count; j++) {
      // Fibonacci sphere: even spread, no clumps.
      var y = 1 - (j / Math.max(1, count - 1)) * 2;
      var radius = Math.sqrt(Math.max(0, 1 - y * y));
      var theta = j * 2.399963;
      var pos = new THREE.Vector3(
        Math.cos(theta) * radius * 9.6, y * 9.6, Math.sin(theta) * radius * 9.6
      );
      var mat = new THREE.MeshStandardMaterial({ color: DIM.clone(), roughness: 0.35, metalness: 0.1 });
      var mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(pos);
      var sprite = makeLabel(String(j + 1));
      sprite.position.copy(pos).multiplyScalar(1.13);
      var lineGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), pos]);
      var lineMat = new THREE.LineBasicMaterial({ color: PALETTES[theme].line, transparent: true, opacity: 0.05 });
      var line = new THREE.Line(lineGeo, lineMat);
      group.add(mesh); group.add(sprite); group.add(line);
      nodes.push({
        mesh: mesh, sprite: sprite, line: line, lineMat: lineMat,
        cur: { s: 0.6, o: 0.05, g: 0 }, tgt: { s: 0.6, o: 0.05, g: 0 }
      });
    }
  }

  function applyWeights(weights) {
    if (!weights) return;
    var maxW = 0;
    for (var i = 0; i < nodes.length; i++) maxW = Math.max(maxW, weights[i] || 0);
    for (var j = 0; j < nodes.length; j++) {
      var w = weights[j] || 0;
      nodes[j].tgt.s = 0.55 + w * 2.6;
      nodes[j].tgt.o = 0.03 + w * 0.92;
      nodes[j].tgt.g = maxW > 0 ? w / maxW : 0;
    }
  }

  function animate() {
    requestAnimationFrame(animate);
    if (!renderer) return;
    var t = performance.now() * 0.001;
    group.rotation.y = t * 0.07;
    group.rotation.x = Math.sin(t * 0.21) * 0.08;
    if (centerNode) {
      var pulse = 1 + Math.sin(t * 2.1) * 0.05;
      centerNode.scale.set(pulse, pulse, pulse);
    }
    if (!hopAttentions) {
      // Preview: a soft moving wave, clearly labelled as a preview.
      previewPhase += 0.012;
      var w = [];
      for (var i = 0; i < sentenceCount; i++) {
        w.push(0.12 + 0.10 * Math.sin(previewPhase + i * 0.9));
      }
      applyWeights(w);
    }
    for (var j = 0; j < nodes.length; j++) {
      var n = nodes[j];
      n.cur.s += (n.tgt.s - n.cur.s) * 0.08;
      n.cur.o += (n.tgt.o - n.cur.o) * 0.08;
      n.cur.g += (n.tgt.g - n.cur.g) * 0.08;
      n.mesh.scale.set(n.cur.s, n.cur.s, n.cur.s);
      var col = DIM.clone().lerp(HOT, Math.min(1, n.cur.g));
      if (n.cur.g > 0.97) col.lerp(TOP, 0.55);
      n.mesh.material.color.copy(col);
      n.mesh.material.emissive = col.clone().multiplyScalar(0.35 * n.cur.g);
      n.lineMat.opacity = n.cur.o;
    }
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
    scene.fog = new THREE.FogExp2(pal.fog, 0.012);
    camera = new THREE.PerspectiveCamera(46, 1, 0.1, 200);
    camera.position.set(0, 2.5, 24);
    camera.lookAt(0, 0, 0);
    group = new THREE.Group();
    scene.add(group);
    ambientLight = new THREE.AmbientLight(pal.ambient, pal.ambientI);
    scene.add(ambientLight);
    keyLight = new THREE.PointLight(pal.key, pal.keyI, 90);
    keyLight.position.set(10, 12, 14);
    scene.add(keyLight);
    fillLight = new THREE.PointLight(pal.fill, pal.fillI, 90);
    fillLight.position.set(-12, -6, -10);
    scene.add(fillLight);
    centerMat = new THREE.MeshStandardMaterial({
      color: pal.center, roughness: 0.25, metalness: 0.2, emissive: pal.centerEmissive
    });
    centerNode = new THREE.Mesh(new THREE.IcosahedronGeometry(1.15, 1), centerMat);
    group.add(centerNode);
    ringMat = new THREE.MeshBasicMaterial({ color: pal.ring, transparent: true, opacity: 0.5 });
    var ring = new THREE.Mesh(new THREE.TorusGeometry(1.8, 0.035, 10, 60), ringMat);
    ring.rotation.x = Math.PI / 2.4;
    group.add(ring);
    buildNodes(14);
    resize();
    window.addEventListener("resize", resize);
    if (window.ResizeObserver) new ResizeObserver(resize).observe(container);
    animate();
  }

  window.Scene3D = {
    init: init,
    /* sentences: array of story sentences. hopAttentions: [hop][sentence]. */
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
    clearAttention: function () {
      hopAttentions = null;
    },
    setTheme: function (next) {
      applyTheme(next);
    }
  };

  window.addEventListener("themechange", function (ev) {
    applyTheme(ev.detail && ev.detail.theme);
  });
})();
