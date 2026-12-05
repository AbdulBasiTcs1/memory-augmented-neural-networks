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

  var DIM = new THREE.Color(0x2c4a73);
  var HOT = new THREE.Color(0x22d3ee);
  var TOP = new THREE.Color(0x34d399);

  function makeLabel(text) {
    var c = document.createElement("canvas");
    c.width = 96; c.height = 96;
    var ctx = c.getContext("2d");
    ctx.font = "bold 52px Segoe UI, Arial";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(232,238,247,0.95)";
    ctx.fillText(text, 48, 50);
    var tex = new THREE.CanvasTexture(c);
    var mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
    var sprite = new THREE.Sprite(mat);
    sprite.scale.set(1.15, 1.15, 1);
    return sprite;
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
      var lineMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.05 });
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
      container.innerHTML = "<p style='color:#9fb2c8;padding:16px'>The 3D view could not start on this device. The attention bars below show the same weights.</p>";
      return;
    }
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    container.appendChild(renderer.domElement);
    scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x070b14, 0.012);
    camera = new THREE.PerspectiveCamera(46, 1, 0.1, 200);
    camera.position.set(0, 2.5, 24);
    camera.lookAt(0, 0, 0);
    group = new THREE.Group();
    scene.add(group);
    scene.add(new THREE.AmbientLight(0x8899bb, 0.75));
    var key = new THREE.PointLight(0x22d3ee, 1.1, 90);
    key.position.set(10, 12, 14);
    scene.add(key);
    var fill = new THREE.PointLight(0xa78bfa, 0.7, 90);
    fill.position.set(-12, -6, -10);
    scene.add(fill);
    centerNode = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.15, 1),
      new THREE.MeshStandardMaterial({ color: 0xa78bfa, roughness: 0.25, metalness: 0.2, emissive: 0x2c1a56 })
    );
    group.add(centerNode);
    var ring = new THREE.Mesh(
      new THREE.TorusGeometry(1.8, 0.035, 10, 60),
      new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.5 })
    );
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
    }
  };
})();
