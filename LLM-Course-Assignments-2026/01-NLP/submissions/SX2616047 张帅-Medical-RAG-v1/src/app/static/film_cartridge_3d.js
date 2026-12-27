/**
 * Three.js 右下方嵌入式 3D 医疗光学胶片出片口（Recessed Optical Cartridge Dispenser）
 * 特性：
 * 1. 程序化摄影棚柔光环境贴图（PMREMGenerator），赋予拉丝铝合金、镀铬滚轴与蓝宝石玻璃真实高光
 * 2. 微俯视近景特写取景：机身下半部自然沉入视口底边裁切，仅露出斜切机头、导片槽、防漏光毛毡唇口、
 *    双镀铬滚花滚轴、内腔扫描光栅、动态曝光计数窗（CanvasTexture）与微米沉头螺丝
 * 3. 移除独立 3D 假舌片，暴露 getSlotMetrics() 精确投影狭缝像素坐标，实现 DOM 胶片卡片物理咬合吐片
 */

import * as THREE from "/static/vendor/three.module.min.js";

function createBrushedMetalMaps() {
  const w = 512;
  const h = 512;

  const bumpCanvas = document.createElement("canvas");
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bCtx = bumpCanvas.getContext("2d");
  bCtx.fillStyle = "#c8c4bc";
  bCtx.fillRect(0, 0, w, h);

  const roughCanvas = document.createElement("canvas");
  roughCanvas.width = w;
  roughCanvas.height = h;
  const rCtx = roughCanvas.getContext("2d");
  rCtx.fillStyle = "#525252";
  rCtx.fillRect(0, 0, w, h);

  for (let y = 0; y < h; y += 1) {
    const base = 186 + Math.floor(Math.random() * 44);
    bCtx.fillStyle = `rgb(${base},${base - 2},${base - 5})`;
    bCtx.fillRect(0, y, w, 1);

    const rVal = 66 + Math.floor(Math.random() * 48);
    rCtx.fillStyle = `rgb(${rVal},${rVal},${rVal})`;
    rCtx.fillRect(0, y, w, 1);
  }

  // 叠加少量微米级水平拉丝细痕
  for (let i = 0; i < 420; i += 1) {
    const x = Math.random() * w;
    const y = Math.random() * h;
    const len = 30 + Math.random() * 140;
    const alpha = 0.08 + Math.random() * 0.14;
    bCtx.fillStyle = Math.random() > 0.5 ? `rgba(255,255,255,${alpha})` : `rgba(120,115,108,${alpha})`;
    bCtx.fillRect(x, y, len, 1);
  }

  const bumpTex = new THREE.CanvasTexture(bumpCanvas);
  bumpTex.wrapS = THREE.RepeatWrapping;
  bumpTex.wrapT = THREE.RepeatWrapping;
  bumpTex.repeat.set(2, 2);

  const roughTex = new THREE.CanvasTexture(roughCanvas);
  roughTex.wrapS = THREE.RepeatWrapping;
  roughTex.wrapT = THREE.RepeatWrapping;
  roughTex.repeat.set(2, 2);

  return { bumpTex, roughTex };
}

function createNameplateTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 768;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#22262c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // 细微边框刻线
  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 10, canvas.width - 20, canvas.height - 20);

  // 左侧青色医疗光学徽标色块
  ctx.fillStyle = "#0f766e";
  ctx.fillRect(26, 36, 12, 56);
  ctx.fillStyle = "#14b8a6";
  ctx.fillRect(44, 36, 4, 56);

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 28px 'JetBrains Mono', Menlo, Monaco, monospace";
  ctx.textBaseline = "middle";
  ctx.fillText("CMED-70MM // EVIDENCE DISPENSER", 68, 52);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 18px 'JetBrains Mono', Menlo, Monaco, monospace";
  ctx.fillText("OPTICAL ARCHIVE · ISO 400 · AUTO-FEED", 68, 86);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function createRoundedRectShape(width, height, radius) {
  const x = -width / 2;
  const y = -height / 2;
  const r = Math.min(radius, width / 2, height / 2);
  const shape = new THREE.Shape();
  shape.moveTo(x + r, y);
  shape.lineTo(x + width - r, y);
  shape.quadraticCurveTo(x + width, y, x + width, y + r);
  shape.lineTo(x + width, y + height - r);
  shape.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  shape.lineTo(x + r, y + height);
  shape.quadraticCurveTo(x, y + height, x, y + height - r);
  shape.lineTo(x, y + r);
  shape.quadraticCurveTo(x, y, x + r, y);
  return shape;
}

export class FilmCartridge3D {
  /**
   * @param {HTMLCanvasElement} canvas
   */
  constructor(canvas) {
    this.canvas = canvas;
    this.state = "idle"; // idle | scanning | ejecting | refused
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.envRenderTarget = null;

    this.cartridgeGroup = null;
    this.knobGroup = null;
    this.rollerFront = null;
    this.rollerBack = null;
    this.ledMat = null;
    this.ledLight = null;
    this.slotGlowMat = null;
    this.slotGlowLight = null;

    this.counterCanvas = null;
    this.counterCtx = null;
    this.counterTex = null;
    this.frameCountText = "EXP 00";
    this.counterRefused = false;

    this.slotCenterAnchor = null;
    this.slotLeftAnchor = null;
    this.slotRightAnchor = null;

    this.pointer = { x: 0, y: 0 };
    this.rotSmooth = { x: 0, y: 0 };
    this.ejectAnim = 0.0;
    this.shakeTimer = 0.0;
    this.pulseAmount = 0.0;

    this.canvasWidth = 460;
    this.canvasHeight = 160;
    this._isHidden = false;
    this._rafId = null;
    this._lastTs = performance.now();
    this._startTs = this._lastTs;
    this._resizeObserver = null;

    this._init();
  }

  _init() {
    if (!this.canvas) return;
    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
      });
    } catch (err) {
      this.canvas.classList.add("webgl-fallback");
      return;
    }

    this.renderer.setClearColor(0x000000, 0);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(27, 3.0, 0.1, 80);
    this._applyCameraFraming(3.0);

    this._setupEnvironment();
    this._setupLights();
    this._buildCartridge();
    this._setupEvents();
    this._resize();
    this._startLoop();
  }

  _setupEnvironment() {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    pmrem.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0xece8df);

    const topSoftbox = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 6),
      new THREE.MeshBasicMaterial({ color: 0xfffdf7 })
    );
    topSoftbox.position.set(0, 5.2, 1.0);
    topSoftbox.rotation.x = Math.PI / 2;
    envScene.add(topSoftbox);

    const leftCyanStrip = new THREE.Mesh(
      new THREE.PlaneGeometry(3.2, 6),
      new THREE.MeshBasicMaterial({ color: 0x99f6e4 })
    );
    leftCyanStrip.position.set(-5.8, 1.6, 1.2);
    leftCyanStrip.rotation.y = Math.PI / 2;
    envScene.add(leftCyanStrip);

    const rightWarmStrip = new THREE.Mesh(
      new THREE.PlaneGeometry(3.5, 6),
      new THREE.MeshBasicMaterial({ color: 0xfef3c7 })
    );
    rightWarmStrip.position.set(5.8, 1.8, 1.5);
    rightWarmStrip.rotation.y = -Math.PI / 2;
    envScene.add(rightWarmStrip);

    const darkFloor = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.MeshBasicMaterial({ color: 0x262930 })
    );
    darkFloor.position.set(0, -4.5, 0);
    darkFloor.rotation.x = -Math.PI / 2;
    envScene.add(darkFloor);

    this.envRenderTarget = pmrem.fromScene(envScene, 0.04);
    this.scene.environment = this.envRenderTarget.texture;
    this.scene.environmentIntensity = 0.85;

    envScene.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
    });
    pmrem.dispose();
  }

  _setupLights() {
    const hemi = new THREE.HemisphereLight(0xfffdf8, 0xd4cfc5, 1.25);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfffaf0, 2.05);
    key.position.set(2.8, 5.2, 4.2);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 1;
    key.shadow.camera.far = 16;
    key.shadow.camera.left = -4;
    key.shadow.camera.right = 4;
    key.shadow.camera.top = 4;
    key.shadow.camera.bottom = -4;
    key.shadow.bias = -0.0005;
    this.scene.add(key);

    const rimCyan = new THREE.DirectionalLight(0x99f6e4, 0.9);
    rimCyan.position.set(-4.2, 2.4, -2.5);
    this.scene.add(rimCyan);

    const fillWarm = new THREE.DirectionalLight(0xfef3c7, 0.55);
    fillWarm.position.set(2.2, 0.4, 3.6);
    this.scene.add(fillWarm);
  }

  _buildCartridge() {
    const { bumpTex, roughTex } = createBrushedMetalMaps();
    const nameplateTex = createNameplateTexture();

    const root = new THREE.Group();
    this.cartridgeGroup = root;

    const aluminumMat = new THREE.MeshStandardMaterial({
      color: 0xe3dfd6,
      roughness: 0.34,
      metalness: 0.78,
      bumpMap: bumpTex,
      bumpScale: 0.007,
      roughnessMap: roughTex,
    });

    const frontBezelMat = new THREE.MeshStandardMaterial({
      color: 0xd6d1c7,
      roughness: 0.38,
      metalness: 0.72,
      bumpMap: bumpTex,
      bumpScale: 0.005,
    });

    const anodizedDarkMat = new THREE.MeshStandardMaterial({
      color: 0x262a31,
      roughness: 0.44,
      metalness: 0.46,
    });

    const chromeMat = new THREE.MeshStandardMaterial({
      color: 0xe4e4e7,
      roughness: 0.14,
      metalness: 0.95,
    });

    const feltMat = new THREE.MeshStandardMaterial({
      color: 0x0b0d11,
      roughness: 0.96,
      metalness: 0.02,
    });

    const gripMat = new THREE.MeshStandardMaterial({
      color: 0x1f2328,
      roughness: 0.86,
      metalness: 0.06,
    });

    // 1. CNC 倒角拉丝铝合金主机身（下半部分延伸至画布底边之外形成嵌入式特写）
    const bodyShape = createRoundedRectShape(4.65, 3.20, 0.22);
    const bodyGeo = new THREE.ExtrudeGeometry(bodyShape, {
      depth: 1.56,
      bevelEnabled: true,
      bevelThickness: 0.09,
      bevelSize: 0.08,
      bevelSegments: 5,
      curveSegments: 16,
    });
    bodyGeo.center();
    const bodyMesh = new THREE.Mesh(bodyGeo, aluminumMat);
    bodyMesh.position.set(0, -0.78, 0);
    bodyMesh.castShadow = true;
    bodyMesh.receiveShadow = true;
    root.add(bodyMesh);

    // 2. 顶部双段式阳极氧化压板，夹出深邃真实的出片狭缝通道（z = 0.14）
    const rearCowlShape = createRoundedRectShape(4.12, 0.74, 0.09);
    const rearCowlGeo = new THREE.ExtrudeGeometry(rearCowlShape, {
      depth: 0.12,
      bevelEnabled: true,
      bevelThickness: 0.025,
      bevelSize: 0.025,
      bevelSegments: 3,
    });
    rearCowlGeo.center();
    const rearCowl = new THREE.Mesh(rearCowlGeo, anodizedDarkMat);
    rearCowl.rotation.x = Math.PI / 2;
    rearCowl.position.set(0, 0.87, -0.44);
    rearCowl.castShadow = true;
    rearCowl.receiveShadow = true;
    root.add(rearCowl);

    // 顶部后护板丝印铭牌
    const nameplate = new THREE.Mesh(
      new THREE.PlaneGeometry(2.5, 0.36),
      new THREE.MeshStandardMaterial({
        map: nameplateTex,
        roughness: 0.42,
        metalness: 0.25,
      })
    );
    nameplate.rotation.x = -Math.PI / 2;
    nameplate.position.set(-0.32, 0.96, -0.44);
    root.add(nameplate);

    // 顶部前导唇压条（略低，便于俯视看清狭缝与双滚轴）
    const frontLipShape = createRoundedRectShape(4.12, 0.44, 0.08);
    const frontLipGeo = new THREE.ExtrudeGeometry(frontLipShape, {
      depth: 0.09,
      bevelEnabled: true,
      bevelThickness: 0.022,
      bevelSize: 0.022,
      bevelSegments: 3,
    });
    frontLipGeo.center();
    const frontLip = new THREE.Mesh(frontLipGeo, frontBezelMat);
    frontLip.rotation.x = Math.PI / 2;
    frontLip.position.set(0, 0.84, 0.56);
    frontLip.castShadow = true;
    frontLip.receiveShadow = true;
    root.add(frontLip);

    // 3. 出片狭缝内腔、防漏光毛毡唇口、双镀铬滚轴与内腔扫描灯条
    const slotThroat = new THREE.Mesh(
      new THREE.BoxGeometry(3.86, 0.24, 0.26),
      new THREE.MeshBasicMaterial({ color: 0x040608 })
    );
    slotThroat.position.set(0, 0.77, 0.14);
    root.add(slotThroat);

    const feltRear = new THREE.Mesh(new THREE.BoxGeometry(3.82, 0.045, 0.055), feltMat);
    feltRear.position.set(0, 0.86, 0.01);
    root.add(feltRear);

    const feltFront = new THREE.Mesh(new THREE.BoxGeometry(3.82, 0.045, 0.055), feltMat);
    feltFront.position.set(0, 0.84, 0.27);
    root.add(feltFront);

    this.rollerBack = this._createRoller(chromeMat, anodizedDarkMat, 3.74);
    this.rollerBack.position.set(0, 0.79, 0.075);
    root.add(this.rollerBack);

    this.rollerFront = this._createRoller(chromeMat, anodizedDarkMat, 3.74);
    this.rollerFront.position.set(0, 0.78, 0.205);
    root.add(this.rollerFront);

    // 出片狭缝内腔扫描光栅条
    this.slotGlowMat = new THREE.MeshStandardMaterial({
      color: 0x99f6e4,
      emissive: 0x14b8a6,
      emissiveIntensity: 0.45,
      roughness: 0.2,
    });
    const slotLightBar = new THREE.Mesh(new THREE.BoxGeometry(3.64, 0.025, 0.04), this.slotGlowMat);
    slotLightBar.position.set(0, 0.72, 0.14);
    root.add(slotLightBar);

    this.slotGlowLight = new THREE.PointLight(0x14b8a6, 0.35, 2.4);
    this.slotGlowLight.position.set(0, 0.88, 0.15);
    root.add(this.slotGlowLight);

    // 4. 倾斜前脸仪表板（加大倾角以迎合俯视特写机位，清晰呈现状态灯与曝光计数窗）
    const facePlate = new THREE.Mesh(new THREE.BoxGeometry(4.12, 0.66, 0.08), frontBezelMat);
    facePlate.position.set(0, 0.36, 0.93);
    facePlate.rotation.x = -0.26;
    facePlate.castShadow = true;
    facePlate.receiveShadow = true;
    root.add(facePlate);

    // 4a. 蓝宝石玻璃状态灯珠
    this.ledMat = new THREE.MeshPhysicalMaterial({
      color: 0xf8fafc,
      emissive: 0x94a3b8,
      emissiveIntensity: 0.6,
      roughness: 0.08,
      metalness: 0.0,
      transmission: 0.48,
      ior: 1.52,
      clearcoat: 1.0,
    });
    const ledDome = new THREE.Mesh(new THREE.SphereGeometry(0.088, 22, 16), this.ledMat);
    ledDome.position.set(-1.66, 0.38, 0.98);
    root.add(ledDome);

    const ledBezel = new THREE.Mesh(new THREE.TorusGeometry(0.098, 0.02, 12, 28), chromeMat);
    ledBezel.position.set(-1.66, 0.38, 0.975);
    ledBezel.rotation.x = -0.26;
    root.add(ledBezel);

    this.ledLight = new THREE.PointLight(0x94a3b8, 0.5, 2.0);
    this.ledLight.position.set(-1.66, 0.42, 1.16);
    root.add(this.ledLight);

    // 4b. 前脸中心刻线饰条
    const centerGroove = new THREE.Mesh(new THREE.BoxGeometry(1.75, 0.034, 0.03), anodizedDarkMat);
    centerGroove.position.set(-0.22, 0.36, 0.968);
    centerGroove.rotation.x = -0.26;
    root.add(centerGroove);

    // 4c. 复古机械曝光计数窗（EXP 00）
    this.counterCanvas = document.createElement("canvas");
    this.counterCanvas.width = 256;
    this.counterCanvas.height = 112;
    this.counterCtx = this.counterCanvas.getContext("2d");
    this.counterTex = new THREE.CanvasTexture(this.counterCanvas);
    this.counterTex.colorSpace = THREE.SRGBColorSpace;
    this._redrawCounterTexture();

    const counterBezel = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.36, 0.04), chromeMat);
    counterBezel.position.set(1.36, 0.37, 0.968);
    counterBezel.rotation.x = -0.26;
    root.add(counterBezel);

    const counterScreen = new THREE.Mesh(
      new THREE.PlaneGeometry(0.76, 0.27),
      new THREE.MeshBasicMaterial({ map: this.counterTex })
    );
    counterScreen.position.set(1.36, 0.375, 0.994);
    counterScreen.rotation.x = -0.26;
    root.add(counterScreen);

    const counterGlass = new THREE.Mesh(
      new THREE.PlaneGeometry(0.78, 0.29),
      new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        roughness: 0.06,
        metalness: 0.0,
        transparent: true,
        opacity: 0.22,
        clearcoat: 1.0,
      })
    );
    counterGlass.position.set(1.36, 0.378, 1.005);
    counterGlass.rotation.x = -0.26;
    root.add(counterGlass);

    // 5. 四颗微米级不锈钢沉头螺丝
    const screwOffsets = [
      [-1.90, 0.94, -0.68],
      [1.90, 0.94, -0.68],
      [-1.90, 0.89, 0.66],
      [1.90, 0.89, 0.66],
    ];
    screwOffsets.forEach(([sx, sy, sz]) => {
      const screw = this._createHexScrew(chromeMat, anodizedDarkMat);
      screw.position.set(sx, sy, sz);
      root.add(screw);
    });

    // 6. 两侧防滑橡胶护片与右侧精密滚花卷片拨轮
    const gripGeo = new THREE.BoxGeometry(0.12, 3.00, 1.38);
    const leftGrip = new THREE.Mesh(gripGeo, gripMat);
    leftGrip.position.set(-2.38, -0.78, 0);
    root.add(leftGrip);

    const rightGrip = new THREE.Mesh(gripGeo, gripMat);
    rightGrip.position.set(2.38, -0.78, 0);
    root.add(rightGrip);

    const knobGroup = new THREE.Group();
    knobGroup.position.set(2.50, 0.38, -0.12);
    knobGroup.rotation.z = -Math.PI / 2;
    const knobDrum = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.30, 0.22, 32), chromeMat);
    knobDrum.castShadow = true;
    knobGroup.add(knobDrum);

    for (let i = 0; i < 16; i += 1) {
      const ang = (i / 16) * Math.PI * 2;
      const rib = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.19, 0.024), anodizedDarkMat);
      rib.position.set(Math.cos(ang) * 0.285, 0, Math.sin(ang) * 0.285);
      rib.rotation.y = -ang;
      knobGroup.add(rib);
    }
    this.knobGroup = knobGroup;
    root.add(knobGroup);

    // 7. 狭缝口投影锚点（用于 DOM 胶片卡片与 3D 狭缝精密对齐）
    this.slotCenterAnchor = new THREE.Object3D();
    this.slotCenterAnchor.position.set(0, 0.86, 0.18);
    root.add(this.slotCenterAnchor);

    this.slotLeftAnchor = new THREE.Object3D();
    this.slotLeftAnchor.position.set(-1.86, 0.86, 0.18);
    root.add(this.slotLeftAnchor);

    this.slotRightAnchor = new THREE.Object3D();
    this.slotRightAnchor.position.set(1.86, 0.86, 0.18);
    root.add(this.slotRightAnchor);

    root.position.set(0, -0.04, 0);
    this.scene.add(root);
  }

  _createRoller(chromeMat, ringMat, length) {
    const grp = new THREE.Group();
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.048, length, 24), chromeMat);
    shaft.rotation.z = Math.PI / 2;
    grp.add(shaft);

    for (let i = 0; i < 6; i += 1) {
      const ang = (i / 6) * Math.PI * 2;
      const strip = new THREE.Mesh(new THREE.BoxGeometry(length - 0.08, 0.011, 0.011), ringMat);
      strip.position.set(0, Math.cos(ang) * 0.046, Math.sin(ang) * 0.046);
      grp.add(strip);
    }
    return grp;
  }

  _createHexScrew(chromeMat, darkMat) {
    const grp = new THREE.Group();
    const head = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.022, 16), chromeMat);
    grp.add(head);
    const socket = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.026, 6), darkMat);
    grp.add(socket);
    return grp;
  }

  _redrawCounterTexture() {
    if (!this.counterCtx || !this.counterTex) return;
    const ctx = this.counterCtx;
    const w = this.counterCanvas.width;
    const h = this.counterCanvas.height;

    ctx.fillStyle = "#0b1116";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = this.counterRefused ? "rgba(245, 158, 11, 0.45)" : "rgba(20, 184, 166, 0.35)";
    ctx.lineWidth = 4;
    ctx.strokeRect(6, 6, w - 12, h - 12);

    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    ctx.font = "600 18px 'JetBrains Mono', Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("FRAME COUNTER", 18, 14);

    ctx.fillStyle = this.counterRefused ? "#fbbf24" : "#2dd4bf";
    ctx.font = "700 44px 'JetBrains Mono', Menlo, monospace";
    ctx.textBaseline = "bottom";
    ctx.fillText(this.frameCountText, 18, h - 14);

    this.counterTex.needsUpdate = true;
  }

  _setupEvents() {
    window.addEventListener("pointermove", (e) => {
      const nx = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      const ny = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
      this.pointer.x = nx;
      this.pointer.y = ny;
    });

    document.addEventListener("visibilitychange", () => {
      this._isHidden = document.hidden;
      if (this._isHidden) {
        if (this._rafId !== null) {
          cancelAnimationFrame(this._rafId);
          this._rafId = null;
        }
      } else {
        this._lastTs = performance.now();
        this._startLoop();
      }
    });

    if (typeof ResizeObserver !== "undefined") {
      this._resizeObserver = new ResizeObserver(() => this._resize());
      this._resizeObserver.observe(this.canvas);
    } else {
      window.addEventListener("resize", () => this._resize());
    }
  }

  _applyCameraFraming(aspect) {
    if (!this.camera) return;
    const target = new THREE.Vector3(0, 0.34, 0.22);
    const unitDir = new THREE.Vector3(0, 2.10, 2.75).normalize();
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(13.5));
    const dist = Math.max(3.95, 0.58 + 5.95 / (2 * tanHalf * Math.max(0.5, aspect)));
    this.camera.position.copy(target).addScaledVector(unitDir, dist);
    this.camera.lookAt(target);
  }

  _resize() {
    if (!this.renderer || !this.camera) return;
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(240, Math.floor(rect.width || 420));
    const height = Math.max(120, Math.floor(rect.height || 156));
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75);

    this.canvasWidth = width;
    this.canvasHeight = height;

    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(width, height, false);
    const aspect = width / height;
    this.camera.aspect = aspect;

    // 沿固定俯视角单位向量按前端面水平可见视宽自适应距离，保证左右两侧及拨轮完整入框
    this._applyCameraFraming(aspect);
    this.camera.updateProjectionMatrix();
  }

  resizeNow() {
    this._resize();
  }

  /**
   * 更新机械曝光计数窗显示
   * @param {number} count
   * @param {boolean} isRefused
   */
  setFrameCount(count, isRefused = false) {
    this.counterRefused = Boolean(isRefused);
    if (isRefused) {
      this.frameCountText = "EXP REJ";
    } else {
      const clamped = Math.max(0, Math.min(99, Number(count) || 0));
      this.frameCountText = `EXP ${String(clamped).padStart(2, "0")}`;
    }
    this._redrawCounterTexture();
  }

  /**
   * 投影 3D 出片狭缝到当前 canvas 像素坐标，供上方 DOM 观片区精确咬合对齐
   */
  getSlotMetrics() {
    if (!this.camera || !this.scene || !this.slotCenterAnchor) {
      return {
        slotTopPx: 50,
        slotLeftPx: 44,
        slotWidthPx: Math.max(240, this.canvasWidth - 88),
        canvasWidth: this.canvasWidth,
        canvasHeight: this.canvasHeight,
      };
    }

    this.scene.updateMatrixWorld(true);
    this.camera.updateMatrixWorld(true);

    const projectToCanvas = (obj) => {
      const v = new THREE.Vector3();
      obj.getWorldPosition(v);
      v.project(this.camera);
      return {
        x: (v.x * 0.5 + 0.5) * this.canvasWidth,
        y: (-v.y * 0.5 + 0.5) * this.canvasHeight,
      };
    };

    const c = projectToCanvas(this.slotCenterAnchor);
    const l = projectToCanvas(this.slotLeftAnchor);
    const r = projectToCanvas(this.slotRightAnchor);

    const slotWidthPx = Math.max(200, Math.round(r.x - l.x));
    const slotTopPx = Math.max(28, Math.min(this.canvasHeight - 56, Math.round(c.y)));

    return {
      slotTopPx,
      slotLeftPx: Math.round(l.x),
      slotWidthPx,
      canvasWidth: this.canvasWidth,
      canvasHeight: this.canvasHeight,
    };
  }

  /**
   * @param {"idle"|"scanning"|"ejecting"|"refused"} nextState
   */
  setState(nextState) {
    this.state = nextState;
    if (nextState === "refused") {
      this.shakeTimer = 0.52;
      this.ejectAnim = 0.9;
    } else if (nextState === "idle") {
      this.ejectAnim = 0.0;
    }
  }

  triggerEject(count = 1) {
    this.state = "ejecting";
    this.ejectAnim = 1.0;
    this.shakeTimer = 0.35 + Math.min(0.45, count * 0.08);
  }

  triggerPulse() {
    this.pulseAmount = Math.min(1.0, this.pulseAmount + 0.45);
  }

  _updateIndicators(elapsed) {
    if (!this.ledMat || !this.ledLight || !this.slotGlowMat || !this.slotGlowLight) return;

    let ledHex = 0xdbeafe;
    let ledIntensity = 0.42 + 0.14 * Math.sin(elapsed * 1.6);
    let slotHex = 0x14b8a6;
    let slotIntensity = 0.25 + 0.1 * Math.sin(elapsed * 1.4);

    if (this.state === "scanning") {
      ledHex = 0x0d9488;
      ledIntensity = 1.15 + 0.75 * Math.sin(elapsed * 6.5) + this.pulseAmount * 0.85;
      slotHex = 0x14b8a6;
      slotIntensity = 0.85 + 0.55 * Math.sin(elapsed * 5.2);
    } else if (this.state === "ejecting") {
      ledHex = 0x14b8a6;
      ledIntensity = 1.85 + 0.45 * Math.sin(elapsed * 4.5);
      slotHex = 0x2dd4bf;
      slotIntensity = 1.55 + this.ejectAnim * 0.95;
    } else if (this.state === "refused") {
      ledHex = 0xd97706;
      ledIntensity = 1.1 + 0.9 * Math.abs(Math.sin(elapsed * 8.5));
      slotHex = 0xf59e0b;
      slotIntensity = 0.95 + 0.55 * Math.abs(Math.sin(elapsed * 6.0));
    }

    this.ledMat.color.setHex(ledHex);
    this.ledMat.emissive.setHex(ledHex);
    this.ledMat.emissiveIntensity = ledIntensity;
    this.ledLight.color.setHex(ledHex);
    this.ledLight.intensity = ledIntensity * 0.48;

    this.slotGlowMat.color.setHex(slotHex);
    this.slotGlowMat.emissive.setHex(slotHex);
    this.slotGlowMat.emissiveIntensity = slotIntensity;
    this.slotGlowLight.color.setHex(slotHex);
    this.slotGlowLight.intensity = slotIntensity * 0.45;
  }

  _startLoop() {
    if (this._rafId !== null || this._isHidden || !this.renderer) return;
    const tick = (now) => {
      this._rafId = requestAnimationFrame(tick);
      this._loop(now);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _loop(now) {
    if (!this.renderer || !this.scene || !this.camera) return;
    const dt = Math.min(0.08, Math.max(0.001, (now - this._lastTs) / 1000.0));
    this._lastTs = now;
    const elapsed = (now - this._startTs) / 1000.0;

    this.pulseAmount *= Math.exp(-dt * 5.0);

    // 保持极克制微视差，确保 3D 狭缝与水平 DOM 胶片严格平齐
    const targetRotY = this.pointer.x * 0.032;
    const targetRotX = this.pointer.y * 0.022;
    const k = 1.0 - Math.exp(-dt * 6.5);
    this.rotSmooth.x += (targetRotX - this.rotSmooth.x) * k;
    this.rotSmooth.y += (targetRotY - this.rotSmooth.y) * k;

    let jitterX = 0;
    let jitterY = 0;
    if (this.shakeTimer > 0) {
      this.shakeTimer = Math.max(0, this.shakeTimer - dt);
      const amp = this.shakeTimer * 0.026;
      jitterX = Math.sin(elapsed * 58.0) * amp;
      jitterY = Math.cos(elapsed * 46.0) * amp * 0.5;
    }

    if (this.ejectAnim > 0) {
      this.ejectAnim = Math.max(0, this.ejectAnim - dt * 0.95);
    }

    if (this.cartridgeGroup) {
      this.cartridgeGroup.rotation.x = this.rotSmooth.x;
      this.cartridgeGroup.rotation.y = this.rotSmooth.y;
      this.cartridgeGroup.position.set(
        jitterX,
        -0.04 + Math.sin(elapsed * 1.4) * 0.012 + jitterY,
        0
      );
    }

    const spinSpeed =
      this.ejectAnim > 0.05
        ? 12.0
        : this.state === "scanning"
          ? 4.0
          : 0.2;
    if (this.rollerFront) this.rollerFront.rotation.x -= dt * spinSpeed;
    if (this.rollerBack) this.rollerBack.rotation.x += dt * spinSpeed;
    if (this.knobGroup) this.knobGroup.rotation.x += dt * spinSpeed * 0.55;

    this._updateIndicators(elapsed);
    this.renderer.render(this.scene, this.camera);
  }
}
