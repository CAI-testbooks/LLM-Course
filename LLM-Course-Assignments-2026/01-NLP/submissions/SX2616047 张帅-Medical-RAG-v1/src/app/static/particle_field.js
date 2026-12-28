/**
 * 全屏医学光学显微粒子与断层等高线背景着色器引擎（Three.js WebGL）
 * 特性：
 * 1. 极淡 MRI 断层等高线背景场（随鼠标移动产生轻微光学透镜折射，无脉搏横扫波）
 * 2. 双态显微示踪粒子场：常态按伪 Curl 场缓慢漂浮并响应平滑液面涟漪；
 *    悬停或锁定引用锚点时，约 115 颗可征召粒子缓缓收敛为通透的三次贝塞尔流动光束
 * 3. 适配暖象牙白高调底色（NormalBlending，不发白消失），支持状态联动与降级保护
 */

import * as THREE from "/static/vendor/three.module.min.js";

const MAX_RIPPLES = 6;
const DESKTOP_PARTICLE_COUNT = 1450;
const MOBILE_PARTICLE_COUNT = 700;
const LINK_PARTICLE_COUNT = 115;

const CONTOUR_VERTEX_SHADER = /* glsl */ `
  varying vec2 vPixelPos;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vPixelPos = worldPos.xy;
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const CONTOUR_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform vec2 uResolution;
  uniform float uTime;
  uniform vec2 uMouse;
  uniform float uMouseActive;
  uniform vec4 uModeWeights; // x: idle, y: scanning, z: ejecting, w: refused
  uniform vec4 uRipples[${MAX_RIPPLES}]; // xy: center, z: startTime, w: strength

  varying vec2 vPixelPos;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float noise2d(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; i++) {
      v += amp * noise2d(p);
      p = rot * p * 2.02 + vec2(11.3, 7.7);
      amp *= 0.5;
    }
    return v;
  }

  float sampleSliceField(vec2 p, float t) {
    float base = fbm(p + vec2(t * 0.025, -t * 0.018));
    float ring = sin(length(p - vec2(1.8, 1.2)) * 2.35 - t * 0.08) * 0.07;
    return base + ring;
  }

  void main() {
    float scale = 270.0;
    vec2 p = vPixelPos / scale;

    // 鼠标周围光学透镜微折射偏移
    vec2 dm = vPixelPos - uMouse;
    float distM = length(dm);
    float lens = exp(-(distM * distM) / 29000.0) * uMouseActive;
    vec2 dirM = dm / max(distM, 1.0);
    vec2 warpedP = p - dirM * lens * 0.075;

    // 鼠标波动涟漪引起的平滑单峰外推等高线扰动
    float rippleGlow = 0.0;
    for (int i = 0; i < ${MAX_RIPPLES}; i++) {
      vec4 rp = uRipples[i];
      if (rp.w > 0.001) {
        float age = uTime - rp.z;
        if (age >= 0.0 && age < 2.6) {
          vec2 dr = vPixelPos - rp.xy;
          float dR = length(dr);
          float radius = age * 145.0;
          float band = smoothstep(0.0, 0.25, age) * exp(-pow((dR - radius) / 58.0, 2.0));
          float decay = (1.0 - age / 2.6) * rp.w;
          warpedP += (dr / max(dR, 1.0)) * band * decay * 0.014;
          rippleGlow += band * decay;
        }
      }
    }

    float t = uTime * (1.0 + uModeWeights.y * 0.25 + uModeWeights.z * 0.35);
    float f = sampleSliceField(warpedP, t);

    // 解析梯度估算实现无 fwidth 抗锯齿断层等高线
    float eps = 0.006;
    float fx = sampleSliceField(warpedP + vec2(eps, 0.0), t);
    float fy = sampleSliceField(warpedP + vec2(0.0, eps), t);
    vec2 gradP = vec2(fx - f, fy - f) / eps;

    float freq = 7.2;
    float bandVal = fract(f * freq);
    float distIso = min(bandVal, 1.0 - bandVal);
    float dvPerPx = max(length(gradP) * freq / scale, 0.0018);
    float pxDist = distIso / dvPerPx;
    float minorLine = 1.0 - smoothstep(0.55, 1.85, pxDist);

    float majorBand = fract(f * (freq * 0.3333));
    float majorDist = min(majorBand, 1.0 - majorBand);
    float majorPxDist = majorDist / max(dvPerPx * 0.3333, 0.0008);
    float majorLine = 1.0 - smoothstep(0.65, 2.0, majorPxDist);

    // 光学显微十字校准刻度（每 144px 极细微十字星）
    vec2 gridCell = mod(vPixelPos + 72.0, 144.0) - 72.0;
    float crossH = step(abs(gridCell.x), 3.6) * (1.0 - smoothstep(0.4, 1.2, abs(gridCell.y)));
    float crossV = step(abs(gridCell.y), 3.6) * (1.0 - smoothstep(0.4, 1.2, abs(gridCell.x)));
    float reticle = clamp(crossH + crossV, 0.0, 1.0);

    vec3 tealCol = vec3(0.059, 0.463, 0.431);
    vec3 stoneCol = vec3(0.545, 0.514, 0.482);
    vec3 amberCol = vec3(0.851, 0.467, 0.024);

    vec3 baseCol = mix(stoneCol, tealCol, 0.42 + majorLine * 0.35 + lens * 0.35);
    baseCol = mix(baseCol, amberCol, uModeWeights.w * 0.72);

    float alpha = minorLine * 0.026 + majorLine * 0.036 + reticle * (0.024 + lens * 0.038);
    alpha *= (1.0 + lens * 0.45 + rippleGlow * 0.65 + uModeWeights.y * 0.22);
    alpha = clamp(alpha, 0.0, 0.088);

    gl_FragColor = vec4(baseCol, alpha);
  }
`;

const PARTICLE_VERTEX_SHADER = /* glsl */ `
  attribute vec4 aSeed;     // x: homeNormX, y: homeNormY, z: phase, w: sizeScale
  attribute vec3 aStyle;    // x: colorType, y: depth, z: driftSpeed
  attribute vec3 aLinkMeta; // x: isLink, y: curveT, z: ribbonOffset

  uniform vec2 uResolution;
  uniform float uPixelRatio;
  uniform float uTime;
  uniform float uMotionScale;
  uniform vec2 uMouse;
  uniform vec2 uMouseVel;
  uniform float uMouseActive;
  uniform vec4 uModeWeights; // x: idle, y: scanning, z: ejecting, w: refused
  uniform vec4 uRipples[${MAX_RIPPLES}];

  uniform float uLinkStrength;
  uniform vec2 uP0;
  uniform vec2 uP1;
  uniform vec2 uP2;
  uniform vec2 uP3;

  varying float vColorType;
  varying float vDepth;
  varying float vLinkWeight;
  varying float vRippleGlow;
  varying float vRefusedWeight;
  varying float vCurveFade;
  varying float vCrossShape;

  vec2 evalBezier(vec2 p0, vec2 p1, vec2 p2, vec2 p3, float t) {
    float u = 1.0 - t;
    float uu = u * u;
    float tt = t * t;
    return uu * u * p0 + 3.0 * uu * t * p1 + 3.0 * u * tt * p2 + tt * t * p3;
  }

  vec2 evalBezierTangent(vec2 p0, vec2 p1, vec2 p2, vec2 p3, float t) {
    float u = 1.0 - t;
    return 3.0 * u * u * (p1 - p0) + 6.0 * u * t * (p2 - p1) + 3.0 * t * t * (p3 - p2);
  }

  void main() {
    vec2 home = aSeed.xy * uResolution;
    float phase = aSeed.z * 6.2831853;
    float speedMul = 1.0 + uModeWeights.y * 0.25 + uModeWeights.z * 0.35;
    float t = uTime * speedMul * aStyle.z * uMotionScale;

    // 舒缓伪 Curl 多频漂浮
    vec2 drift = vec2(
      sin(t * 0.18 + phase + home.y * 0.0085) * 7.5 + cos(t * 0.10 + home.x * 0.006) * 3.8,
      cos(t * 0.16 + phase * 1.3 + home.x * 0.008) * 7.5 + sin(t * 0.11 - home.y * 0.006) * 3.8
    ) * (0.45 + 0.55 * aStyle.y);

    vec2 bgPos = home + drift;

    // 鼠标柔和微斥力与低通滤波切向旋涡
    vec2 toP = bgPos - uMouse;
    float distM = length(toP);
    float mouseRadius = 135.0;
    if (distM < mouseRadius && uMouseActive > 0.01) {
      float falloff = 1.0 - distM / mouseRadius;
      float smoothFalloff = falloff * falloff;
      vec2 dir = toP / max(distM, 1.0);
      vec2 swirl = vec2(-dir.y, dir.x);
      float velMag = clamp(length(uMouseVel) * 0.025, 0.0, 1.0);
      bgPos += dir * smoothFalloff * 13.0 * uMouseActive * uMotionScale;
      bgPos += swirl * smoothFalloff * (3.5 + velMag * 4.5) * uMouseActive * uMotionScale;
    }

    // 平滑单峰外推液面波（无高频正弦抽搐）
    float rippleGlow = 0.0;
    for (int i = 0; i < ${MAX_RIPPLES}; i++) {
      vec4 rp = uRipples[i];
      if (rp.w > 0.001) {
        float age = uTime - rp.z;
        if (age >= 0.0 && age < 2.6) {
          vec2 dr = bgPos - rp.xy;
          float dR = length(dr);
          float waveR = age * 145.0;
          float band = smoothstep(0.0, 0.25, age) * exp(-pow((dR - waveR) / 58.0, 2.0));
          float decay = (1.0 - age / 2.6) * rp.w;
          vec2 rDir = dr / max(dR, 1.0);
          bgPos += rDir * band * decay * 7.5 * uMotionScale;
          rippleGlow += band * decay;
        }
      }
    }

    // 双态汇聚：被征召粒子缓缓收敛至通透的三次贝塞尔微粒流
    float w = 0.0;
    float curveFade = 1.0;
    float envelope = 1.0;
    vec2 finalPos = bgPos;

    if (aLinkMeta.x > 0.5 && uLinkStrength > 0.001) {
      float stagger = fract(aSeed.z * 1.73 + aLinkMeta.y * 0.37) * 0.36;
      w = smoothstep(stagger, 0.64 + stagger, uLinkStrength);

      float ct = fract(aLinkMeta.y + uTime * 0.11 * uMotionScale);
      vec2 curvePos = evalBezier(uP0, uP1, uP2, uP3, ct);
      vec2 tang = normalize(evalBezierTangent(uP0, uP1, uP2, uP3, ct) + vec2(0.001, 0.0));
      vec2 nrm = vec2(-tang.y, tang.x);

      envelope = sin(ct * 3.14159265);
      float ribbonWave = sin(ct * 5.5 - uTime * 1.1) * 1.4 * envelope;
      vec2 targetPos = curvePos + nrm * (aLinkMeta.z * 3.4 * envelope + ribbonWave);

      finalPos = mix(bgPos, targetPos, w);
      curveFade = smoothstep(0.0, 0.08, ct) * smoothstep(1.0, 0.92, ct);
    }

    vec4 mvPos = modelViewMatrix * vec4(finalPos, 0.0, 1.0);
    gl_Position = projectionMatrix * mvPos;

    float baseSize = 2.4 + aSeed.w * 3.4;
    float freeScale = (0.65 + 0.35 * aStyle.y) * (1.0 + min(rippleGlow, 1.0) * 0.35);
    float linkScale = 0.62 + 0.26 * envelope;
    float cssSize = baseSize * mix(freeScale, linkScale, w);

    gl_PointSize = clamp(cssSize * uPixelRatio, 1.5, 18.0);

    vColorType = aStyle.x;
    vDepth = aStyle.y;
    vLinkWeight = w;
    vRippleGlow = clamp(rippleGlow, 0.0, 1.2);
    vRefusedWeight = uModeWeights.w;
    vCurveFade = mix(1.0, curveFade, w);
    vCrossShape = step(0.88, aSeed.w) * (1.0 - w * 0.8);
  }
`;

const PARTICLE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  varying float vColorType;
  varying float vDepth;
  varying float vLinkWeight;
  varying float vRippleGlow;
  varying float vRefusedWeight;
  varying float vCurveFade;
  varying float vCrossShape;

  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float r = length(c);
    if (r > 0.5) discard;

    float softCircle = smoothstep(0.5, 0.08, r);
    float core = smoothstep(0.24, 0.0, r) * 0.45;
    float crossSpark = (
      exp(-abs(c.x) * 14.0) * exp(-abs(c.y) * 4.2) +
      exp(-abs(c.y) * 14.0) * exp(-abs(c.x) * 4.2)
    ) * 0.55;

    float shapeAlpha = mix(softCircle + core * 0.5, max(softCircle * 0.75, crossSpark), vCrossShape);

    vec3 deepTeal = vec3(0.059, 0.463, 0.431);   // #0f766e
    vec3 brightTeal = vec3(0.078, 0.722, 0.651); // #14b8a6
    vec3 warmStone = vec3(0.471, 0.443, 0.424);  // #78716c
    vec3 warmAmber = vec3(0.851, 0.467, 0.024);  // #d97706

    vec3 freeCol = deepTeal;
    if (vColorType > 0.94) {
      freeCol = warmAmber;
    } else if (vColorType > 0.68) {
      freeCol = warmStone;
    } else if (vColorType > 0.36) {
      freeCol = brightTeal;
    }

    freeCol = mix(freeCol, warmAmber, vRefusedWeight * (0.45 + vRippleGlow * 0.45));
    vec3 linkCol = mix(deepTeal, brightTeal, 0.52 + 0.35 * vDepth);
    vec3 finalCol = mix(freeCol, linkCol, vLinkWeight);

    float freeAlpha = (0.20 + 0.25 * vDepth) * (1.0 + vRippleGlow * 0.35);
    float linkAlpha = 0.48 + 0.24 * vDepth;
    float alpha = mix(freeAlpha, linkAlpha, vLinkWeight) * shapeAlpha * vCurveFade;
    alpha = clamp(alpha, 0.0, 0.92);

    gl_FragColor = vec4(finalCol, alpha);
  }
`;

export class MedicalParticleField {
  /**
   * @param {HTMLCanvasElement} canvas
   */
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.contourMesh = null;
    this.contourMat = null;
    this.pointsMesh = null;
    this.pointsGeo = null;
    this.pointsMat = null;

    this.width = window.innerWidth || 1280;
    this.height = window.innerHeight || 800;
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.75);

    this.mode = "idle";
    this.targetModeWeights = new THREE.Vector4(1, 0, 0, 0);
    this.modeWeights = new THREE.Vector4(1, 0, 0, 0);

    this.mouse = new THREE.Vector2(this.width * 0.5, this.height * 0.5);
    this.mouseTarget = new THREE.Vector2(this.width * 0.5, this.height * 0.5);
    this.mousePrev = new THREE.Vector2(this.width * 0.5, this.height * 0.5);
    this.mouseVel = new THREE.Vector2(0, 0);
    this.mouseActive = 0;
    this.mouseActiveTarget = 0;

    this.ripples = Array.from({ length: MAX_RIPPLES }, () => new THREE.Vector4(0, 0, -100, 0));
    this._rippleCursor = 0;
    this._lastMoveRippleTs = 0;
    this._lastMoveRipplePos = { x: -9999, y: -9999 };

    this.linkStrength = 0;
    this.targetLinkStrength = 0;
    this.p0 = new THREE.Vector2(0, 0);
    this.p1 = new THREE.Vector2(0, 0);
    this.p2 = new THREE.Vector2(0, 0);
    this.p3 = new THREE.Vector2(0, 0);

    this.reducedMotion = false;
    this._isHidden = false;
    this._rafId = null;
    this._startTs = performance.now();
    this._lastTs = this._startTs;
    this._elapsed = 0;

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
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(0, this.width, this.height, 0, -100, 100);

    const motionMq = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)");
    if (motionMq) {
      this.reducedMotion = motionMq.matches;
      motionMq.addEventListener("change", (ev) => {
        this.reducedMotion = ev.matches;
      });
    }

    this._buildContourLayer();
    this._buildParticleLayer();
    this._setupEvents();
    this._resize();
    this._startLoop();
  }

  _buildContourLayer() {
    const geo = new THREE.PlaneGeometry(1, 1);
    this.contourMat = new THREE.ShaderMaterial({
      vertexShader: CONTOUR_VERTEX_SHADER,
      fragmentShader: CONTOUR_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uResolution: { value: new THREE.Vector2(this.width, this.height) },
        uTime: { value: 0 },
        uMouse: { value: this.mouse },
        uMouseActive: { value: 0 },
        uModeWeights: { value: this.modeWeights },
        uRipples: { value: this.ripples },
      },
    });
    this.contourMesh = new THREE.Mesh(geo, this.contourMat);
    this.contourMesh.position.set(this.width * 0.5, this.height * 0.5, -10);
    this.contourMesh.scale.set(this.width, this.height, 1);
    this.scene.add(this.contourMesh);
  }

  _buildParticleLayer() {
    const total = DESKTOP_PARTICLE_COUNT;
    const positions = new Float32Array(total * 3);
    const seeds = new Float32Array(total * 4);
    const styles = new Float32Array(total * 3);
    const linkMeta = new Float32Array(total * 3);

    // 38x38 抖动分层网格，保证全屏分布均匀无聚团
    const cols = 38;
    const rows = Math.ceil(total / cols);
    const gridCoords = [];
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        if (gridCoords.length >= total) break;
        const nx = (c + 0.15 + Math.random() * 0.7) / cols;
        const ny = (r + 0.15 + Math.random() * 0.7) / rows;
        gridCoords.push([nx, ny]);
      }
    }
    for (let i = gridCoords.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = gridCoords[i];
      gridCoords[i] = gridCoords[j];
      gridCoords[j] = tmp;
    }

    for (let i = 0; i < total; i += 1) {
      const [nx, ny] = gridCoords[i];
      const i3 = i * 3;
      const i4 = i * 4;

      seeds[i4] = nx;
      seeds[i4 + 1] = ny;
      seeds[i4 + 2] = Math.random();
      seeds[i4 + 3] = Math.random();

      styles[i3] = Math.random();
      styles[i3 + 1] = 0.35 + Math.random() * 0.65;
      styles[i3 + 2] = 0.65 + Math.random() * 0.7;

      if (i < LINK_PARTICLE_COUNT) {
        linkMeta[i3] = 1.0;
        linkMeta[i3 + 1] = (i + Math.random() * 0.75) / LINK_PARTICLE_COUNT;
        linkMeta[i3 + 2] = (Math.random() * 2 - 1);
      } else {
        linkMeta[i3] = 0.0;
        linkMeta[i3 + 1] = 0.0;
        linkMeta[i3 + 2] = 0.0;
      }
    }

    this.pointsGeo = new THREE.BufferGeometry();
    this.pointsGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.pointsGeo.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 4));
    this.pointsGeo.setAttribute("aStyle", new THREE.BufferAttribute(styles, 3));
    this.pointsGeo.setAttribute("aLinkMeta", new THREE.BufferAttribute(linkMeta, 3));

    this.pointsMat = new THREE.ShaderMaterial({
      vertexShader: PARTICLE_VERTEX_SHADER,
      fragmentShader: PARTICLE_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uResolution: { value: new THREE.Vector2(this.width, this.height) },
        uPixelRatio: { value: this.dpr },
        uTime: { value: 0 },
        uMotionScale: { value: 1.0 },
        uMouse: { value: this.mouse },
        uMouseVel: { value: this.mouseVel },
        uMouseActive: { value: 0 },
        uModeWeights: { value: this.modeWeights },
        uRipples: { value: this.ripples },
        uLinkStrength: { value: 0 },
        uP0: { value: this.p0 },
        uP1: { value: this.p1 },
        uP2: { value: this.p2 },
        uP3: { value: this.p3 },
      },
    });

    this.pointsMesh = new THREE.Points(this.pointsGeo, this.pointsMat);
    this.pointsMesh.frustumCulled = false;
    this.scene.add(this.pointsMesh);
  }

  _setupEvents() {
    window.addEventListener("pointermove", (e) => {
      const x = e.clientX;
      const y = this.height - e.clientY;
      this.mouseTarget.set(x, y);
      this.mouseActiveTarget = 1.0;

      const now = performance.now();
      const dx = e.clientX - this._lastMoveRipplePos.x;
      const dy = e.clientY - this._lastMoveRipplePos.y;
      if (now - this._lastMoveRippleTs > 220 && dx * dx + dy * dy > 1600) {
        this._lastMoveRippleTs = now;
        this._lastMoveRipplePos = { x: e.clientX, y: e.clientY };
        this.triggerRipple(e.clientX, e.clientY, 0.42);
      }
    });

    window.addEventListener("pointerleave", () => {
      this.mouseActiveTarget = 0.0;
    });

    window.addEventListener("pointerdown", (e) => {
      this.triggerRipple(e.clientX, e.clientY, 0.60);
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

    window.addEventListener("resize", () => this._resize());
  }

  _resize() {
    if (!this.renderer || !this.camera) return;
    this.width = Math.max(320, window.innerWidth);
    this.height = Math.max(240, window.innerHeight);
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.75);

    this.renderer.setPixelRatio(this.dpr);
    this.renderer.setSize(this.width, this.height, false);

    this.camera.left = 0;
    this.camera.right = this.width;
    this.camera.top = this.height;
    this.camera.bottom = 0;
    this.camera.updateProjectionMatrix();

    if (this.contourMesh && this.contourMat) {
      this.contourMesh.position.set(this.width * 0.5, this.height * 0.5, -10);
      this.contourMesh.scale.set(this.width, this.height, 1);
      this.contourMat.uniforms.uResolution.value.set(this.width, this.height);
    }

    if (this.pointsGeo && this.pointsMat) {
      const activeCount = this.width < 960 ? MOBILE_PARTICLE_COUNT : DESKTOP_PARTICLE_COUNT;
      this.pointsGeo.setDrawRange(0, activeCount);
      this.pointsMat.uniforms.uResolution.value.set(this.width, this.height);
      this.pointsMat.uniforms.uPixelRatio.value = this.dpr;
    }
  }

  resizeNow() {
    this._resize();
  }

  /**
   * @param {"idle"|"scanning"|"ejecting"|"refused"} nextMode
   */
  setMode(nextMode) {
    this.mode = nextMode;
    if (nextMode === "scanning") {
      this.targetModeWeights.set(0, 1, 0, 0);
    } else if (nextMode === "ejecting") {
      this.targetModeWeights.set(0, 0, 1, 0);
    } else if (nextMode === "refused") {
      this.targetModeWeights.set(0, 0, 0, 1);
      this.triggerRipple(this.width * 0.72, this.height * 0.55, 1.25);
    } else {
      this.targetModeWeights.set(1, 0, 0, 0);
    }
  }

  /**
   * 注入坐标波纹（入参为视口 DOM 坐标）
   * @param {number} clientX
   * @param {number} clientY
   * @param {number} strength
   */
  triggerRipple(clientX, clientY, strength = 1.0) {
    if (!this.renderer || this.reducedMotion) return;
    const glX = clientX;
    const glY = this.height - clientY;
    this.ripples[this._rippleCursor].set(glX, glY, this._elapsed, strength);
    this._rippleCursor = (this._rippleCursor + 1) % MAX_RIPPLES;
  }

  /**
   * 设置或释放动态粒子汇聚连线目标（坐标均为 DOM client 像素）
   * @param {{x: number, y: number}|null} p0
   * @param {{x: number, y: number}|null} p3
   * @param {boolean} active
   * @param {number|null} gutterX
   */
  setLinkTarget(p0, p3, active, gutterX = null) {
    if (!active || !p0 || !p3) {
      this.targetLinkStrength = 0.0;
      return;
    }

    const x0 = p0.x;
    const y0 = this.height - p0.y;
    const x3 = p3.x;
    const y3 = this.height - p3.y;

    const dx = x3 - x0;
    const gx = typeof gutterX === "number" ? gutterX : x0 + dx * 0.5;
    const span = Math.max(46, Math.abs(dx) * 0.46);

    const c1x = dx > 40 ? Math.max(x0 + 44, Math.min(gx + 12, x0 + span)) : x0 + span;
    const c2x = dx > 40 ? Math.min(x3 - 48, Math.max(gx - 12, x3 - span)) : x3 - span;

    this.p0.set(x0, y0);
    this.p1.set(c1x, y0);
    this.p2.set(c2x, y3);
    this.p3.set(x3, y3);
    this.targetLinkStrength = 1.0;
  }

  _startLoop() {
    if (this._rafId !== null || this._isHidden || !this.renderer) return;
    const tick = (now) => {
      this._rafId = requestAnimationFrame(tick);
      this._render(now);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _render(now) {
    const dt = Math.min(0.06, Math.max(0.001, (now - this._lastTs) / 1000.0));
    this._lastTs = now;
    const motionScale = this.reducedMotion ? 0.25 : 1.0;
    this._elapsed += dt * motionScale;

    const mouseLerp = 1.0 - Math.exp(-dt * 7.5);
    this.mousePrev.copy(this.mouse);
    this.mouse.lerp(this.mouseTarget, mouseLerp);
    const invDt = 1.0 / Math.max(dt, 0.008);
    const instVelX = (this.mouse.x - this.mousePrev.x) * invDt;
    const instVelY = (this.mouse.y - this.mousePrev.y) * invDt;
    const velLerp = 1.0 - Math.exp(-dt * 4.5);
    this.mouseVel.x += (instVelX - this.mouseVel.x) * velLerp;
    this.mouseVel.y += (instVelY - this.mouseVel.y) * velLerp;
    this.mouseActive += (this.mouseActiveTarget - this.mouseActive) * (1.0 - Math.exp(-dt * 6.0));

    const modeLerp = 1.0 - Math.exp(-dt * 4.5);
    this.modeWeights.lerp(this.targetModeWeights, modeLerp);

    const linkSpeed = this.targetLinkStrength > this.linkStrength ? 2.8 : 2.2;
    this.linkStrength += (this.targetLinkStrength - this.linkStrength) * (1.0 - Math.exp(-dt * linkSpeed));

    if (this.contourMat) {
      this.contourMat.uniforms.uTime.value = this._elapsed;
      this.contourMat.uniforms.uMouseActive.value = this.mouseActive;
    }
    if (this.pointsMat) {
      this.pointsMat.uniforms.uTime.value = this._elapsed;
      this.pointsMat.uniforms.uMotionScale.value = motionScale;
      this.pointsMat.uniforms.uMouseActive.value = this.mouseActive;
      this.pointsMat.uniforms.uLinkStrength.value = this.linkStrength;
    }

    this.renderer.render(this.scene, this.camera);
  }
}
