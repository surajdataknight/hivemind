// draws the hive: 25 cells, a person, the floor and the liquid. it is told what to draw (story.ts) and where the
// pointer is, and works nothing out about the case itself.

import * as THREE from "three";
import { mergeVertices, toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";
import liquid from "./liquid.frag?raw";
import { P } from "./parts";
import { BOARD, IDS, MAN, MAX_DROPS, mix, place, type Cell, type Picture, type Point } from "./story";

const C = (h: string) => new THREE.Color(h);
const INK = {
  code: { idle: C("#2f7159"), off: C("#1b5542"), done: C("#d9e6d2"), on: C("#fffdf7"), rim: C("#000") },
  llm: { idle: C("#f7b52c"), off: C("#24513a"), done: C("#f5ae1f"), on: C("#ffc648"), rim: C("#c98b12") },
  man: { idle: C("#1a4e3d"), off: C("#1a4e3d"), done: C("#8a4a3a"), on: C("#ff8468"), rim: C("#ff8468") },
};
type Ink = keyof typeof INK;
export const TOP = 0.37;
const REACH = 17;
export const MILK_AT = 0.2; // how full the case board's basin gets
const GLOWS = 26;

export type Frame = Partial<Picture> & {
  pointer?: [number, number, number];
  breath?: (x: number, z: number) => number;
};

function prism(shape: unknown, seg = 8) {
  const g = new THREE.ExtrudeGeometry(shape, { depth: 0.3, bevelEnabled: true, bevelThickness: 0.035, bevelSize: 0.035,
    bevelOffset: -0.035, bevelSegments: 5, curveSegments: seg });
  g.deleteAttribute("uv");
  g.deleteAttribute("normal");
  const out = toCreasedNormals(mergeVertices(g, 1e-4), 0.7);
  out.translate(0, 0, 0.035);
  out.rotateX(-Math.PI / 2);
  return out;
}

function hexShape(r: number, c: number) {
  const v: Point[] = [...Array(6)].map((_, k) => {
    const a = (Math.PI / 3) * k - Math.PI / 2;
    return [r * Math.cos(a), r * Math.sin(a)];
  });
  const s = new THREE.Shape();
  const near = (a: Point, b: Point): Point => {
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return [a[0] + ((b[0] - a[0]) * c) / d, a[1] + ((b[1] - a[1]) * c) / d];
  };
  v.forEach((p, k) => {
    const b = near(p, v[(k + 5) % 6]), n = near(p, v[(k + 1) % 6]);
    if (k) s.lineTo(...b);
    else s.moveTo(...b);
    s.quadraticCurveTo(...p, ...n);
  });
  s.closePath();
  return s;
}

function skin(kind: Ink) {
  const k = INK[kind];
  const u = {
    uBase: { value: k.idle.clone() }, uOn: { value: k.on.clone() }, uRim: { value: k.rim.clone() },
    uFlood: { value: 0 }, uWarm: { value: 0 }, uRimOn: { value: 0 }, uHover: { value: 0 },
    uSelf: { value: kind === "man" ? 0.3 : 0.12 },
  };
  const m = new THREE.MeshPhysicalMaterial({ roughness: 0.55, clearcoat: 0.3, clearcoatRoughness: 0.34, envMapIntensity: 0.5 });
  m.onBeforeCompile = (s: { uniforms: object; vertexShader: string; fragmentShader: string }) => {
    Object.assign(s.uniforms, u);
    s.vertexShader = s.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vAt; varying vec3 vUp;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvAt = position; vUp = normal;");
    s.fragmentShader = s.fragmentShader
      .replace("#include <common>", `#include <common>
      varying vec3 vAt; varying vec3 vUp;
      uniform vec3 uBase, uOn, uRim; uniform float uFlood, uWarm, uRimOn, uHover, uSelf;`)
      .replace("#include <color_fragment>", `
      float wob = sin(atan(vAt.z, vAt.x) * 5. + 1.3) * .016;
      float wet = smoothstep(-.05, .05, uFlood * .92 - .17 - length(vAt.xz) + wob + (vAt.y - .37) * .3);
      diffuseColor.rgb = mix(uBase, uOn, wet);`)
      .replace("#include <emissivemap_fragment>", `
      float bevel = smoothstep(.12, .45, vUp.y) * (1. - smoothstep(.86, .99, vUp.y));
      totalEmissiveRadiance += uRim * bevel * uRimOn;
      totalEmissiveRadiance += vec3(1.) * bevel * uHover * .9 + uOn * wet * uSelf;
      totalEmissiveRadiance += vec3(1., .42, .02) * uWarm * (.1 + .55 * (1. - smoothstep(0., .4, vAt.y)) * (1. - step(.9, vUp.y)));`);
  };
  m.customProgramCacheKey = () => "cell";
  return { m, u, k };
}

type Node = ReturnType<typeof skin> & {
  mesh: { position: { y: number } };
  x: number; z: number; y: number; vy: number; hover: number; rise: number; over: boolean;
};

export type Scene = ReturnType<typeof createScene>;

export function createScene(canvas: HTMLCanvasElement) {
  const gl = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
  gl.shadowMap.enabled = true;
  gl.shadowMap.type = THREE.VSMShadowMap;
  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(REACH, 1, 1, 90);
  scene.background = C("#0f3a2d");

  // light: a big soft window over a dark green room, for the glaze to catch
  const room = new THREE.Scene();
  room.background = C("#16382c");
  const glow = (w: number, h: number, x: number, y: number, z: number, c: string, i: number) => {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: C(c).multiplyScalar(i), side: THREE.DoubleSide }));
    p.position.set(x, y, z);
    p.lookAt(0, 0, 0);
    room.add(p);
  };
  glow(12, 2.2, -2, 5, -10, "#ffffff", 6);
  glow(3, 8, 11, 4, 1, "#d5f2e4", 2);
  glow(10, 2, 0, 3, 11, "#fff0cc", 1.1);
  const pm = new THREE.PMREMGenerator(gl);
  scene.environment = pm.fromScene(room, 0.035).texture;
  scene.environmentIntensity = 0.8;

  const sun = new THREE.DirectionalLight("#fffaf2", 2.7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(3072, 2048);
  sun.shadow.radius = 7;
  sun.shadow.blurSamples = 14;
  sun.shadow.bias = -0.0004;
  Object.assign(sun.shadow.camera, { left: -10, right: 10, top: 8, bottom: -8, near: 1, far: 26 });
  scene.add(sun, sun.target);
  const lamp = new THREE.PointLight("#ffe7b0", 0, 4.5, 1.6);
  scene.add(lamp);

  // the floor: plain, with a comb that only shows where light runs over it
  const fu = {
    uPool: { value: BOARD.map((b) => new THREE.Vector2(...b)) },
    uGlow: { value: [...Array(GLOWS)].map(() => new THREE.Vector4()) },
    uPoint: { value: new THREE.Vector3(0, 0, 0) }, uRing: { value: new THREE.Vector4(0, 0, 0, 0) },
  };
  const fm = new THREE.MeshStandardMaterial({ color: "#0e3d30", roughness: 0.92, metalness: 0, envMapIntensity: 0.25 });
  fm.onBeforeCompile = (s: { uniforms: object; vertexShader: string; fragmentShader: string }) => {
    Object.assign(s.uniforms, fu);
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec2 vF;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvF = (modelMatrix * vec4(position, 1.)).xz;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
      varying vec2 vF; uniform vec2 uPool[7]; uniform vec4 uGlow[${GLOWS}]; uniform vec3 uPoint; uniform vec4 uRing;
      float comb(vec2 q) { vec2 r = vec2(1., 1.7320508), h = r * .5; q += h; vec2 a = mod(q, r) - h, b = mod(q - h, r) - h; vec2 g = abs(dot(a, a) < dot(b, b) ? a : b); return .5 - max(dot(g, normalize(r)), g.x); }
      float smn(float a, float b, float k) { float h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25; }`)
      .replace("#include <color_fragment>", `
      float basin = 9.; for (int i = 0; i < 7; i++) basin = smn(basin, length(vF - uPool[i]) - .5, .3);
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.018, .075, .058), smoothstep(.16, -.02, basin));`)
      .replace("#include <emissivemap_fragment>", `
      float line = 1. - smoothstep(.0, .022, comb(vF) - .004);
      float near = exp(-dot(vF - uPoint.xy, vF - uPoint.xy) / 1.5) * uPoint.z;
      float rd = length(vF - uRing.xy) - uRing.z;
      float ring = exp(-rd * rd / .22) * uRing.w;
      totalEmissiveRadiance += vec3(.17, .42, .31) * line * near * .3;
      totalEmissiveRadiance += vec3(1., .62, .12) * (line * .9 + .07) * ring;
      for (int i = 0; i < ${GLOWS}; i++) { vec2 q = vF - uGlow[i].xy; totalEmissiveRadiance += (uGlow[i].w > .5 ? vec3(.5, .22, .02) : vec3(.12, .2, .14)) * uGlow[i].z * .2 / (1. + dot(q, q) * 9. + dot(q, q) * dot(q, q) * 6.); }`);
  };
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 40), fm);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  // the milk in the case board: a real surface, so the cells around it hold it in and cast shade on it
  const pu = { uPool: fu.uPool, uFill: { value: Array(7).fill(0) as number[] } };
  const pmat = new THREE.MeshPhysicalMaterial({ color: "#fffdf7", emissive: "#fffaf0", emissiveIntensity: 0.2,
    roughness: 0.5, clearcoat: 0.35, clearcoatRoughness: 0.25, envMapIntensity: 0.55, transparent: true });
  pmat.onBeforeCompile = (s: { uniforms: object; vertexShader: string; fragmentShader: string }) => {
    Object.assign(s.uniforms, pu);
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec2 vF;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvF = (modelMatrix * vec4(position, 1.)).xz;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
      varying vec2 vF; uniform vec2 uPool[7]; uniform float uFill[7];
      float smn(float a, float b, float k) { float h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25; }
      float milk(vec2 p) { float d = 9.; for (int i = 0; i < 7; i++) if (uFill[i] > .002) d = smn(d, length(p - uPool[i]) - uFill[i] * .66, .34); return d; }`)
      .replace("#include <color_fragment>",
        "float md = milk(vF), ma = fwidth(md) * .75; diffuseColor.a = 1. - smoothstep(-ma, ma, md); if (diffuseColor.a < .004) discard;")
      .replace("#include <normal_fragment_begin>", `#include <normal_fragment_begin>
      vec2 mg = vec2(milk(vF + vec2(.01, 0.)) - md, milk(vF + vec2(0., .01)) - md) / .01; float ms = 1. - clamp(-md / .13, 0., 1.);
      normal = normalize(normal + (viewMatrix * vec4(mg.x, 0., mg.y, 0.)).xyz * ms * ms * 1.1);`);
  };
  const milk = new THREE.Mesh(new THREE.PlaneGeometry(4.6, 4.6), pmat);
  milk.rotation.x = -Math.PI / 2;
  milk.position.y = MILK_AT;
  milk.receiveShadow = true;
  scene.add(milk);
  milk.customDepthMaterial = new THREE.MeshDepthMaterial({ colorWrite: false, depthWrite: false }); // it catches shade, casts none

  const hex = prism(hexShape(1 / Math.sqrt(3) - 0.022, 0.1)), round = new THREE.Shape();
  round.absarc(0, 0, 0.5, 0, Math.PI * 2);
  const puck = prism(round, 72);
  const nodes: Record<string, Node> = {};
  for (const id of [...IDS, "man"]) {
    const s = skin(id === "man" ? "man" : P[id][3]), mesh = new THREE.Mesh(id === "man" ? puck : hex, s.m);
    const [x, z] = id === "man" ? MAN : place(id);
    mesh.position.set(x, -0.6, z);
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
    nodes[id] = { ...s, mesh, x, z, y: -0.6, vy: 0, hover: 0, rise: 0, over: false };
  }

  const A = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, samples: 4 });
  const v4 = (n: number) => [...Array(n)].map(() => new THREE.Vector4());
  const U = {
    uScene: { value: A.texture }, uRes: { value: new THREE.Vector2() }, uInv: { value: new THREE.Matrix4() },
    uEye: { value: cam.position }, uTop: { value: TOP }, uMilkAt: { value: MILK_AT }, uWpp: { value: 0.01 },
    uDrop: { value: v4(MAX_DROPS) }, uShade: { value: v4(MAX_DROPS) }, uCount: { value: 0 },
    uBoard: { value: Array(7).fill(0) as number[] }, uBoardAt: { value: fu.uPool.value },
    uEdge: { value: new THREE.Vector2(0, 1e5) }, uSway: { value: 0 }, uBulge: { value: new THREE.Vector3(0, 0, 60) },
    uWave: { value: new THREE.Vector3() }, uQuiet: { value: 0 }, uFoot: { value: 1e5 },
    uMan: { value: new THREE.Vector2(...MAN) },
  };
  const flat = new THREE.Scene(), eye = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  flat.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ uniforms: U, fragmentShader: liquid,
    depthTest: false, depthWrite: false,
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }" })));

  let W = 1, Hh = 1;
  const view = { x: 0, z: 0, dist: 20, tilt: 0.4, yaw: 0, cx: 0, cy: 0 };
  const tmp = new THREE.Vector3(), ray = new THREE.Vector3();

  function resize(w: number, h: number, r: number) {
    W = w;
    Hh = h;
    gl.setPixelRatio(r);
    gl.setSize(w, h, false);
    A.setSize(w * r, h * r);
    cam.aspect = w / h;
  }
  function aim() {
    const { x, z, dist, tilt, yaw, cx, cy } = view;
    cam.position.set(x + dist * Math.sin(tilt) * Math.sin(yaw), dist * Math.cos(tilt), z + dist * Math.sin(tilt) * Math.cos(yaw));
    cam.up.set(-Math.sin(yaw), 0, -Math.cos(yaw));
    cam.lookAt(x, TOP, z);
    cam.setViewOffset(W, Hh, W / 2 - cx, Hh / 2 - cy, W, Hh);
    cam.updateMatrixWorld();
    U.uInv.value.multiplyMatrices(cam.matrixWorld, cam.projectionMatrixInverse);
  }
  const project = (x: number, y: number, z: number, out: number[] = []) => {
    tmp.set(x, y, z).project(cam);
    out[0] = ((tmp.x + 1) / 2) * W;
    out[1] = ((1 - tmp.y) / 2) * Hh;
    return out;
  };
  function unproject(sx: number, sy: number, y = TOP): Point {
    ray.set((sx / W) * 2 - 1, 1 - (sy / Hh) * 2, 1).unproject(cam).sub(cam.position);
    const k = (y - cam.position.y) / ray.y;
    return [cam.position.x + ray.x * k, cam.position.z + ray.z * k];
  }

  /** how far back the camera must stand for the whole hive to fit a box of w x h css px. */
  function fit(w: number, h: number, tilt: number) {
    const f = (Math.tan((REACH * Math.PI) / 360) * 2) / Hh;
    return Math.max(11.75 / (w * f), (4.95 * Math.cos(tilt) + 0.5) / (h * f)) + 1.1;
  }

  const idle: Cell = { on: 0, done: 0, ai: false, dip: 0 };
  /** one frame. returns true while anything is still settling. */
  function draw(s: Frame, dt: number, running: number) {
    let busy = false, g = 0;
    const step = Math.min(dt, 1 / 30);
    for (const id of [...IDS, "man"]) {
      const n = nodes[id], c = (id === "man" ? s.man : s.cells?.[id]) || idle, k = n.k;
      const run = running, lit = Math.max(c.on, c.done), hasLlm = id !== "man" && P[id][3] === "llm";
      const done = hasLlm && !c.ai && lit > 0 ? INK.code.done : k.done, on = hasLlm && !c.ai && lit > 0 ? INK.code.on : k.on;
      n.u.uBase.value.copy(k.idle).lerp(k.off, run).lerp(done, c.done * run);
      n.u.uOn.value.copy(on);
      n.u.uFlood.value = c.on * run;
      n.u.uRimOn.value = mix(id === "man" ? 0.8 : 0, (1 - lit) * (id === "man" ? 0.8 : 0.5), run) * n.rise;
      n.u.uWarm.value = hasLlm ? mix(0.55, c.ai ? 0.5 * c.done + 0.9 * c.on : 0, run) : id === "man" ? c.on * 0.4 : 0;
      let ring = 0;
      if (s.ring) {
        const q = Math.hypot(n.x - s.ring.at[0], n.z - s.ring.at[1]) - s.ring.q * 13;
        ring = 0.26 * Math.exp((-q * q) / 0.5);
      }
      const want = (n.rise - 1) * 0.7 + mix(0, -0.13 * (1 - lit) + 0.17 * c.on, run) - c.dip * 0.16 + n.hover * 0.07 + ring
        + (s.breath ? s.breath(n.x, n.z) : 0);
      n.vy += ((want - n.y) * 190 - n.vy * 19) * step;
      n.y += n.vy * step;
      if (Math.abs(want - n.y) > 0.0012 || Math.abs(n.vy) > 0.004) busy = true;
      else if (!s.ring) {
        n.y = want;
        n.vy = 0;
      }
      const hv = n.over ? 1 : 0;
      n.hover += (hv - n.hover) * Math.min(1, dt * 12);
      if (Math.abs(hv - n.hover) > 0.01) busy = true;
      else n.hover = hv;
      const shine = Math.max(lit * run, 1 - run);
      n.m.clearcoat = 0.04 + 0.38 * shine;
      n.m.specularIntensity = 0.25 + 0.75 * shine;
      n.u.uHover.value = n.hover * (lit > 0.5 ? 0.25 : 0.5) + c.on * run * (hasLlm ? 0.55 : 0.3);
      n.mesh.position.y = n.y;
      const w = mix(hasLlm ? 0.8 : 0, lit * (c.ai ? 1 : 0.55) + c.on * 0.5, run) * n.rise;
      fu.uGlow.value[g++].set(n.x, n.z, id === "man" ? c.on * 1.4 : w, (hasLlm && (c.ai || !run)) || id === "man" ? 1 : 0);
    }
    const az = -2.25 + (s.sun || 0) * Math.PI * 2, low = Math.sin((s.sun || 0) * Math.PI);
    sun.position.set(Math.cos(az) * (6 + 3 * low), 10 - 5.5 * low, Math.sin(az) * (6 + 3 * low));
    sun.intensity = 2.7 - 0.6 * low;
    if (s.ring) fu.uRing.value.set(s.ring.at[0], s.ring.at[1], s.ring.q * 13,
      Math.sin(Math.PI * Math.min(1, s.ring.q * 1.05)) ** 0.6 || 0);
    else fu.uRing.value.set(0, 0, 0, 0);
    const [px, pz, pon] = s.pointer ?? [0, 0, 0];
    fu.uPoint.value.set(px, pz, pon);
    lamp.position.set(px, 1.5, pz);
    lamp.intensity = 5 * pon;
    const drops = s.drops || [];
    U.uCount.value = drops.length;
    drops.forEach((d, i) => {
      U.uDrop.value[i].set(d.x, d.z, d.r, d.tint);
      U.uShade.value[i].set(d.x + 0.1 + 0.42 * d.lift, d.z + 0.12 + 0.55 * d.lift, d.r * 0.92, 0.16 + 0.5 * d.lift);
    });
    (s.board || []).forEach((b, i) => {
      U.uBoard.value[i] = pu.uFill.value[i] = b;
    });
    milk.visible = (s.board || []).some((b) => b > 0.002);
    U.uQuiet.value = s.quiet || 0;
    const [l] = project(view.x, TOP, view.z), [r] = project(view.x + 1, TOP, view.z);
    U.uWpp.value = 1 / Math.max(1, Math.abs(r - l));
    U.uRes.value.set(W, Hh);
    gl.setRenderTarget(A);
    gl.render(scene, cam);
    gl.setRenderTarget(null);
    gl.render(flat, eye);
    return busy;
  }

  function dispose() {
    gl.dispose();
    gl.forceContextLoss();
    A.dispose();
    pm.dispose();
  }

  return { nodes, view, U, resize, aim, fit, project, unproject, draw, dispose };
}
