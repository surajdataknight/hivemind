// the comb: every cell is a hexagonal well seen from above, traced per pixel (its walls, then whatever is in it). the
// paper on the left is drawn here too, with the drop that carries a chat into it: one surface, joined with a smooth
// minimum

import cellFrag from "./shaders/cell.frag?raw";
import combVert from "./shaders/comb.vert?raw";
import fullVert from "./shaders/full.vert?raw";
import groundFrag from "./shaders/ground.frag?raw";
import haloFrag from "./shaders/halo.frag?raw";
import paperFrag from "./shaders/paper.frag?raw";

export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];
/** one frame: where the eye and the light are, and the paper's edge, drop, tint, bulge and wave */
export type Frame = { eye: Vec3; light: [number, number]; time: number; edge: number; drop: Vec4; tint: Vec3;
  bulge: Vec3; wave: Vec3 };
/** 12 floats a cell in `data`: x, y, z, radius, level, bad, alpha, selected, slosh x, slosh y, seed, hover */
export type Comb = { data: Float32Array; size: (w: number, h: number) => void; draw: (n: number, f: Frame) => void;
  lost: () => boolean };

type Program = { p: WebGLProgram; u: Record<string, WebGLUniformLocation | null> };

export function makeGL(canvas: HTMLCanvasElement, max: number): Comb | null {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
  if (!gl) return null;
  const prog = (vs: string, fs: string): Program => {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const x = gl.createShader(t);
      if (!x) throw new Error("no shader");
      gl.shaderSource(x, s);
      gl.compileShader(x);
      if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x) || "a shader failed");
      gl.attachShader(p, x);
    }
    gl.linkProgram(p);
    const u: Program["u"] = {};
    for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i--;) {
      const n = gl.getActiveUniform(p, i)?.name;
      if (n) u[n] = gl.getUniformLocation(p, n);
    }
    return { p, u };
  };
  const cell = prog(combVert, cellFrag),
    halo = prog(combVert, haloFrag),
    ground = prog(fullVert, groundFrag),
    paper = prog(fullVert, paperFrag);
  const data = new Float32Array(max * 12),
    quad = gl.createBuffer(),
    inst = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, inst);
  gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);
  for (let i = 1; i < 4; i++) {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribDivisor(i, 1);
    gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 48, (i - 1) * 16);
  }
  gl.enable(gl.BLEND);
  let W = 1,
    Hh = 1;
  return {
    data,
    lost: () => gl.isContextLost(),
    size(w, h) {
      W = w;
      Hh = h;
      const r = Math.min(devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * r);
      canvas.height = Math.round(h * r);
      gl.viewport(0, 0, canvas.width, canvas.height);
    },
    draw(n, f) {
      gl.bindBuffer(gl.ARRAY_BUFFER, inst);
      if (n) gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, n * 12);
      const use = (q: Program) => {
        gl.useProgram(q.p);
        const u = q.u;
        if (u.uRes) gl.uniform2f(u.uRes, W, Hh);
        if (u.uEye) gl.uniform3f(u.uEye, ...f.eye);
        if (u.uLight) gl.uniform2f(u.uLight, f.light[0], f.light[1]);
        if (u.uTime) gl.uniform1f(u.uTime, f.time);
        return u;
      };
      const cells = () => gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n),
        full = () => gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disable(gl.BLEND);
      use(ground);
      full();
      gl.enable(gl.BLEND);
      let u = use(halo);
      gl.uniform1f(u.uGrow, 2.6);
      gl.uniform1f(u.uShade, 0);
      gl.blendFunc(gl.ONE, gl.ONE);
      cells();
      gl.uniform1f(u.uGrow, 1.6);
      gl.uniform1f(u.uShade, 1);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      cells();
      u = use(cell);
      gl.uniform1f(u.uGrow, 1.04);
      cells();
      u = use(paper);
      gl.uniform1f(u.uEdge, f.edge);
      gl.uniform4f(u.uDrop, ...f.drop);
      gl.uniform3f(u.uTint, ...f.tint);
      gl.uniform3f(u.uBulge, ...f.bulge);
      gl.uniform3f(u.uWave, ...f.wave);
      full();
    },
  };
}
