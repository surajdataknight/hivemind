// the last pass: lays the liquid over the 3d hive. the chat's own paper, the drops that leave it and the
// case board they fill are one distance field, joined with a smooth minimum, so a drop stretches off the
// paper, pinches and lets go.
precision highp float;
uniform sampler2D uScene;
uniform vec2 uRes;            // css px
uniform mat4 uInv;            // clip → world
uniform vec3 uEye;
uniform float uTop, uMilkAt, uWpp;   // heights of the cells' tops and of the board's milk; world units per css px
uniform vec4 uDrop[28];       // x, z, radius, tint (1 = honey)
uniform vec4 uShade[28];      // the same drops' shadows: x, z, radius, softness
uniform int uCount;
uniform float uBoard[7];
uniform vec2 uBoardAt[7];
uniform vec2 uEdge;           // the two papers' edges, css px: left sheet, right sheet
uniform float uSway;          // the right sheet's edge bends while it moves
uniform vec3 uBulge;          // y, px out, half height
uniform vec3 uWave;           // y, px, phase: the ring after something lands back on the paper
uniform float uQuiet, uFoot;
uniform vec2 uMan;
varying vec2 vUv;

const vec3 MILK = vec3(1., .9922, .9647);
const vec3 HONEY = vec3(1., .769, .294);

float sm(float a, float b, float k) { float h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25; }

float paper(vec2 s) {
  float b = (s.y - uBulge.x) / uBulge.z, e = uEdge.x + uBulge.y * exp(-b * b);
  float a = abs(s.y - uWave.x);
  e += uWave.y * cos(a * .03 - uWave.z) * exp(-a / 170.);
  float r = uEdge.y + uSway * sin(s.y / uRes.y * 3.1416);
  return min(s.x - e, r - s.x) * uWpp;
}
float pool(vec2 p) {
  float d = 9.;
  for (int i = 0; i < 7; i++) if (uBoard[i] > .002) d = sm(d, length(p - uBoardAt[i]) - uBoard[i] * .66, .34);
  return d;
}
// soft > 0 rounds the middle of each drop, so its shading has no dimple; the outline always uses 0
float drops(vec2 p, float d, float soft) {
  for (int i = 0; i < 28; i++) { if (i >= uCount) break; vec3 q = uDrop[i].xyz; vec2 v = p - q.xy; d = sm(d, sqrt(dot(v, v) + soft * q.z * q.z) - q.z, .18); }
  return d;
}
float field(vec2 p, vec2 s, float soft) { return drops(p, paper(s), soft); }
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

// khronos pbr neutral: rolls off highlights and keeps hues where the palette put them
vec3 neutral(vec3 c) {
  float x = min(c.r, min(c.g, c.b)), o = x < .08 ? x - 6.25 * x * x : .04;
  c -= o; float p = max(c.r, max(c.g, c.b));
  if (p < .76) return c;
  float d = .24, n = 1. - d * d / (p + d - .76); c *= n / p;
  float g = 1. - 1. / (.15 * (p - n) + 1.);
  return mix(c, vec3(n), g);
}
vec3 srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, 0.), vec3(1. / 2.4)) - .055, step(.0031308, c)); }

void main() {
  vec2 s = vec2(vUv.x, 1. - vUv.y) * uRes;
  vec4 far = uInv * vec4(vUv * 2. - 1., 1., 1.);
  vec3 ray = far.xyz / far.w - uEye;
  vec2 p = (uEye + ray * (uTop - uEye.y) / ray.y).xz, p2 = (uEye + ray * (uMilkAt - uEye.y) / ray.y).xz;

  vec3 c = srgb(neutral(texture2D(uScene, vUv).rgb));

  // a person is deciding: the hive waits in the dark, the light stays on them
  float spot = exp(-dot(p - uMan, p - uMan) / 2.2);
  c *= mix(1., .5 + .7 * spot, uQuiet);

  // the words at the foot need a calm ground
  c = mix(c, vec3(.055, .212, .168), smoothstep(uFoot - 70., uFoot + 12., s.y));

  // shadows first, then the liquid itself
  float sh = 9.;
  for (int i = 0; i < 28; i++) { if (i >= uCount) break; vec4 q = uShade[i]; sh = min(sh, (length(p - q.xy) - q.z) / q.w); }
  float shade = .42 * (1. - smoothstep(-.6, 1., sh));
  float by = 1. - smoothstep(0., .5, max(paper(s - vec2(2., 0.)), 0.));
  shade = max(shade, .38 * by * by);
  c *= 1. - shade * vec3(1., .9, .93);

  float d = field(p, s, 0.), aa = uWpp * .75;
  float near = pool(p2);
  float lone = drops(p, 9., 0.);
  if (near > 0. && lone < .18) d = min(d, sm(lone, near, .2) + .02 * smoothstep(.0, .18, lone));            // a finding stretches towards the milk before it joins
  float cover = 1. - smoothstep(-aa, aa, d);
  if (cover > 0.) {
    vec2 e = vec2(1.5, 0.); float f0 = field(p, s, .5);
    vec2 g = vec2(field(p + e.xy * uWpp, s + e.xy, .5) - f0, field(p + e.yx * uWpp, s + e.yx, .5) - f0) / (1.5 * uWpp);
    float tint = 0., all = exp(-9. * paper(s));
    for (int i = 0; i < 28; i++) { if (i >= uCount) break; float w = exp(-9. * (length(p - uDrop[i].xy) - uDrop[i].z)); tint += w * uDrop[i].w; all += w; }
    tint /= max(all, 1e-4);
    float bead = smoothstep(.1, -.1, drops(p, 9., 0.) + .02);                 // a loose drop is rounder than a sheet of paper
    float depth = clamp(-d / mix(.15, .3, bead), 0., 1.), steep = 1. - depth; steep *= mix(steep, 1., .35 * bead);
    vec3 n = normalize(vec3(g * steep * 1.5, 1.));
    vec3 body = mix(MILK, HONEY, tint);
    float lit = dot(n, normalize(vec3(-.45, -.6, .66)));
    vec3 l = body * (1. - mix(.34, .46, bead) * steep * smoothstep(.75, -.2, lit));
    l = mix(l, mix(vec3(.62, .74, .66), vec3(.82, .5, .06), tint), .32 * steep * smoothstep(.55, -.35, lit));
    l += mix(.5, .9, bead) * pow(max(lit, 0.), 24.) * steep * (1. - tint * .4);
    c = mix(c, l, cover);
  }

  if (cover < .5) c += (hash(gl_FragCoord.xy) - .5) / 90.;
  gl_FragColor = vec4(c, 1.);
}
