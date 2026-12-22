#version 300 es
precision highp float;
in vec2 q; in vec2 w; flat in vec4 B; flat in vec4 C; flat in vec2 Z; uniform vec2 uLight; uniform float uShade; out vec4 o;
void main(){
  if(uShade>.5){ float s=smoothstep(1.35,.55,length(q-vec2(.10,.16)*(1.+Z.y*.03)))*B.z*(.20+.5*smoothstep(0.,40.,Z.y)); o=vec4(vec3(0.,.03,.02)*s,s); return; }
  float f=pow(max(0.,1.-length(q)/2.6),2.4)*smoothstep(.1,.8,B.x)*B.z;
  float rim=(floor(C.z)-1000.*step(1000.,C.z))/100.; f=max(f,pow(max(0.,1.-length(q)/2.6),2.4)*B.z*rim*.7); o=vec4(mix(vec3(.95,.60,.12)*.085,vec3(1.,.30,.20)*.26,max(B.y,rim))*f,0.);
}
