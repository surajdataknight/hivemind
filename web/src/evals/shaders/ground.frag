#version 300 es
precision highp float; in vec2 u; uniform vec2 uRes; uniform vec2 uLight; out vec4 o;
float n(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
void main(){
  vec2 p=vec2(u.x,1.-u.y)*uRes; float g=exp(-dot(p-uLight,p-uLight)/280000.), v=length((u-vec2(.62,.46))*vec2(1.1,1.));
  vec3 c=mix(vec3(.066,.243,.190),vec3(.043,.172,.133),smoothstep(.1,.85,v))+vec3(.016,.030,.024)*g; o=vec4(c+(n(p)-.5)/110.,1.);
}
