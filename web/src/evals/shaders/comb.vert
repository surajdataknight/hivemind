#version 300 es
layout(location=0) in vec2 k; layout(location=1) in vec4 a; layout(location=2) in vec4 b; layout(location=3) in vec4 c;
uniform vec2 uRes; uniform vec3 uEye; uniform float uGrow;
out vec2 q; out vec2 w; flat out vec4 B; flat out vec4 C; flat out vec2 Z;
void main(){
  float s=uEye.z/(uEye.z-a.z); vec2 m=uEye.xy+(a.xy-uEye.xy)*s;
  q=k*uGrow; w=m+q*a.w*s; B=b; C=c; Z=vec2(a.w*s,a.z);
  gl_Position=vec4(w/uRes*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);
}
