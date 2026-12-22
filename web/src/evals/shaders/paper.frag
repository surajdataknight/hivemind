#version 300 es
precision highp float; in vec2 u;
uniform vec2 uRes; uniform float uEdge; uniform vec4 uDrop; uniform vec3 uTint; uniform vec3 uBulge; uniform vec3 uWave; out vec4 o;
float sm(float a,float b,float k){ float h=max(k-abs(a-b),0.)/k; return min(a,b)-h*h*k*.25; }
float edge(float y){ float b=(y-uBulge.x)/uBulge.z, a=abs(y-uWave.x); return uEdge+uBulge.y*exp(-b*b)+uWave.y*cos(a*.03-uWave.z)*exp(-a/170.); }
float f(vec2 p){ float d=p.x-edge(p.y); return uDrop.z>0.?sm(d,length(p-uDrop.xy)-uDrop.z,46.):d; }
void main(){
  vec2 p=vec2(u.x,1.-u.y)*uRes; if(uEdge<1.) discard;
  float d=f(p), sh=.30*exp(-max(d,0.)/11.)+.16*exp(-max(d,0.)/46.);
  vec2 g=normalize(vec2(f(p+vec2(1.,0.))-f(p-vec2(1.,0.)),f(p+vec2(0.,1.))-f(p-vec2(0.,1.)))+1e-5);
  float st=pow(1.-clamp(-d/13.,0.,1.),2.), t=uDrop.z>0.?uDrop.w*smoothstep(26.,-6.,length(p-uDrop.xy)-uDrop.z):0.;
  vec3 c=mix(vec3(1.,.992,.965),uTint,t); float lit=dot(g,normalize(vec2(-.5,-.75)));
  c*=1.-.20*st*(.5-.5*lit); c+=st*max(lit,0.)*.12*t;
 if(t>0.){ vec2 m=(p-uDrop.xy)/max(uDrop.z,1.); float r2=min(dot(m,m),1.); vec3 n=normalize(vec3(m,sqrt(1.-r2)+.15)); float l=dot(n,normalize(vec3(-.45,-.6,.66)));
  c*=mix(1.,.66+.42*max(l,0.),t); c+=t*(.75*pow(max(l,0.),34.)+.10*pow(r2,3.)); }
  float cv=1.-smoothstep(-.7,.7,d); o=vec4(mix(vec3(0.,.05,.035)*sh,c,cv),mix(sh,1.,cv));
}
