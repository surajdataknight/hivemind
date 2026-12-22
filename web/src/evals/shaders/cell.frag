#version 300 es
precision highp float;
in vec2 q; in vec2 w; flat in vec4 B; flat in vec4 C; flat in vec2 Z;
uniform vec3 uEye; uniform vec2 uLight; uniform float uTime; out vec4 o;
const float H=.8660254;
float hx(vec2 p){ p=abs(p); vec3 v=vec3(p.x,abs(p.x*.5+p.y*H),abs(p.x*.5-p.y*H)); v=pow(max(v,1e-4),vec3(16.)); return pow(v.x+v.y+v.z,1./16.); }
void main(){
  float level=B.x, bad=B.y, alpha=B.z, sel=B.w, R=Z.x, lv1=step(1000.,C.z), rim=(floor(C.z)-1000.*lv1)/100.;
  float d=hx(q), aa=max(1.1/R,.012), outer=H-1.15/R, a=outer-mix(.085,.12,max(sel,rim));
  float cover=(1.-smoothstep(outer-aa,outer+aa*.2,d))*alpha; if(cover<.004) discard;
  vec2 v=(w-uEye.xy)/uEye.z*1.5*mix(1.,.22,lv1*smoothstep(0.,.12,level)), lv=(uLight-w)/760.;
  vec3 L=normalize(vec3(lv,1.)), V=normalize(vec3((uEye.xy-w)/uEye.z,1.));
  float glow=exp(-dot(lv,lv)*1.1);
  vec3 deep=mix(vec3(.80,.43,.03),vec3(.62,.10,.07),bad), mid=mix(vec3(.969,.71,.173),vec3(.949,.333,.239),bad), pale=mix(vec3(1.,.80,.36),vec3(1.,.56,.45),bad);
  float tw=9.; vec2 wn=vec2(0.); vec2 N[3]=vec2[3](vec2(1.,0.),vec2(.5,H),vec2(.5,-H));
  for(int i=0;i<3;i++){ float s=dot(v,N[i]), g=s<0.?-1.:1., t=(a-g*dot(q,N[i]))/max(abs(s),1e-4); if(t<tw){tw=t;wn=-g*N[i];} }
  float h=mix(1.35,.16,level); vec3 col;
  if(tw>h){
    vec2 p=q+v*h; float e=clamp(hx(p)/a,0.,1.); vec2 g=p/max(length(p),.001);
    float full=smoothstep(.03,.2,level);
    float rip=sin(p.x*5.+uTime*1.1+fract(C.z)*40.)*.018+sin(p.y*6.-uTime*.9+fract(C.z)*17.)*.018;
    // right: honey, which climbs its walls. wrong: a dome that stands proud, so the two differ in shape as well as colour
    vec2 cave=-g*pow(e,5.)*.85, dome=g*pow(e,1.6)*.95;
    vec3 n=normalize(vec3(mix(cave,dome,bad)+C.xy+rip,1.));
    float lam=max(dot(n,L),0.), sp=pow(max(dot(n,normalize(L+V)),0.),mix(240.,46.,bad));
    vec3 r=reflect(-V,n); float win=smoothstep(.16,.0,abs(r.x+.30))*smoothstep(.22,.02,abs(r.y+.40));
    float thick=mix(1.-pow(e,3.)*.75,1.-pow(e,2.5)*.6,bad);
    vec3 liq=mix(deep,mid,thick); liq=mix(liq,pale,(.26+.12*glow)*thick*(.4+.6*lam)); liq*=.86+.15*lam;
    liq+=vec3(1.,.95,.82)*(sp*mix(.17,.30,bad)*(.35+.7*glow)+win*mix(.24,.34,bad));
    liq=mix(liq,deep*.72,smoothstep(.86,1.,e)*.55*(1.-bad));
    vec3 flo=vec3(.030,.135,.105)*(1.15-.45*e)+vec3(.02,.05,.04)*glow;
    liq=mix(liq,mix(vec3(.30,.215,.055),vec3(.30,.10,.07),bad)*(.75+.4*glow)+liq*.16,lv1*(1.-smoothstep(.12,.86,level)));
    col=mix(flo,liq,full);
  } else {
    float dep=tw/1.35, face=.5+.5*dot(wn,normalize(lv+vec2(.001)));
    col=mix(vec3(.125,.345,.28),vec3(.032,.14,.112),smoothstep(0.,.95,dep))*(.62+.5*face+.35*glow);
    col=mix(col,mix(deep,mid,.35)*(.62+.45*face),smoothstep(.25,.8,level)*.92);
  }
  float lip=smoothstep(a-aa*1.2,a+aa*.4,d);
  if(lip>0.){
    float t=clamp((d-a)/(outer-a),0.,1.)*2.-1.; vec2 g=q/max(length(q),.001); vec3 n=normalize(vec3(g*t*.9,1.)); float lam=max(dot(n,L),0.);
    float full=smoothstep(.1,.6,level); vec3 wax=mix(vec3(.165,.41,.335),mix(vec3(.80,.60,.24),vec3(.80,.33,.25),bad),full*.86); wax=mix(wax,vec3(.96,.31,.21),rim);
    vec3 lc=wax*(.60+.52*lam+.26*glow)+pow(lam,30.)*.12; lc=mix(lc,vec3(1.,.992,.965),sel); col=mix(col,lc,lip);
  }
  col*=1.+C.w*.10; o=vec4(col*cover,cover);
}
