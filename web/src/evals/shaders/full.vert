#version 300 es
layout(location=0) in vec2 k; out vec2 u; void main(){ u=k*.5+.5; gl_Position=vec4(k,0.,1.); }
