// Draw a layer onto the canvas through a (perspective) homography, with motion blur and anti-aliased edges.
uniform mat3 inv[32];      // canvas px -> layer px
uniform int count;
uniform vec2 layer;        // full layer size (with padding) in layer px units
uniform float opacity;
uniform int cubic;
vec4 bicubic(vec2 p){
  vec2 sz=vec2(textureSize(tex,0)),q=p*sz-.5,f=fract(q);q-=f;
  vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f);
  vec2 w12=w1+w2,o=w2/w12;vec2 a=(q-.5)/sz,b=(q+.5+o)/sz,c=(q+2.5)/sz;
  vec4 r=textureLod(tex,vec2(a.x,b.y),0.)*w0.x*w12.y+textureLod(tex,vec2(b.x,a.y),0.)*w12.x*w0.y+textureLod(tex,b,0.)*w12.x*w12.y+textureLod(tex,vec2(c.x,b.y),0.)*w3.x*w12.y+textureLod(tex,vec2(b.x,c.y),0.)*w12.x*w3.y;
  float s=w0.x*w12.y+w12.x*w0.y+w12.x*w12.y+w3.x*w12.y+w12.x*w3.y;return max(r/s,0.);
}
vec4 one(mat3 m,vec2 px){
  vec3 h=m*vec3(px,1.);if(h.z<=1e-6)return vec4(0);
  vec2 p=h.xy/h.z;
  vec3 hx=m*vec3(px+vec2(1,0),1.),hy=m*vec3(px+vec2(0,1),1.);
  vec2 dx=hx.xy/hx.z-p,dy=hy.xy/hy.z-p;
  vec2 w=max(abs(dx)+abs(dy),1e-5);
  vec2 e=min(p,layer-p)/w+.5;float cov=sat(e.x)*sat(e.y);if(cov<=0.)return vec4(0);
  vec2 q=clamp(p/layer,vec2(0),vec2(1));
  float mag=max(length(dx),length(dy))*float(textureSize(tex,0).x)/layer.x;
  vec4 c=(cubic==1&&mag<.8)?bicubic(q):textureGrad(tex,q,dx/layer,dy/layer);
  return c*cov;
}
void main(){
  vec2 px=uv*res;vec4 s=vec4(0);
  for(int i=0;i<count;i++)s+=one(inv[i],px);
  fragColor=s/float(count)*opacity;
}
