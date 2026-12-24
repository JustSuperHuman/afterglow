cbuffer Frame : register(b0) {
 row_major float4x4 ViewProjection;
 row_major float4x4 World;
 float4 EyeTime;
 float4 BaseColor;
 float4 Surface; // metallic, roughness, cutout, skinning
 float4 Light; // model lift, energy, effects, overlay
 float4 PaletteA;
 float4 PaletteB;
 float4 Screen; // width, height, world, beat
 float4 Emissive;
 float4 Art; // previous world, crossfade, kick, tension
 float4 FinishA; // scan, grain, vignette, aberration
 float4 FinishB; // track, track Y, roll, roll strength
 float4 Tuning; // bloom, intensity, song time, scanline count
 float4 Layers;
 float4 PaletteC;
 float4 BandData[6];
 row_major float4x4 ShadowMatrix;
 row_major float4x4 InverseViewProjection;
 float4 StageLight; // key, rim, exposure, performer-only coverage
 float4 MaterialDetails; // normal scale, roughness floor, dielectric specular, specular antialiasing
};
cbuffer Skeleton : register(b1) { row_major float4x4 Bones[1024]; };
cbuffer FacialShapes : register(b3) { float4 MorphWeights[64]; uint MorphVertexCount; uint MorphCount; float2 MorphPadding; };
struct MorphDelta { float3 position; float3 normal; };
StructuredBuffer<MorphDelta> MorphTargets : register(t0);
Texture2D BaseMap : register(t0);
Texture2D NormalMap : register(t1);
Texture2D MetalMap : register(t2);
Texture2D EmissiveMap : register(t3);
Texture2D OcclusionMap : register(t4);
SamplerState Anisotropic : register(s0);
Texture2D ShadowMap:register(t10);
SamplerComparisonState ShadowSampler:register(s1);
struct Vertex { float3 position:POSITION; float3 normal:NORMAL; float2 uv:TEXCOORD; float4 joints:BLENDINDICES; float4 weights:BLENDWEIGHT; float4 tangent:TANGENT; float dualQuaternion:TEXCOORD1; };
// Dual-quaternion skinning, blended with the linear skin by the vertex's dualQuaternion share (rebuilt shoulders).
float4 quatOf(row_major float4x4 m) {
 float3x3 r=transpose((float3x3)m); float tr=r[0][0]+r[1][1]+r[2][2]; float4 q;
 if(tr>0){float s=sqrt(tr+1)*2;q=float4((r[2][1]-r[1][2])/s,(r[0][2]-r[2][0])/s,(r[1][0]-r[0][1])/s,.25*s);}
 else if(r[0][0]>r[1][1]&&r[0][0]>r[2][2]){float s=sqrt(1+r[0][0]-r[1][1]-r[2][2])*2;q=float4(.25*s,(r[0][1]+r[1][0])/s,(r[0][2]+r[2][0])/s,(r[2][1]-r[1][2])/s);}
 else if(r[1][1]>r[2][2]){float s=sqrt(1+r[1][1]-r[0][0]-r[2][2])*2;q=float4((r[0][1]+r[1][0])/s,.25*s,(r[1][2]+r[2][1])/s,(r[0][2]-r[2][0])/s);}
 else{float s=sqrt(1+r[2][2]-r[0][0]-r[1][1])*2;q=float4((r[0][2]+r[2][0])/s,(r[1][2]+r[2][1])/s,.25*s,(r[1][0]-r[0][1])/s);}
 return normalize(q);
}
float4 quatMul(float4 a,float4 b){return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));}
float3 quatRotate(float4 q,float3 v){return v+2*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
void dualQuaternionInfluence(uint joint,float weight,float4 pivot,inout float4 real,inout float4 dual){
 row_major float4x4 m=Bones[joint]; float4 r=quatOf(m); float4 d=.5*quatMul(float4(m[3].xyz,0),r);
 float s=dot(r,pivot)<0?-weight:weight; real+=r*s; dual+=d*s;
}
struct Pixel { float4 position:SV_Position; float3 normal:NORMAL; float2 uv:TEXCOORD0; float3 world:TEXCOORD1; float4 tangent:TEXCOORD2; };
Pixel VS(Vertex v, uint vertexId:SV_VertexID) {
 for(uint i=0;i<MorphCount;i++) {
  float weight=MorphWeights[i/4][i%4];
  if(abs(weight)>.00001) { MorphDelta delta=MorphTargets[i*MorphVertexCount+vertexId]; v.position+=delta.position*weight; v.normal+=delta.normal*weight; }
 }
 row_major float4x4 skin = Bones[(uint)v.joints.x]*v.weights.x + Bones[(uint)v.joints.y]*v.weights.y + Bones[(uint)v.joints.z]*v.weights.z + Bones[(uint)v.joints.w]*v.weights.w;
 float4 p = float4(v.position,1); float3 n=v.normal; float3 tangent=v.tangent.xyz;
 if(Surface.w>0) {
  float4 lp=mul(p,skin); float3 ln=mul(float4(n,0),skin).xyz, lt=mul(float4(tangent,0),skin).xyz;
  if(v.dualQuaternion>0) {
   float4 pivot=quatOf(Bones[(uint)v.joints.x]); float4 real=0, dual=0;
   dualQuaternionInfluence((uint)v.joints.x,v.weights.x,pivot,real,dual); dualQuaternionInfluence((uint)v.joints.y,v.weights.y,pivot,real,dual);
   dualQuaternionInfluence((uint)v.joints.z,v.weights.z,pivot,real,dual); dualQuaternionInfluence((uint)v.joints.w,v.weights.w,pivot,real,dual);
   float len=length(real); real/=len; dual/=len;
   float3 move=2*(real.w*dual.xyz-dual.w*real.xyz+cross(real.xyz,dual.xyz));
   float3 dp=quatRotate(real,v.position)+move;
   lp=float4(lerp(lp.xyz,dp,v.dualQuaternion),1); ln=lerp(ln,quatRotate(real,n),v.dualQuaternion); lt=lerp(lt,quatRotate(real,tangent),v.dualQuaternion);
  }
  p=lp; n=ln; tangent=lt;
 }
 p=mul(p,World); Pixel o; o.world=p.xyz; o.position=mul(p,ViewProjection); o.normal=normalize(mul(float4(n,0),World).xyz);
 o.tangent=float4(normalize(mul(float4(tangent,0),World).xyz),v.tangent.w); o.uv=v.uv; return o;
}
float3 aces(float3 x) { return saturate((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14)); }
Pixel ShadowVS(Vertex v,uint vertexId:SV_VertexID){Pixel p=VS(v,vertexId);p.position=mul(float4(p.world,1),ShadowMatrix);return p;}
void ShadowPS(Pixel p){clip(BaseMap.Sample(Anisotropic,p.uv).a*BaseColor.a-Surface.z);}
float Shadow(float3 position,float3 normal){if(Emissive.w<.5)return 1;float4 p=mul(float4(position+normal*.008,1),ShadowMatrix);float3 q=p.xyz/p.w;float2 uv=q.xy*float2(.5,-.5)+.5;float sum=0;uint width,height;ShadowMap.GetDimensions(width,height);[unroll]for(int y=-1;y<=1;y++)[unroll]for(int x=-1;x<=1;x++)sum+=ShadowMap.SampleCmpLevelZero(ShadowSampler,uv+float2(x,y)/width,q.z-.00025);return sum/9;}
float3 brdf(float3 albedo,float3 n,float3 v,float3 l,float3 color,float metal,float rough) {
 float3 h=normalize(v+l); float nl=saturate(dot(n,l)), nv=max(.001,saturate(dot(n,v))), nh=saturate(dot(n,h)), vh=saturate(dot(v,h));
 float a=rough*rough, a2=a*a, d=a2/(3.14159265*pow(nh*nh*(a2-1)+1,2)+.00001);
 float k=pow(rough+1,2)/8, g=nl/(nl*(1-k)+k)*nv/(nv*(1-k)+k);
 float3 f0=lerp(.04,albedo,metal), f=(f0+(1-f0)*pow(1-vh,5))*lerp(MaterialDetails.z,1,metal);
 return ((1-f)*(1-metal)*albedo/3.14159265 + d*g*f/(4*max(.001,nl*nv)))*color*nl;
}
float4 PS(Pixel p,bool front:SV_IsFrontFace):SV_Target {
 float4 base=BaseMap.Sample(Anisotropic,p.uv)*BaseColor;
 clip(base.a-Surface.z);
 float3 n=normalize(p.normal)*(front?1:-1);
 float3 tangent=p.tangent.xyz-n*dot(n,p.tangent.xyz);
 // Skinned and morphed normals no longer necessarily share their bind-pose tangent plane.
 if(dot(tangent,tangent)<.000001)tangent=cross(abs(n.y)<.99?float3(0,1,0):float3(1,0,0),n);
 float3 t=normalize(tangent),b=normalize(cross(n,t))*p.tangent.w;
 float3 nm=NormalMap.Sample(Anisotropic,p.uv).xyz*2-1;
 nm.xy*=MaterialDetails.x;
 n=normalize(n*nm.z+t*nm.x+b*nm.y);
 // Negative metallic is reserved for explicitly tagged authored cel materials.
 if(Surface.x<-.5){
  float celLight=dot(n,normalize(float3(2,3.7,4)));
  float band=Surface.x< -1.5?1:(celLight<.05?.49:(celLight<.52?.76:1));
  float3 cel=base.rgb*band*clamp(1+max(0,Light.x-1)*.22,.7,1.5);
  cel+=EmissiveMap.Sample(Anisotropic,p.uv).rgb*Emissive.rgb;
  return float4(cel*base.a,base.a);
 }
 float4 mr=MetalMap.Sample(Anisotropic,p.uv); float metal=saturate(Surface.x*mr.b),rough=clamp(max(MaterialDetails.y,Surface.y*mr.g),.08,1);
 // Filter subpixel normal variation into the hair's GGX lobe instead of isolated stage-light sparkles.
 float3 dx=ddx(n),dy=ddy(n);
 float variance=.25*(dot(dx,dx)+dot(dy,dy));
 rough=pow(saturate(pow(rough,4)+min(2*variance,.18)*MaterialDetails.w),.25);
 float3 v=normalize(EyeTime.xyz-p.world);
 float3 color=brdf(base.rgb,n,v,normalize(float3(2,3.7,4)),float3(1,.92,.95)*StageLight.x,metal,rough)*Shadow(p.world,n);
 color+=brdf(base.rgb,n,v,normalize(float3(-4,2,1)-p.world),PaletteA.rgb*1.7,metal,rough);
 color+=brdf(base.rgb,n,v,normalize(float3(2,3,-3)-p.world),PaletteB.rgb*StageLight.y,metal,rough);
 color+=base.rgb*OcclusionMap.Sample(Anisotropic,p.uv).r*(.20+.35*saturate(n.y)*.8+max(0,Light.x-1)*(.2+.45*saturate(dot(n,normalize(float3(.2,.5,1))))));
 color+=EmissiveMap.Sample(Anisotropic,p.uv).rgb*Emissive.rgb;
 return float4(color*base.a,base.a);
}
struct FullPixel { float4 position:SV_Position; float2 uv:TEXCOORD; };
struct EffectInput { float3 position:POSITION; float4 color:COLOR; float3 uv:TEXCOORD; };
struct EffectPixel { float4 position:SV_Position; float4 color:COLOR; float3 uv:TEXCOORD; };
EffectPixel EffectVS(EffectInput v){EffectPixel p;p.position=mul(float4(v.position,1),ViewProjection);p.color=v.color;p.uv=v.uv;return p;}
float4 EffectPS(EffectPixel p):SV_Target {float alpha=p.color.a;if(p.uv.z>.5){float r=length(p.uv.xy);clip(1-r);alpha*=pow(1-r,2);}return float4(p.color.rgb*alpha,alpha);}
FullPixel FullVS(uint id:SV_VertexID) { FullPixel o; o.uv=float2((id<<1)&2,id&2); o.position=float4(o.uv*float2(2,-2)+float2(-1,1),0,1); return o; }
float4 FloorPS(FullPixel p):SV_Target {float4 far=mul(float4(p.uv*float2(2,-2)+float2(-1,1),1,1),InverseViewProjection);float3 ray=far.xyz/far.w-EyeTime.xyz;float distance=(-.025-EyeTime.y)/ray.y;clip(distance);float3 floorPoint=EyeTime.xyz+ray*distance;float r=length(floorPoint.xz);clip(3.3-r);float fade=1-smoothstep(2.7,3.3,r);float shade=Shadow(floorPoint,float3(0,1,0));float a=(.3+(1-shade)*.35)*fade;return float4(float3(.008,.006,.022)*shade*a,a);}
// WORLD_SHADER
float4 BackgroundPS(FullPixel p):SV_Target {
 float2 q=(p.uv-.5)*float2(Screen.x/Screen.y*2,-2);float t=EyeTime.w*.3;
 float3 c=world(Screen.z,q,t);
 if(Art.y<1 && Art.x!=Screen.z)c=lerp(world(Art.x,q,t),c,Art.y);
 return float4(c+float3(.006,.008,.018),1);
}
Texture2D SceneMap:register(t4);
Texture2D Glow0:register(t5);
Texture2D Glow1:register(t6);
Texture2D Glow2:register(t7);
Texture2D Glow3:register(t8);
Texture2D Glow4:register(t9);
cbuffer PostConstants:register(b2){float4 Post;}
float4 BrightPS(FullPixel p):SV_Target {float4 c=Glow0.Sample(Anisotropic,p.uv);float peak=dot(c.rgb,float3(.299,.587,.114));return c*(Post.w>.5?smoothstep(Post.z,Post.z+.01,peak):1);}
float4 BlurPS(FullPixel p):SV_Target {float4 c=Glow0.Sample(Anisotropic,p.uv);float weight=1;[loop]for(int i=1;i<(int)Post.z;i++){float w=exp(-.5*i*i/(Post.z*Post.z));c+=(Glow0.Sample(Anisotropic,p.uv+Post.xy*i)+Glow0.Sample(Anisotropic,p.uv-Post.xy*i))*w;weight+=2*w;}return c/weight;}
float hash(float2 p){return frac(sin(dot(p,float2(12.9898,78.233)))*43758.5453);}
float3 toSRGB(float3 c){return lerp(c*12.92,1.055*pow(max(c,0),1/2.4)-.055,step(.0031308,c));}
float4 DisplayColor(float2 uv){
 float4 c=SceneMap.Sample(Anisotropic,uv);
 if(StageLight.w>.5)return float4(toSRGB(aces(c.rgb/max(c.a,.00001)*StageLight.z))*c.a,c.a);
 float3 bloom=0;
 if(Tuning.x>.001)bloom=(Glow0.Sample(Anisotropic,uv).rgb+Glow1.Sample(Anisotropic,uv).rgb+Glow2.Sample(Anisotropic,uv).rgb+Glow3.Sample(Anisotropic,uv).rgb+Glow4.Sample(Anisotropic,uv).rgb)*(.6*Tuning.x);
 float3 rgb=toSRGB(aces((c.rgb+bloom)*StageLight.z));
 float a=Light.w>.5?saturate(max(c.a,max(rgb.r,max(rgb.g,rgb.b)))):1;
 float edge=Light.w>.5?1-smoothstep(.94,1,max(abs(uv.x*2-1),abs(uv.y*2-1))):1;
 return float4(rgb,a)*edge;
}
float4 OutputPS(FullPixel p):SV_Target {
 float2 uv=p.uv;float band=exp(-pow((1-uv.y-FinishB.y)*30,2))*FinishB.x;
 uv.x+=band*(.005+.003*sin((1-uv.y)*380+Tuning.z*40));
 float2 d=uv-.5;float edge=dot(d,d);float2 off=d*FinishA.w*(.004+edge*.05);
 float4 base=DisplayColor(uv);float3 col=float3(DisplayColor(uv+off).r,base.g,DisplayColor(uv-off).b);
 float lum=max(col.r,max(col.g,col.b));float scan=.5+.5*cos(p.uv.y*Tuning.w*6.28318);
 col*=lerp(1,.62+.38*scan,FinishA.x*(1-lum*.55))*(1+FinishA.x*.12);
 float roll=exp(-pow((frac(1-p.uv.y+FinishB.z)-.5)*7,2));col*=1+roll*FinishB.w*.06;
 float grain=hash(float2(p.uv.x,1-p.uv.y)*float2(1733,947)+frac(Tuning.z*7.13))-.5;
 col+=grain*(FinishA.y*.035+band*.12);col*=1-FinishA.z*edge*1.3;
 return float4(max(col,0),base.a);
}

