"use strict";
const DATA = JSON.parse(document.getElementById("payload").textContent);
const $ = (id) => document.getElementById(id);
const pred = DATA.predictions;
const objects = pred.objects || [];
const viewRows = DATA.views || [];
const annotationRows = DATA.annotations.views || [];
const categoryVisible = new Map();
let selectedId = null;
let selectedView = null;
let showEdges = true;
let cloud = null;
let gl, program, mvpLoc, pointSizeLoc, grayLoc, alphaLoc, posLoc, colorLoc;
let pointPosBuffer, pointColorBuffer, linePosBuffer, lineColorBuffer, cameraPosBuffer, cameraColorBuffer, cameraCount=0;
let activeLineVertices = 0;
let yaw = 0.78, pitch = 0.50, distance = 3.5;
let target = [0, 0, 0];
let walkMode = false, walkEye = [0,0,0], walkStep = 0.04, walkSavedSettings = null;
let dragging = false, dragButton = 0, lastX = 0, lastY = 0, dragDistance = 0;

function v3(x, y, z) { return [x, y, z]; }
function add(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
function sub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function mul(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }
function dot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function norm(a) { const d=Math.hypot(a[0],a[1],a[2]) || 1; return [a[0]/d,a[1]/d,a[2]/d]; }

function perspective(fov, aspect, near, far) {
  const f=1/Math.tan(fov/2), nf=1/(near-far), o=new Float32Array(16);
  o[0]=f/aspect; o[5]=f; o[10]=(far+near)*nf; o[11]=-1;
  o[14]=2*far*near*nf; return o;
}
function lookAt(eye, center, up) {
  const z=norm(sub(eye,center)), x=norm(cross(up,z)), y=cross(z,x), o=new Float32Array(16);
  o[0]=x[0]; o[1]=y[0]; o[2]=z[0]; o[3]=0;
  o[4]=x[1]; o[5]=y[1]; o[6]=z[1]; o[7]=0;
  o[8]=x[2]; o[9]=y[2]; o[10]=z[2]; o[11]=0;
  o[12]=-dot(x,eye); o[13]=-dot(y,eye); o[14]=-dot(z,eye); o[15]=1;
  return o;
}
function multiply(a,b) {
  const o=new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++)
    o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return o;
}
function cameraMVP() {
  const cp=Math.cos(pitch);
  const eye=walkMode?walkEye:add(target,[distance*cp*Math.cos(yaw),distance*cp*Math.sin(yaw),distance*Math.sin(pitch)]);
  const center=walkMode?add(walkEye,[cp*Math.cos(yaw),cp*Math.sin(yaw),Math.sin(pitch)]):target;
  const near=Math.max(distance/5000,0.001), far=Math.max(distance*150,50);
  return multiply(perspective(55*Math.PI/180, gl.canvas.width/gl.canvas.height, near, far),lookAt(eye,center,[0,0,1]));
}
function projectToScreen(p,mvp) {
  const x=p[0],y=p[1],z=p[2];
  const cx=mvp[0]*x+mvp[4]*y+mvp[8]*z+mvp[12];
  const cy=mvp[1]*x+mvp[5]*y+mvp[9]*z+mvp[13];
  const cw=mvp[3]*x+mvp[7]*y+mvp[11]*z+mvp[15];
  if(cw<=0) return null;
  return [(cx/cw+1)*gl.canvas.width/2,(1-cy/cw)*gl.canvas.height/2];
}

function parsePointCloud() {
  const s=DATA.ply;
  const raw=atob(s.data_b64), bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++) bytes[i]=raw.charCodeAt(i);
  const dv=new DataView(bytes.buffer), n=s.vertices, stride=s.stride, off=s.offsets;
  const positions=new Float32Array(n*3), colors=new Uint8Array(n*3);
  const lo=[Infinity,Infinity,Infinity], hi=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<n;i++) {
    const b=i*stride, j=i*3;
    const x=dv.getFloat32(b+off.x,true), y=dv.getFloat32(b+off.y,true), z=dv.getFloat32(b+off.z,true);
    positions[j]=x; positions[j+1]=y; positions[j+2]=z;
    colors[j]=bytes[b+off.red]; colors[j+1]=bytes[b+off.green]; colors[j+2]=bytes[b+off.blue];
    if(x<lo[0])lo[0]=x;if(y<lo[1])lo[1]=y;if(z<lo[2])lo[2]=z;
    if(x>hi[0])hi[0]=x;if(y>hi[1])hi[1]=y;if(z>hi[2])hi[2]=z;
  }
  return {positions,colors,count:n,lo,hi};
}

function buildCameraBuffers() {
  const poses=DATA.camera_poses||[],points=[],colors=[];
  for(const p of poses){const c=p.camera_center_room;if(!c||c.length!==3)continue;points.push(...c);colors.push(255,170,45);}
  cameraCount=points.length/3;
  gl.bindBuffer(gl.ARRAY_BUFFER,cameraPosBuffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(points),gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER,cameraColorBuffer);gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(colors),gl.STATIC_DRAW);
}

function axis3(a,key) {
  if(!Array.isArray(a)) return [0,0,0];
  if(a.length===2 && (key==='L'||key==='W')) return norm([a[0],a[1],0]);
  if(a.length===3) return norm(a);
  return [0,0,0];
}
function objectCorners(o) {
  if(o.geometry_model==='wall_plane') {
    const p=o.wall_plane||{}; if(p.status!=='fitted_observed_plane')return [];
    const c=p.center,u=p.basis_u,v=p.basis_v,e=p.plane_extents;
    if(!c||!u||!v||!e||e.length<2)return [];
    const out=[]; for(const sy of [-1,1])for(const sx of [-1,1])
      out.push(add(add(c,mul(u,sx*e[0]/2)),mul(v,sy*e[1]/2)));
    return out;
  }
  const c=o.center, axes=o.local_axes||{}, ext=o.observed_extent||{};
  if(!c||!axes.L||!axes.W||!axes.H)return [];
  const d={}; for(const k of ['L','W','H']) d[k]=(o.dimensions||{})[k]?.value ?? ext[k];
  if(['L','W','H'].some(k=>d[k]==null))return [];
  const a={L:axis3(axes.L,'L'),W:axis3(axes.W,'W'),H:axis3(axes.H,'H')}, out=[];
  for(const z of [-.5,.5])for(const y of [-.5,.5])for(const x of [-.5,.5])
    out.push(add(add(add(c,mul(a.L,x*d.L)),mul(a.W,y*d.W)),mul(a.H,z*d.H)));
  return out;
}
function linesForObject(o) {
  const c=objectCorners(o); if(!c.length)return {corners:[],positions:[],colors:[]};
  const plane=o.geometry_model==='wall_plane',wall=o.wall_plane||{};
  const uVertical=plane&&Math.abs(Number(wall.basis_u?.[2]||0))>=Math.abs(Number(wall.basis_v?.[2]||0));
  const edgeSpec=plane?(uVertical?{L:[[0,2],[1,3]],H:[[0,1],[2,3]]}:
                                          {L:[[0,1],[2,3]],H:[[0,2],[1,3]]}):
    {L:[[0,1],[2,3],[4,5],[6,7]],W:[[0,2],[1,3],[4,6],[5,7]],H:[[0,4],[1,5],[2,6],[3,7]]};
  const rgb={L:[235,45,45],W:[30,200,70],H:[40,105,245]}, positions=[],colors=[];
  for(const [axis,pairs] of Object.entries(edgeSpec))for(const [i,j] of pairs) {
    positions.push(...c[i],...c[j]); colors.push(...rgb[axis],...rgb[axis]);
  }
  return {corners:c,positions,colors};
}

function compileShader(type,source) {
  const sh=gl.createShader(type); gl.shaderSource(sh,source); gl.compileShader(sh);
  if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(sh)||'Shader compilation failed');
  return sh;
}
function initGL() {
  const canvas=$('scene'); gl=canvas.getContext('webgl',{antialias:true,alpha:false});
  if(!gl)throw new Error('This browser does not provide WebGL. Try current Edge or Chrome.');
  const vs=compileShader(gl.VERTEX_SHADER,
    'attribute vec3 aPosition; attribute vec3 aColor; uniform mat4 uMVP; uniform float uPointSize; uniform float uGray; uniform float uAlpha; varying vec3 vColor; varying float vAlpha; void main(){gl_Position=uMVP*vec4(aPosition,1.0);gl_PointSize=uPointSize;vColor=mix(aColor,vec3(0.68,0.71,0.74),uGray);vAlpha=uAlpha;}');
  const fs=compileShader(gl.FRAGMENT_SHADER,
    'precision mediump float; varying vec3 vColor; varying float vAlpha; void main(){gl_FragColor=vec4(vColor,vAlpha);}');
  program=gl.createProgram(); gl.attachShader(program,vs); gl.attachShader(program,fs); gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program)||'WebGL program link failed');
  gl.useProgram(program); posLoc=gl.getAttribLocation(program,'aPosition'); colorLoc=gl.getAttribLocation(program,'aColor');
  mvpLoc=gl.getUniformLocation(program,'uMVP'); pointSizeLoc=gl.getUniformLocation(program,'uPointSize'); grayLoc=gl.getUniformLocation(program,'uGray');alphaLoc=gl.getUniformLocation(program,'uAlpha');
  pointPosBuffer=gl.createBuffer(); pointColorBuffer=gl.createBuffer();
  linePosBuffer=gl.createBuffer(); lineColorBuffer=gl.createBuffer();
  cameraPosBuffer=gl.createBuffer(); cameraColorBuffer=gl.createBuffer();
  gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0.035,0.055,0.08,1);
}
function rebuildLines() {
  // The selected outline is appended as a yellow overlay after the axis-colored lines.
  const regularP=[],regularC=[],highlightP=[],highlightC=[];
  for(const o of objects){if(!categoryVisible.get(o.category)||!o.__lines)continue;
    const selected=o.physical_object_id===selectedId,pp=selected?highlightP:regularP,cc=selected?highlightC:regularC;
    if(showEdges||selected){pp.push(...o.__lines.positions);if(selected){for(let i=0;i<o.__lines.positions.length;i+=3)cc.push(255,225,75);}else cc.push(...o.__lines.colors);}
    if($('showAxes').checked&&o.center){const axes=o.local_axes||{},ext=o.observed_extent||{},rgb={L:[235,45,45],W:[30,200,70],H:[40,105,245]};
      for(const axis of ['L','W','H']){if(!axes[axis]||ext[axis]==null)continue;const a=axis3(axes[axis],axis),end=add(o.center,mul(a,Number(ext[axis])*.45));pp.push(...o.center,...end);cc.push(...(selected?[255,225,75]:rgb[axis]),...(selected?[255,225,75]:rgb[axis]));}}
  }
  const allP=regularP.concat(highlightP), allC=regularC.concat(highlightC);
  gl.bindBuffer(gl.ARRAY_BUFFER,linePosBuffer); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(allP),gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER,lineColorBuffer); gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(allC),gl.DYNAMIC_DRAW);
  activeLineVertices=allP.length/3; render();
}
function drawBuffer(posBuf,colorBuf,count,mode,gray=0,pointSize=2,alpha=1) {
  gl.bindBuffer(gl.ARRAY_BUFFER,posBuf); gl.enableVertexAttribArray(posLoc); gl.vertexAttribPointer(posLoc,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,colorBuf); gl.enableVertexAttribArray(colorLoc); gl.vertexAttribPointer(colorLoc,3,gl.UNSIGNED_BYTE,true,0,0);
  gl.uniform1f(grayLoc,gray); gl.uniform1f(pointSizeLoc,pointSize);gl.uniform1f(alphaLoc,alpha);
  gl.drawArrays(mode,0,count);
}
function render() {
  if(!gl||!cloud)return;
  const w=Math.max(1,Math.floor($('scene').clientWidth*devicePixelRatio));
  const h=Math.max(1,Math.floor($('scene').clientHeight*devicePixelRatio));
  if(gl.canvas.width!==w||gl.canvas.height!==h){gl.canvas.width=w;gl.canvas.height=h;}
  gl.viewport(0,0,w,h); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT); gl.useProgram(program);
  const mvp=cameraMVP(); gl.uniformMatrix4fv(mvpLoc,false,mvp);
  const mode=$('pointMode').value,ps=Number($('pointSize').value)*devicePixelRatio,alpha=Number($('pointAlpha').value);
  if(mode!=='off')drawBuffer(pointPosBuffer,pointColorBuffer,cloud.count,gl.POINTS,mode==='gray'?1:0,ps,alpha);
  if($('showCameraPoses').checked&&cameraCount)drawBuffer(cameraPosBuffer,cameraColorBuffer,cameraCount,gl.POINTS,0,Math.max(6,devicePixelRatio*7),1);
  if(activeLineVertices)drawBuffer(linePosBuffer,lineColorBuffer,activeLineVertices,gl.LINES,0,Math.max(1,devicePixelRatio),1);
  drawSceneLabels(mvp);
}

function drawSceneLabels(mvp) {
  const canvas=$('sceneOverlay'); if(!canvas)return;
  const w=gl.canvas.width,h=gl.canvas.height;
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,w,h);
  const showNames=$('showNames').checked,showDims=$('show3dDimensions').checked;
  if(!showNames&&!showDims)return;
  const palette={L:'#eb2d2d',W:'#1ec846',H:'#2869f5'};
  ctx.font=`${Math.max(11,12*devicePixelRatio)}px Segoe UI,Arial`;
  for(const o of objects){
    if(!categoryVisible.get(o.category)||!o.center||!o.__lines?.corners?.length)continue;
    const c=projectToScreen(o.center,mvp); if(!c||c[0]<0||c[0]>w||c[1]<0||c[1]>h)continue;
    if(showNames){const label=`${o.name} · ${o.physical_object_id}`;const x=c[0]+8,y=c[1]-8;const tw=ctx.measureText(label).width;
      ctx.fillStyle='#0b1119df';ctx.fillRect(x-3,y-14,tw+8,18);ctx.fillStyle='#ecf3f7';ctx.fillText(label,x,y);}
    if(showDims&&(selectedId===o.physical_object_id||!selectedId)){
      const corners=o.__lines.corners, plane=o.geometry_model==='wall_plane';
      const wall=o.wall_plane||{},uVertical=plane&&Math.abs(Number(wall.basis_u?.[2]||0))>=Math.abs(Number(wall.basis_v?.[2]||0));
      const pairs=plane?(uVertical?{L:[0,2],H:[0,1]}:{L:[0,1],H:[0,2]}):
        {L:[0,1],W:[0,2],H:[0,4]};
      for(const [axis,pair] of Object.entries(pairs)){
        const info=(o.dimensions||{})[axis]||{},metricValue=(o.estimated_dimensions_m||{})[axis];
        const hasMetric=metricValue!=null&&Number.isFinite(Number(metricValue));
        const geometryConfidence=(o.dimension_confidence||{})[axis],scopeConfidence=(o.dimension_scope_confidence||{})[axis];
        const value=hasMetric?Number(metricValue):(info.value!=null?Number(info.value):(o.observed_extent||{})[axis]);
        if(value==null)continue;
        const mid=mul(add(corners[pair[0]],corners[pair[1]]),.5),s=projectToScreen(mid,mvp);if(!s)continue;
        const geometryLabel=geometryConfidence==null?'几何?':`几何${Math.round(Number(geometryConfidence)*100)}%`;
        const scopeLabel=scopeConfidence==null?'可用视角?':`可用视角${Math.round(Number(scopeConfidence)*100)}%`;
        const label=hasMetric?`${axis} ≈ ${value.toFixed(2)} m · ${geometryLabel} · ${scopeLabel} · 米制低置信`:
          `${axis} ${Number(value).toFixed(2)} ${info.unit||'relative'} · ${geometryLabel} · ${scopeLabel}`;const tw=ctx.measureText(label).width;
        ctx.fillStyle='#0b1119df';ctx.fillRect(s[0]-3,s[1]-14,tw+8,18);ctx.fillStyle=palette[axis];ctx.fillText(label,s[0]+1,s[1]);
      }
    }
  }
}
function fitScene() {
  if(!cloud)return;
  walkMode=false;
  target=[(cloud.lo[0]+cloud.hi[0])/2,(cloud.lo[1]+cloud.hi[1])/2,(cloud.lo[2]+cloud.hi[2])/2];
  const span=Math.max(cloud.hi[0]-cloud.lo[0],cloud.hi[1]-cloud.lo[1],cloud.hi[2]-cloud.lo[2],0.2);
  // Fit the longest cloud axis to a readable share of the viewport height.
  distance=span*.85/Math.tan(55*Math.PI/360); render();
}
function findInteriorWalkStart() {
  const lo=cloud.lo,hi=cloud.hi,span=[hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]];
  const eyeZ=lo[2]+span[2]*0.55,skip=Math.max(1,Math.floor(cloud.count/6000));
  let best=null,bestClearance=-1;
  for(let ix=0;ix<=14;ix++)for(let iy=0;iy<=14;iy++){
    const x=lo[0]+span[0]*(0.12+0.76*ix/14),y=lo[1]+span[1]*(0.12+0.76*iy/14);
    let nearest=Infinity;
    for(let i=0;i<cloud.count;i+=skip){const j=i*3,dx=cloud.positions[j]-x,dy=cloud.positions[j+1]-y,dz=cloud.positions[j+2]-eyeZ;
      const d=dx*dx+dy*dy+dz*dz;if(d<nearest)nearest=d;}
    if(nearest>bestClearance){bestClearance=nearest;best=[x,y,eyeZ];}
  }
  const selected=objects.find(o=>o.physical_object_id===selectedId&&o.center);
  const centers=objects.filter(o=>!o.fixed_structure&&o.center).map(o=>o.center.map(Number));
  const aim=selected?selected.center.map(Number):centers.length?[0,1,2].map(k=>centers.reduce((s,c)=>s+c[k],0)/centers.length):target;
  return {eye:best||target,aim,clearance:Math.sqrt(Math.max(0,bestClearance))};
}
function enterWalkthrough() {
  walkSavedSettings={pointSize:$('pointSize').value,pointAlpha:$('pointAlpha').value,showEdges:$('showEdges').checked};
  // Lower the observed point density and hide boxes while walking so walls do not fill the view.
  $('pointSize').value='1';$('pointAlpha').value='0.45';$('showEdges').checked=false;showEdges=false;
  rebuildLines();
  const start=findInteriorWalkStart();walkEye=start.eye;
  const forward=norm(sub(start.aim,walkEye));yaw=Math.atan2(forward[1],forward[0]);
  pitch=Math.atan2(forward[2],Math.hypot(forward[0],forward[1]));
  const span=Math.max(cloud.hi[0]-cloud.lo[0],cloud.hi[1]-cloud.lo[1],cloud.hi[2]-cloud.lo[2],.2);
  walkStep=Math.max(.01,Math.min(.08,span*.025));walkMode=true;
  $('walk').textContent='退出漫游';$('status').textContent='Walkthrough · WASD 移动 · Q/E 升降 · 鼠标拖动转向 · Esc 退出';render();
}
function leaveWalkthrough(){walkMode=false;$('walk').textContent='进入房间';if(walkSavedSettings){$('pointSize').value=walkSavedSettings.pointSize;$('pointAlpha').value=walkSavedSettings.pointAlpha;$('showEdges').checked=walkSavedSettings.showEdges;showEdges=walkSavedSettings.showEdges;walkSavedSettings=null;rebuildLines();} $('status').textContent=`${objects.length} physical instances · ${viewRows.length} linked views · ${cloud.count.toLocaleString()} RGB points` ;render();}
function focusOnObject(o){
  if(!o.center)return;const c=o.center.map(Number),ext=o.observed_extent||{};
  const span=Math.max(Number(ext.L)||0,Number(ext.W)||0,Number(ext.H)||0,.15);
  if(walkMode){walkEye=add(c,[span*2,-span*2,span*1.3]);const d=norm(sub(c,walkEye));yaw=Math.atan2(d[1],d[0]);pitch=Math.atan2(d[2],Math.hypot(d[0],d[1]));}
  else {walkMode=false;target=c;distance=Math.max(span*3,.3);}
  render();
}
function pickObject(x,y) {
  const mvp=cameraMVP(); let best=null,bestD=Infinity;
  for(const o of objects){if(!categoryVisible.get(o.category)||!o.__lines.corners.length)continue;
    const pts=o.__lines.corners.concat([o.center||o.__lines.corners[0]]);
    for(const pt of pts){const s=projectToScreen(pt,mvp);if(!s)continue;
      const d=Math.hypot(s[0]-x*devicePixelRatio,s[1]-y*devicePixelRatio);
      if(d<bestD){bestD=d;best=o;}}
  }
  if(best&&bestD<36*devicePixelRatio)selectObject(best.physical_object_id,true);
}
function updateDetails(o) {
  const dims=['L','W','H'].map(k=>{const d=(o.dimensions||{})[k]||{},e=(o.observed_extent||{})[k];
    return d.value!=null?`${k} ${Number(d.value).toFixed(2)} ${d.unit||''}`:e!=null?`${k} ${Number(e).toFixed(2)} relative (unscaled)`:`${k} not identifiable`;}).join(' · ');
  const metricDims=['L','W','H'].map(k=>{const m=(o.estimated_dimensions_m||{})[k];return m==null?`${k} —`:`${k} ≈ ${Number(m).toFixed(2)} m`;}).join(' · ');
  const center=o.center?`${o.center.map(x=>Number(x).toFixed(3)).join(', ')} (${pred.units||'scene units'})`:'not observable';
  const yaw=o.yaw_rad==null?'unknown':`${Number(o.yaw_rad).toFixed(3)} rad`;
  const imgs=(o.supporting_images||[]).slice(0,8).join(', ')||'not recorded';
  const tracks=(o.track_ids||[]).join(', ')||'not available';
  const ev=(DATA.evaluation_participation||{})[o.physical_object_id]||{status:'not compared',reason:'independent evaluation pending'};
  const evText=ev.status==='included'?`included (${ev.evaluated_axes.join(', ')||'axes'})`:`not compared (${ev.reason||'no matched axes'})`;
  $('selectedInfo').textContent=`${o.name} · ${o.category} · ${o.physical_object_id}\nV2.1 relative edges: ${dims}\nEstimated metric edges: ${metricDims}\ncenter: ${center}\nyaw: ${yaw} · identity confidence: ${o.identity_confidence_level||'unknown'}\n${o.observed_views||0} observations · tracks: ${tracks}\nsupported by: ${imgs}\nevaluation: ${evText}\nscale: ${o.scale_source||'unknown'} · ${o.scale_confidence||'unknown'}\n${o.surface_completeness||''}`;
}
function selectObject(id,fromCanvas=false) {
  selectedId=id; const o=objects.find(x=>x.physical_object_id===id); if(!o)return;
  // Focus mode keeps the selected outline isolated; the all-object edge layer remains user-toggleable.
  $('showEdges').checked=false;showEdges=false;
  updateDetails(o); document.querySelectorAll('.obj').forEach(x=>x.classList.toggle('selected',x.dataset.id===id));
  const views=(o.observation_ids||[]).map(x=>x.split('|inst:')[0]);
  const view=fromCanvas&&views.includes(selectedView)?selectedView:views[0]; if(view)setView(view);
  focusOnObject(o);
  rebuildLines();
}
function drawPhotoLines(viewId) {
  const img=$('photo'),canvas=$('photoOverlay'),ctx=canvas.getContext('2d');
  const rect=img.getBoundingClientRect(),dpr=devicePixelRatio||1;
  canvas.width=Math.max(1,Math.floor(rect.width*dpr));canvas.height=Math.max(1,Math.floor(rect.height*dpr));
  canvas.style.width=rect.width+'px';canvas.style.height=rect.height+'px';
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!$('showProjection').checked||!selectedId)return;
  if(!img.naturalWidth||!img.naturalHeight)return;
  const scale=Math.min(rect.width/img.naturalWidth,rect.height/img.naturalHeight);
  const ox=(rect.width-img.naturalWidth*scale)/2,oy=(rect.height-img.naturalHeight*scale)/2;
  ctx.scale(dpr,dpr); ctx.lineWidth=2.5; ctx.font='bold 12px Segoe UI,Arial';
  const palette={L:'#eb2d2d',W:'#1ec846',H:'#2869f5'};
  for(const rec of annotationRows.filter(x=>x.view_id===viewId&&x.physical_object_id===selectedId))for(const edge of rec.edges||[]){
    if(!edge.rendered_label||edge.status!=='visible_matched'||!edge.polyline_px?.length)continue;
    ctx.strokeStyle=palette[edge.axis]||'#fff';ctx.beginPath();
    edge.polyline_px.forEach((p,i)=>{const x=ox+p[0]*scale,y=oy+p[1]*scale;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();
    const pos=edge.label_px||edge.polyline_px[Math.floor(edge.polyline_px.length/2)],lx=ox+pos[0]*scale,ly=oy+pos[1]*scale;
    ctx.fillStyle='#0d131be8';const width=ctx.measureText(edge.rendered_label).width+8;ctx.fillRect(lx-4,ly-3,width,20);
    ctx.fillStyle=palette[edge.axis]||'#fff';ctx.fillText(edge.rendered_label,lx,ly+13);
  }
}
function setView(id) {
  const v=viewRows.find(x=>x.observation_id===id);if(!v)return;selectedView=id;
  $('viewSelect').value=id;$('photoCaption').textContent=`${v.observation_id}${v.timestamp_ms?` · ${(Number(v.timestamp_ms)/1000).toFixed(2)}s`:''}`;
  $('photo').onload=()=>drawPhotoLines(id);$('photo').src=DATA.images[id];
  const linked=objects.filter(o=>(o.observation_ids||[]).some(x=>x.startsWith(id+'|inst:')));
  if(!selectedId)$('selectedInfo').textContent=`当前视图关联 ${linked.length} 个三维实例。`;
  document.querySelectorAll('.obj').forEach(el=>el.classList.toggle('inview',linked.some(o=>o.physical_object_id===el.dataset.id)));
  drawPhotoLines(id);
}
function buildUI() {
  const categories=[...new Set(objects.map(o=>o.category))].sort();
  for(const cat of categories){categoryVisible.set(cat,true);const row=document.createElement('label');row.className='filter';
    const box=document.createElement('input');box.type='checkbox';box.checked=true;box.onchange=()=>{categoryVisible.set(cat,box.checked);rebuildLines();};
    const text=document.createElement('span');text.textContent=`${cat} (${objects.filter(o=>o.category===cat).length})`;row.append(box,text);$('filters').append(row);}
  for(const o of objects){o.__lines=linesForObject(o);const row=document.createElement('button');row.className='obj';row.dataset.id=o.physical_object_id;
    row.innerHTML=`<strong></strong><small></small>`;row.querySelector('strong').textContent=`${o.name} · ${o.physical_object_id}`;
    row.querySelector('small').textContent=`${o.observed_views||0} views · ${o.geometry_model||''}`;row.onclick=()=>selectObject(o.physical_object_id);$('objects').append(row);}
  for(const v of viewRows){const opt=document.createElement('option');opt.value=v.observation_id;
    opt.textContent=`${v.source_kind==='static_photo'?'Photo':'Video'} · ${v.observation_id}${v.timestamp_ms?` · ${(Number(v.timestamp_ms)/1000).toFixed(1)}s`:''}`;$('viewSelect').append(opt);}
}
function attachControls() {
  const canvas=$('scene');canvas.addEventListener('contextmenu',e=>e.preventDefault());
  canvas.addEventListener('pointerdown',e=>{dragging=true;dragButton=e.button;lastX=e.clientX;lastY=e.clientY;dragDistance=0;canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{if(!dragging)return;const dx=e.clientX-lastX,dy=e.clientY-lastY;lastX=e.clientX;lastY=e.clientY;dragDistance+=Math.abs(dx)+Math.abs(dy);
    if(dragButton===2){const s=(walkMode?walkStep:distance/canvas.clientHeight);const right=[-Math.sin(yaw),Math.cos(yaw),0];const pan=add(mul(right,-dx*s),[0,0,dy*s]);if(walkMode)walkEye=add(walkEye,pan);else target=add(target,pan);}
    else {yaw-=dx*.008;pitch=Math.max(-1.45,Math.min(1.45,pitch+dy*.008));}render();});
  canvas.addEventListener('pointerup',e=>{if(dragDistance<5&&dragButton===0)pickObject(e.offsetX,e.offsetY);dragging=false;});
  canvas.addEventListener('wheel',e=>{e.preventDefault();if(walkMode)walkStep=Math.max(.005,Math.min(.2,walkStep*Math.exp(-e.deltaY*.001)));else distance=Math.max(.05,Math.min(10000,distance*Math.exp(e.deltaY*.001)));render();},{passive:false});
  $('fit').onclick=fitScene;$('walk').onclick=()=>walkMode?leaveWalkthrough():enterWalkthrough();$('orbit').onclick=leaveWalkthrough;
  $('showEdges').onchange=()=>{showEdges=$('showEdges').checked;rebuildLines();};
  $('pointMode').onchange=render;$('pointSize').oninput=render;$('pointAlpha').oninput=render;
  $('showCameraPoses').onchange=render;$('showAxes').onchange=rebuildLines;
  $('showNames').onchange=render;$('show3dDimensions').onchange=render;
  $('showProjection').onchange=()=>{if(selectedView)drawPhotoLines(selectedView);};
  $('viewSelect').onchange=e=>setView(e.target.value);
  window.addEventListener('keydown',e=>{if(!walkMode)return;const f=[Math.cos(pitch)*Math.cos(yaw),Math.cos(pitch)*Math.sin(yaw),0],right=[-Math.sin(yaw),Math.cos(yaw),0];let move=[0,0,0];
    if(['w','W','ArrowUp'].includes(e.key))move=add(move,f);if(['s','S','ArrowDown'].includes(e.key))move=add(move,mul(f,-1));
    if(['d','D','ArrowRight'].includes(e.key))move=add(move,right);if(['a','A','ArrowLeft'].includes(e.key))move=add(move,mul(right,-1));
    if(e.key==='q'||e.key==='Q')move=add(move,[0,0,-1]);if(e.key==='e'||e.key==='E')move=add(move,[0,0,1]);
    if(e.key==='Escape'){leaveWalkthrough();return;}if(Math.hypot(...move)>0){e.preventDefault();walkEye=add(walkEye,mul(norm(move),walkStep));render();}});
  window.addEventListener('resize',()=>{render();if(selectedView)drawPhotoLines(selectedView);});
}

function start() {
  initGL(); buildUI(); attachControls(); cloud=parsePointCloud();
  gl.bindBuffer(gl.ARRAY_BUFFER,pointPosBuffer);gl.bufferData(gl.ARRAY_BUFFER,cloud.positions,gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER,pointColorBuffer);gl.bufferData(gl.ARRAY_BUFFER,cloud.colors,gl.STATIC_DRAW);
  buildCameraBuffers();fitScene();rebuildLines();setView(viewRows[0]?.observation_id);
  $('scaleBanner').textContent=`Scale: ${pred.scale_status||'not metric identifiable'}. RGB point cloud and observed-surface outlines are embedded in this local HTML; no hidden furniture surfaces are fabricated.`;
  $('status').textContent=`${objects.length} physical instances · ${viewRows.length} linked views · ${cloud.count.toLocaleString()} RGB points · local standalone HTML`;
  window.addEventListener('resize',render);
}
try { start(); } catch(e) { $('status').textContent='Viewer failed: '+e.message; $('selectedInfo').textContent=String(e.stack||e); }
