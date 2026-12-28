// The talk page. The avatar server serves it, and visitor-page/ holds an identical copy for Amplify.
// base: address of the avatar app, ending in a slash. id: which avatar.
export function talkPage(base,id,mode='dograh'){
const $=id=>document.getElementById(id)
let pc,mic,over=true,capT
$('still').src=base+`api/avatars/${id}/poster`
fetch(base+`api/avatars/${id}`).then(r=>r.json()).catch(()=>({error:'The avatar cannot be reached right now. Please try again later.'})).then(a=>{if(a.name)document.title='Talk to '+a.name;if(a.error||a.state!=='ready'){say(a.error||'This avatar is still being prepared.',1);$('start').hidden=true;document.body.classList.add('off')}})
if(mode==='audio')$('say').textContent='The avatar will speak your recording.';if(mode==='echo')$('say').textContent='The avatar will repeat what you say. Use headphones.'
function say(t,bad){$('say').textContent=t;$('say').className=bad?'error':''}
function ui(live){$('start').hidden=live;$('end').hidden=$('mute').hidden=!live}
function stop(t,bad){if(over)return;over=true;mic?.getTracks().forEach(x=>x.stop());pc?.close();$('v').classList.remove('on');$('v').srcObject=null;$('cap').hidden=true;$('mute').textContent='Mute';ui(false);$('start').textContent='Start again';say(t,bad)}
function caption(t,mine){clearTimeout(capT);const n=innerWidth<=600?90:180   // only the newest words, so it stays two lines
 if(t.length>n)t='…'+t.slice(t.length-n).replace(/^\S*\s/,'')
 $('cap').textContent=(mine?'You: ':'')+t;$('cap').hidden=false;capT=setTimeout(()=>$('cap').hidden=true,6000)}
$('start').onclick=async()=>{over=false;ui(true);say('Connecting')
 try{
  if(!navigator.mediaDevices)throw Error('The microphone needs a secure address. Open this page on https:// or on localhost.')
  try{mic=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}})}
  catch(e){throw Error(e.name==='NotFoundError'?'No microphone was found.':'The microphone is blocked. Allow it in the address bar, then start again.')}
  const ice=await(await fetch(base+'web-ice')).json(),local=['localhost','127.0.0.1'].includes(location.hostname)
  const p=pc=new RTCPeerConnection({iceServers:local?[]:ice}),ms=new MediaStream
  p.addTrack(mic.getAudioTracks()[0],mic);p.addTransceiver('video',{direction:'recvonly'})
  p.ontrack=e=>{ms.addTrack(e.track);$('v').srcObject=ms;$('v').play().catch(()=>{})}
  $('v').onplaying=()=>$('v').classList.add('on')
  p.onconnectionstatechange=()=>{if(p===pc&&p.connectionState==='failed')stop('The connection was lost. Please start again.',1)}
  const ch=p.createDataChannel('events')
  ch.onmessage=e=>{const m=JSON.parse(e.data);if(m.type==='connected')say(mode==='audio'?'Playing your recording':'Listening');if(m.type==='agent_text')caption(m.detail);if(m.type==='visitor_text')caption(m.detail,1);if(m.type==='error')stop(m.detail,1);if(m.type==='ended')stop('The conversation has ended.')}
  await p.setLocalDescription(await p.createOffer())
  await new Promise(r=>{if(p.iceGatheringState==='complete')return r();p.addEventListener('icegatheringstatechange',()=>p.iceGatheringState==='complete'&&r());setTimeout(r,2500);p.addEventListener('icecandidate',e=>{if(e.candidate&&/ typ relay /.test(e.candidate.candidate))setTimeout(r,100)})}) // send once a relay route exists; waiting for every route cost each visitor ~2.5 s
  const r=await fetch(base+'api/offer',{method:'POST',body:JSON.stringify({avatar:id,mode,sdp:p.localDescription.sdp})}),j=await r.json().catch(()=>({}))
  if(!r.ok)throw Error(j.error||'The avatar could not start. Please try again.')
  if(over)return p.close();await p.setRemoteDescription(j)
 }catch(e){stop(e.message,1)}}
$('end').onclick=()=>stop('The conversation has ended.')
$('mute').onclick=()=>{const t=mic.getAudioTracks()[0];t.enabled=!t.enabled;$('mute').textContent=t.enabled?'Mute':'Unmute';$('mute').setAttribute('aria-pressed',!t.enabled)}
addEventListener('pagehide',()=>pc?.close())
}
