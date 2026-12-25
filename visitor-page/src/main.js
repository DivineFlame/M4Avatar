import {talkPage} from './live.js'
// AVATAR_LINK is the server's own talk page, for example https://1-2-3-4.sslip.io/avatar/live/0123456789ab
const link=/^(https:\/\/.+\/)live\/([a-f0-9]{12})\/?$/.exec(__AVATAR_LINK__)
if(link)talkPage(link[1],link[2])
else{
  document.body.classList.add('off');document.getElementById('start').hidden=true
  document.getElementById('say').textContent='This page works, but it is not connected to an avatar yet.'
  const p=document.createElement('p');p.style.cssText='max-width:560px;margin:0;text-align:center;opacity:.75'
  p.textContent='Site owner: start the avatar server, copy the link of the Talk to avatar button in its studio, save it in Amplify as the environment variable AVATAR_LINK, then redeploy this page.'
  document.querySelector('.bar').append(p)
}
