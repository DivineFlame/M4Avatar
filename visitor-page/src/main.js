import {talkPage} from './live.js'
// AVATAR_LINK is the server's own talk page, for example https://1-2-3-4.sslip.io/avatar/live/0123456789ab
const link=/^(https:\/\/.+\/)live\/([a-f0-9]{12})\/?$/.exec(__AVATAR_LINK__)
if(link)talkPage(link[1],link[2])
else{document.getElementById('start').hidden=true;document.getElementById('still').hidden=true;document.getElementById('say').textContent='This page is not connected to an avatar yet.'}
