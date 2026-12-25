import {defineConfig,loadEnv} from 'vite'
export default defineConfig(({mode})=>{
  const link=(loadEnv(mode,process.cwd(),'AVATAR_').AVATAR_LINK||'').trim().split('?')[0]
  if(link&&!/^https:\/\/.+\/live\/[a-f0-9]{12}\/?$/.test(link))throw Error('AVATAR_LINK must be the full link of the Talk to avatar button, like https://1-2-3-4.sslip.io/avatar/live/0123456789ab')
  if(!link)console.warn('\nAVATAR_LINK is not set. The page will say that it is not connected to an avatar yet.\n')
  return {define:{__AVATAR_LINK__:JSON.stringify(link)}}
})
