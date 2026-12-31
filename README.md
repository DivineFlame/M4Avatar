# M4Avatar

Turns a 3 to 4 minute video of a person into a live avatar. Visitors talk to it in the browser, a Dograh agent answers, and the mouth follows the agent's voice.

## What is in here

| Folder | What it is |
| --- | --- |
| `m4avatar/` | The avatar app: video processing, live calls, studio page |
| `visitor-page/` | Small page for visitors, hosted on AWS Amplify. It connects to the server. |
| `deploy/aws/` | Puts the avatar app and Dograh on one AWS server. [Steps and cost](deploy/aws/README.md) |
| `deploy/dokploy/` | Runs both with Dokploy on your own server, using `docker-compose.dokploy.yml`. [Steps](deploy/dokploy/README.md) |
| `deploy/server/` | What that server runs, including Dograh 1.55.0's own deployment files |
| `samples/` | A drawn character and a voice recording for trying it out |
| `tests/` | Quick checks |

## Start it on your computer

**Windows:** install [Python 3.12](https://www.python.org/downloads/), then double-click `run.bat`.
**Mac or Linux:** run `./run.sh`.

The first start downloads the needed packages. Then open http://localhost:8090 in Chrome or Edge.

1. **Add a video.** Processing took about 1 minute for a 2 min 43 s video on a 4-core computer. No GPU is needed.
2. **Connect Dograh.** In Dograh, open the agent, then Settings, Add to Website, Configure Widget. Choose **Voice**, save, copy the code and paste it when you add the video, or later under **Voice agent** on the avatar. Each avatar has its own agent. Dograh itself needs no changes. Its cloud and self-hosted versions use the same connection.
3. **Talk to avatar.**

"Test with recording" and "Repeat my voice" work without Dograh.

## Filming the video

One uncut take, camera fixed, 1080p, soft light on the face, plain background, no music.

| Part | Length | What it is used for |
| --- | --- | --- |
| Still and silent, mouth closed | 15 s | Listening |
| 6 slow separate nods, silent | 25 s | Nodding |
| Speaking naturally to the lens | 2 to 3 min | Mouth pictures and learning lip movement |
| Still and silent | 15 s | Listening |

If parts are missing the app still works. It says what was missing and what it did instead.

## How it works

- **Processing** (`m4avatar/process.py`): tracks the face in every frame, finds the still, speaking and nodding clips, saves up to 700 different real mouth pictures, and trains a small model that maps sound to mouth shape on this person's own speech.
- **Live picture** (`engine.py`): plays the filmed clips as the moving head. For each frame it picks the real mouth picture closest to the shape the voice needs, bends it to fit, and blends it in.
- **Live call** (`live.py`, `dograh.py`): the visitor's browser connects to this app by WebRTC. This app joins the Dograh agent as a website visitor would, also by WebRTC. The voice is held for about a quarter of a second so the lips can be drawn in time.
- **Nods**: when the visitor pauses or finishes speaking, and now and then as the agent starts a phrase.
- **Speaking pace** (`rate.py`): processing measures how fast the person speaks, in syllables per second while talking (pauses left out). The voice agent is then asked to talk at that pace. Each call measures how fast the agent actually spoke, so the next call's speed is closer; one call is usually enough. This needs one setting in Dograh, below.

## Several avatars, several agents

Each avatar has its own Dograh agent: paste the agent's embed code when adding the video, or under the avatar's **Voice agent** in the studio. Avatars never fall back to another avatar's agent; one without a code says so instead of answering with someone else's agent. The code is checked with Dograh before it is saved, kept in the avatar's folder (`agent.json`), and never shown on the public page. The studio warns when two avatars use the same agent. The pace each agent speaks at is learned separately.

Updating from a version with one shared code: on its first start each existing avatar gets a copy of that code as its own, so nothing stops working. Then change each avatar's code as needed.

## Make the voice agent follow the person's pace

Do this in **every** Dograh agent that an avatar uses.

In Dograh, open the agent, then its **Start Call** node, **Advanced Settings**:

| Field | Value |
|---|---|
| **Pre-Call Data Fetch** | **Always** |
| **HTTP Method** | **GET** |
| **Endpoint URL** | `http://avatar:8090/api/avatars/{{avatar_id}}/voice` (when Dograh runs on the same server, as `deploy/aws` sets it up). Otherwise this app's own address, for example `https://your-server/avatar/api/avatars/{{avatar_id}}/voice` |

Save and publish. At the start of each call Dograh then sets the voice speed (between 0.7 and 1.5). Calls from anywhere other than this app have no `avatar_id`, so Dograh skips the request and uses the agent's own setting. The studio shows each avatar's pace, and the app's log shows the speed given and the agent's measured pace after each call. Voices without a speed setting (some Deepgram voices) ignore it.

## Settings (environment variables)

| Name | Default | Meaning |
| --- | --- | --- |
| `M4_HOST` | `127.0.0.1` | Use `0.0.0.0` to let other computers connect. Needs `M4_PASSWORD`. |
| `M4_PASSWORD` | none | Protects the studio page. Any user name works. `/live/...` stays open to visitors. |
| `M4_PORT` | `8090` | Web port |
| `M4_DATA` | `data` | Where videos, avatars and settings are kept |
| `M4_MAX_CALLS` | `2` | Conversations at once. One 720p call used about 0.85 of a CPU core. |
| `M4_MAX_SIDE` | `1280` | Longest side of the avatar picture, in pixels |
| `M4_FRAME` | `chest` | `chest` shows only head and chest, in a fixed 4:5 frame. `full` shows the whole filmed picture. |
| `M4_STEADY` | `1` | Holds a hand-held camera still, measured on the background. `0` turns it off. |
| `M4_ICE_SERVERS` | Google STUN | JSON list of STUN/TURN servers for visitors |
| `DOGRAH_URL`, `DOGRAH_EMBED_TOKEN`, `DOGRAH_ORIGIN` | none | Same as the form on the page |

**Putting it on AWS, with your own Dograh:** see [deploy/aws/README.md](deploy/aws/README.md).

**Putting it on another server:** browsers only allow the microphone on https, so put it behind an https proxy that passes the original `Host` header. The live video uses UDP ports directly to this app. If those are blocked, add a TURN server in `M4_ICE_SERVERS`.

## Limits

- The lips are built from this person's filmed mouth shapes. A sound never spoken in the video gets the nearest shape.
- Fast head turns, hands in front of the face and strong profile views don't work well.
- Quality depends mostly on the video.

Tests: `python -m pytest tests` (needs `pip install pytest`). `tests/make_test_video.py` draws a cartoon presenter for trying the app without filming anyone.

The face tracker in `m4avatar/models` is Google's MediaPipe Face Landmarker.

## Other people's work in here

- `deploy/server/dograh/` comes from [Dograh](https://github.com/dograh-hq/dograh) 1.55.0, BSD 2-Clause, with small changes for the avatar. Its licence is in that folder.
- `m4avatar/models/face_landmarker.task` is Google's MediaPipe face model.
