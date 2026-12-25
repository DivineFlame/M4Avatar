# Visitor page for AWS Amplify

A small static page where visitors talk to the avatar. The avatar and Dograh run on the server set up by `m4avatar.zip`.

- `AVATAR_LINK` (environment variable, read when the page is built): the full link of the studio's **Talk to avatar** button.
- The server must allow this page's address: `deploy.sh allow-page https://...`
- On your computer: `npm ci`, then `npm run dev`.
- `src/live.js` and `src/style.css` are copies of the files in `m4avatar/web/`.
