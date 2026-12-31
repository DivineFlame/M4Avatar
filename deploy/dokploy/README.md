# Run M4Avatar and Dograh with Dokploy

Dokploy runs everything from this repository on one server: Dograh, the avatar app and the call relay. Dokploy supplies the dashboard, the web address and the certificate. The page for visitors is included, so Amplify is not needed.

Use this **instead of** `deploy/aws/deploy.sh` or `deploy/server/install.sh`, never on the same server. Both sides want web ports 80 and 443.

## 1. The server

Quickest on AWS: run [DivineFlame/dokploy](https://github.com/DivineFlame/dokploy)'s `launch-ec2.sh` in CloudShell. It makes this server (`m7i.xlarge`, 80 GB, fixed address), opens every port below and installs Dokploy, so you can go straight to step 2.2.

- Ubuntu 24.04, x86, 4 CPUs, 16 GB memory, 80 GB disk. On AWS that is `m7i.xlarge`, about US$166 a month in Mumbai with the disk and address. A smaller server can run out of memory while it builds the app.
- A fixed public address (on AWS an Elastic IP).
- A domain name whose DNS A record points to that address, for example `avatar.example.com`. Without a domain use `1-2-3-4.sslip.io`, which is your address with dashes.

Open these ports in the firewall (on AWS the security group):

| Port | For | From |
| --- | --- | --- |
| 80, 443 TCP | Web pages and certificate | Everyone |
| 3478 TCP and UDP | Call relay | Everyone |
| 49152 to 49200 UDP | Relayed calls | Everyone |
| 50000 to 50099 UDP | Avatar video | Everyone |
| 3000 TCP | Dokploy's dashboard | **Only your own address** |
| 22 TCP | Terminal | **Only your own address** |

## 2. Dokploy

1. In the server's terminal install Dokploy with the command from [its installation page](https://docs.dokploy.com/docs/core/installation).
2. Open `http://YOUR-SERVER-IP:3000` straight away and create the administrator account. Until you do, anyone who can reach port 3000 could.
3. Under **Web Server** in the settings, enter your real email for Let's Encrypt. Certificates are refused with the example address that Dokploy starts with.

## 3. The app

1. In the server's terminal, make the settings. This only prints them:

   ```
   curl -fsSLo make-env.sh https://raw.githubusercontent.com/DivineFlame/M4Avatar/main/deploy/dokploy/make-env.sh
   bash make-env.sh avatar.example.com you@example.com
   ```

   Keep a copy of `ADMIN_PASSWORD` in a safe place.
2. In Dokploy create a project, then in it a **Compose** service of type **Docker Compose**.
3. As the source choose **Git** and enter:
   - Repository: `https://github.com/DivineFlame/M4Avatar.git`
   - Branch: `main`
   - Compose path: `./docker-compose.dokploy.yml`
4. In the **Environment** tab paste everything the script printed, and save.
5. Add a domain: service `m4avatar-web`, your domain as host, path `/`, port `80`, HTTPS on, certificate Let's Encrypt.
6. Choose **Deploy**. The first time downloads several GB, so allow 10 to 20 minutes (an estimate).

If you make the repository private, connect GitHub in Dokploy and choose the repository there instead of the address in step 3.

## 4. First call

1. Open `https://YOUR-DOMAIN` and sign in to Dograh with `ADMIN_EMAIL` and `ADMIN_PASSWORD`. New sign-ups are closed.
2. Connect your speech and language services, then create your agent.
3. In the agent's settings choose **Add to Website**, **Configure Widget**. Set it to **Voice**, enter your domain without `https://` under Allowed Domains, save, and copy the code.
4. Open `https://YOUR-DOMAIN/avatar/`. Type any user name and `ADMIN_PASSWORD`. Paste the code and add your video. `samples/sample-character.mp4` in this repository works for a trial.
5. Choose **Talk to avatar**. Give visitors that button's link.

## Later

- **Update:** choose **Deploy** again. Calls in progress drop. Videos, agents and recordings are kept.
- **Passwords:** do not change `POSTGRES_PASSWORD` after the first deployment. The database keeps the first one, so Dograh would no longer start. Changing `ADMIN_PASSWORD` changes the studio password only. Change the Dograh password in Dograh.
- **More calls:** set `MAX_CALLS` and use a bigger server. One 720p call used about 0.85 of a CPU.
- **Recordings and transcripts:** they open only in a browser signed in to Dograh, because Dograh's own storage has no protection. Dograh's public download links therefore ask for a sign-in too.
- **Another domain:** change it in `DOMAIN`, in Dokploy's domain and in the widget's Allowed Domains, then deploy.
- **A visitor page on another site:** put its address in `PAGE_ORIGINS`, for example `https://www.example.com`, and deploy.
- **Backups:** nothing is backed up unless you set it up. Everything is in the Docker volumes `postgres-data`, `minio-data` and `avatar-data`. Dokploy can back up volumes, or take a snapshot of the server's disk.
- **Deleting the service** in Dokploy with its volumes deletes your agents, recordings and avatars.

## If something is wrong

| What you see | Usual cause |
| --- | --- |
| Deployment stops with "Set ... in the Environment tab" | That setting is missing. |
| Deployment stops at `setup` | Read that container's log. Often `ADMIN_EMAIL` is not a valid address. |
| "Pool overlaps with other one on this address space" | Something else uses 172.30.55.0/24. Change it, and the two fixed addresses, in the compose file. |
| 404 page | The domain is missing or points to another service or port. |
| Certificate warning | DNS does not point here yet, port 80 is closed, or the Let's Encrypt email was not set. |
| Page opens but the call does not connect | The UDP ports above are closed, or `SERVER_IP` is wrong. |
