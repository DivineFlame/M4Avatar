# Put M4Avatar and Dograh on AWS

One command creates one server that runs both. Dograh opens at the main address, the avatar studio at `/avatar/`.

## What it creates and what it costs

Prices for Mumbai (`ap-south-1`), in US dollars before tax, read from AWS's price list in December 2026. The server is on all month (730 hours).

| What | Per month |
| --- | --- |
| Server, `m7i.xlarge` (4 CPUs, 16 GB memory) | 154.83 |
| Encrypted disk, 80 GB, for videos, agents and recordings | 7.30 |
| Fixed public IP address | 3.65 |
| Generated password in Secrets Manager | 0.40 |
| **Total** | **about 166** |

It also creates a private network, a firewall with only the web and call ports open, a permission role for the server, and a private storage bucket holding the app package (less than a cent).

**Not in the total**
- Internet traffic from calls: 0.1093 per GB, after AWS's monthly free allowance. My estimate is 1 to 2 GB for an hour of conversation.
- The speech and language services you choose in Dograh (speech to text, language model, voice). You pay those companies directly.
- Phone lines, if you add them.

The default is 2 conversations at the same time. For more, use a bigger server, for example `INSTANCE_TYPE=c7i.2xlarge MAX_CALLS=5 ./deploy.sh` (8 CPUs, server about 261 a month). The 5 is an estimate, so test it before relying on it.

## Before you start

- An AWS account with billing set up, and a sign-in that may create servers, networks, roles and storage (an administrator).
- New accounts sometimes may not use 4 CPUs yet. The script checks this and says what to ask AWS for.

## Create it

1. Sign in to AWS and choose the region at the top right. Mumbai suits visitors in India.
2. Open **CloudShell** (the `>_` icon in the top bar).
3. In CloudShell choose **Actions**, **Upload file**, and pick `m4avatar.zip`.
4. Run:

   ```
   unzip -q m4avatar.zip && ./m4avatar/deploy/aws/deploy.sh
   ```

   Or, instead of steps 3 and 4, take the code straight from GitHub:

   ```
   git clone https://github.com/DivineFlame/M4Avatar && ./M4Avatar/deploy/aws/deploy.sh
   ```

   Later commands on this page then start with `./M4Avatar/` instead of `./m4avatar/`.

5. It lists what it will create with today's price, asks for your email, and creates nothing until you type `yes`.
6. Expect roughly 15 to 25 minutes (an estimate). At the end it prints the address and the password. If CloudShell closes meanwhile, the installation carries on. Open it again and run `./m4avatar/deploy/aws/deploy.sh status`.

## After it is running

1. Open the address and sign in to Dograh with your email and the password. New sign-ups are closed.
2. In Dograh, connect your speech and language services, then create your agent.
3. In the agent's settings choose **Add to Website**, **Configure Widget**. Set it to **Voice**, enter this server's address (without `https://`) as the allowed domain, save, and copy the code.
4. Open `/avatar/`, type any user name and the password. Paste the code, then add your video. To try it before you have one, use `samples/sample-character.mp4` from the zip, a drawn character.
5. Choose **Talk to avatar**. The `/live/...` link on that button is the one to give visitors. Anyone who has it can talk to the avatar, and calls use your paid services.

## Add the visitor page on Amplify

This puts the page your visitors open on AWS Amplify. Dograh and the avatar stay on the server, so do this after the steps above work and a test call from `/avatar/` has succeeded. Amplify adds $0 a month on its Basic plan or $20 on Pro.

1. In the studio, copy the link of the **Talk to avatar** button. It looks like `https://1-2-3-4.sslip.io/avatar/live/0123456789ab`.
2. In the Amplify console open the `m4avatar` app and add an environment variable named `AVATAR_LINK` with that link as its value. Add it for both preview and production.
3. Create a new deployment by uploading `m4avatar-amplify-page.zip`. Use that file as it is. The big `m4avatar.zip` is for the server and fails on Amplify.
   Or connect the app to the GitHub repository and set its **Root directory** to `visitor-page`. Amplify then rebuilds the page after each push. Without that setting it fails, because the repository's top folder has no `package.json`.
4. Copy the address Amplify gives the page, then in CloudShell allow it to start calls:

   ```
   ./m4avatar/deploy/aws/deploy.sh allow-page https://the-address-amplify-gave
   ```

   Repeat for each address, for example preview, production and your own domain. Calls in progress drop each time.
5. Open the page and make a call.

If the page says "not connected to an avatar yet", `AVATAR_LINK` was missing when it was built. Set it and redeploy. If it says "cannot be reached", step 4 is missing for that address.

After deleting and re-adding an avatar, or moving the server to another domain, update `AVATAR_LINK` and redeploy.

## Later

| To do | How |
| --- | --- |
| Install a newer package | Upload the new `m4avatar.zip` to CloudShell, `unzip -qo m4avatar.zip`, then `./m4avatar/deploy/aws/deploy.sh update`. With GitHub, run `git -C M4Avatar pull` instead of uploading. Videos and agents are kept. |
| See the address, password and log | `./m4avatar/deploy/aws/deploy.sh status` |
| Use your own domain | Point its DNS A record at the server's address. In the AWS console open EC2, the `m4avatar` server, **Connect**, **Session Manager**, and run `sudo /opt/m4avatar/deploy/server/set-domain.sh avatar.example.com` |
| Pause the charge for the server | Stop the server in EC2. Disk and address are still charged. Start it again and everything comes back at the same address. |
| Back up | In EC2, create a snapshot of the server's disk. There are no automatic backups. |
| Delete it | `./m4avatar/deploy/aws/deploy.sh remove`. The disk is kept and charged until you delete it too. |

## Good to know

- The free address ends in `sslip.io`. It works at once, with a free certificate that renews itself.
- Changing the Dograh password in Dograh does not change the studio password.
- There is no SSH. Administration goes through AWS Session Manager.
- Dograh is fixed at version 1.55.0, the version this was tested with. Its usage reports to its makers are switched off.
- Everything is on one server, so the site is down while that server is down.
