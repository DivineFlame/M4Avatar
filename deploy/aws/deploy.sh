#!/bin/bash
# Puts M4Avatar and Dograh on AWS. Run it in AWS CloudShell, in the region you want.
#   ./deploy.sh           show what would be created and the price, then ask before creating it
#   ./deploy.sh update    install a newer package on the existing server
#   ./deploy.sh allow-page https://...   let your Amplify page start calls on this server
#   ./deploy.sh status    address, state and the last lines of the install log
#   ./deploy.sh remove    delete the server (asks first; the disk with your data is kept)
set -euo pipefail
export AWS_PAGER=""
stack=m4avatar
type="${INSTANCE_TYPE:-m7i.xlarge}"; disk="${DISK_GB:-80}"; calls="${MAX_CALLS:-2}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; app="$(cd "$here/../.." && pwd)"
die() { echo "$*" >&2; exit 1; }
for tool in aws jq zip curl; do command -v "$tool" >/dev/null || die "'$tool' is missing. AWS CloudShell has it."; done
region="${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region || true)}}"
[[ -n "$region" ]] || die "Choose a region first, for example: export AWS_REGION=ap-south-1"
export AWS_REGION="$region" AWS_DEFAULT_REGION="$region"
account="$(aws sts get-caller-identity --query Account --output text)" || die "AWS did not accept this sign-in."
bucket="m4avatar-package-$account-$region"

output() { aws cloudformation describe-stacks --stack-name "$stack" --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
exists() { aws cloudformation describe-stacks --stack-name "$stack" >/dev/null 2>&1; }

upload() {
  local tmp; tmp="$(mktemp -d)"
  ln -s "$app" "$tmp/m4avatar"   # the server expects this folder name, whatever yours is called
  (cd "$tmp" && zip -qr m4avatar.zip m4avatar -x '*/.git/*' '*/.venv/*' '*/node_modules/*' '*/dist/*' 'm4avatar/data/*' '*/__pycache__/*' '*/.pytest_cache/*' '*/.env')
  aws s3 cp --only-show-errors "$tmp/m4avatar.zip" "s3://$bucket/m4avatar.zip"
  rm -f "$tmp/m4avatar.zip" "$tmp/m4avatar"; rmdir "$tmp"
}

remote() {  # runs a command on the server and prints what it said
  local id cmd state
  id="$(output ServerId)"
  cmd="$(aws ssm send-command --instance-ids "$id" --document-name AWS-RunShellScript --timeout-seconds 600 \
    --parameters "$(jq -n --arg c "$1" '{commands:[$c],executionTimeout:["3600"]}')" --query Command.CommandId --output text)" || return 1
  for _ in $(seq 360); do
    sleep 5
    state="$(aws ssm get-command-invocation --command-id "$cmd" --instance-id "$id" --query Status --output text 2>/dev/null || echo Pending)"
    case "$state" in Pending|InProgress|Delayed) ;; *) break ;; esac
  done
  aws ssm get-command-invocation --command-id "$cmd" --instance-id "$id" --query StandardOutputContent --output text | tail -n "${2:-25}"
  [[ "$state" == Success ]]
}

address() {  # prints the working address, or nothing
  local name; name="$(output ServerIp | tr . -)"
  for host in "$name.sslip.io" "$name.nip.io"; do
    curl -sf -m 8 -o /dev/null "https://$host/avatar/healthz" && { echo "https://$host"; return; }
  done
  return 0
}

finish() {
  local url password
  url="$1"; password="$(aws secretsmanager get-secret-value --secret-id "$(output PasswordId)" --query SecretString --output text)"
  cat <<END

Ready.
  Dograh:         $url        (sign in with the email you gave and the password below)
  Avatar studio:  $url/avatar/   (any user name, same password)
  Password:       $password
Next: follow "After it is running" in deploy/aws/README.md
END
}

wait_ready() {
  local url
  for i in $(seq 90); do
    url="$(address)"; [[ -n "$url" ]] && { finish "$url"; return; }
    (( i % 4 )) || echo "  still installing ($((i / 2)) min)"
    sleep 25
  done
  echo "It is not answering yet. The last lines of the install log:"
  remote "tail -n 40 /var/log/m4avatar-install.log" 40 || true
  die "Run './deploy.sh status' to look again, or './deploy.sh update' to retry the installation. The server is running and is being charged."
}

price() {  # price <service> <filter...>  -> US dollars per unit, or nothing
  local service="$1"; shift
  aws pricing get-products --region us-east-1 --service-code "$service" --filters "Type=TERM_MATCH,Field=regionCode,Value=$region" "$@" --output json 2>/dev/null \
    | jq -r '[.PriceList[] | fromjson | .terms.OnDemand[]?.priceDimensions[].pricePerUnit.USD | tonumber | select(. > 0)] | min // empty' 2>/dev/null || true
}

create() {
  exists && die "It is already set up here. Use './deploy.sh status' or './deploy.sh update'."
  [[ "$type" =~ ^[a-z0-9-]+\.[a-z0-9]+$ && "$disk" =~ ^[0-9]+$ && "$calls" =~ ^[0-9]+$ ]] || die "INSTANCE_TYPE, DISK_GB or MAX_CALLS is not valid."
  local zone image cpus quota hourly storage email reply
  zone="$(aws ec2 describe-instance-type-offerings --location-type availability-zone --filters "Name=instance-type,Values=$type" --query 'sort(InstanceTypeOfferings[].Location)[0]' --output text)"
  [[ "$zone" == "$region"* ]] || die "$type is not offered in $region."
  image="$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text)"
  cpus="$(aws ec2 describe-instance-types --instance-types "$type" --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text)"
  quota="$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-1216C47A --query Quota.Value --output text 2>/dev/null || true)"
  if [[ "$quota" =~ ^[0-9.]+$ ]] && (( ${quota%.*} < cpus )); then
    die "This AWS account may use only ${quota%.*} CPUs in $region and $type needs $cpus. Ask AWS to raise 'Running On-Demand Standard instances' (Service Quotas, EC2), then run this again."
  fi
  hourly="$(price AmazonEC2 "Type=TERM_MATCH,Field=instanceType,Value=$type" Type=TERM_MATCH,Field=operatingSystem,Value=Linux Type=TERM_MATCH,Field=tenancy,Value=Shared \
    Type=TERM_MATCH,Field=preInstalledSw,Value=NA Type=TERM_MATCH,Field=capacitystatus,Value=Used)"
  storage="$(price AmazonEC2 "Type=TERM_MATCH,Field=productFamily,Value=Storage" Type=TERM_MATCH,Field=volumeApiName,Value=gp3)"
  cat <<END

This will create in AWS account $account, region $region:
  - 1 server ($type, $cpus CPUs, Ubuntu 24.04) running Dograh and the avatar app
  - 1 encrypted disk of $disk GB for videos, agents and call recordings
  - 1 fixed public IP address
  - its own network and firewall (web and call ports only, no SSH)
  - 1 generated password in Secrets Manager
  - 1 permission role for the server, and 1 private storage bucket for the app package
END
  if [[ -n "$hourly" && -n "$storage" ]]; then
    awk -v h="$hourly" -v s="$storage" -v d="$disk" 'BEGIN{printf "\nCost when left on all month (730 hours), before tax:\n  server %.2f + disk %.2f + address %.2f + password 0.40 = about %.0f US dollars\n", h*730, s*d, 0.005*730, h*730+s*d+0.005*730+0.4}'
  else
    printf '\nThe price could not be read from AWS. See https://calculator.aws before you continue.\n'
  fi
  echo "Not included: internet traffic from calls, and the speech and language services you connect in Dograh."
  echo
  read -rp "Email for the Dograh sign-in: " email
  [[ "$email" =~ ^[^@[:space:]\"\$\`\\]+@[^@[:space:]\"\$\`\\]+\.[^@[:space:]\"\$\`\\]+$ ]] || die "That is not a valid email. Nothing was created."
  read -rp "Create all this now? Type yes: " reply
  [[ "$reply" == yes ]] || die "Nothing was created."

  if ! aws s3api head-bucket --bucket "$bucket" 2>/dev/null; then
    if [[ "$region" == us-east-1 ]]; then aws s3api create-bucket --bucket "$bucket" >/dev/null
    else aws s3api create-bucket --bucket "$bucket" --create-bucket-configuration "LocationConstraint=$region" >/dev/null; fi
    aws s3api put-public-access-block --bucket "$bucket" --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  fi
  echo "Uploading the app"; upload
  echo "Creating the server (about 5 minutes)"
  aws cloudformation deploy --stack-name "$stack" --template-file "$here/template.yaml" --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
    --parameter-overrides "AdminEmail=$email" "InstanceType=$type" "DiskGB=$disk" "MaxCalls=$calls" "ImageId=$image" "Zone=$zone" "PackageBucket=$bucket" \
    || { aws cloudformation describe-stack-events --stack-name "$stack" --query "StackEvents[?contains(ResourceStatus,'FAILED')].[LogicalResourceId,ResourceStatusReason]" --output text | tail -5
         die "AWS could not create it. The reason is above. Run './deploy.sh remove' before you try again."; }
  echo "Installing Dograh and the avatar app. You can leave this running."
  wait_ready
}

case "${1:-create}" in
  create) create ;;
  update)
    exists || die "Nothing is set up in $region yet."
    upload; echo "Updating. Calls in progress will drop."
    remote "/usr/local/sbin/m4avatar-update" 25 || die "The update failed. The log is above."
    ;;
  allow-page)
    page="${2:-}"; page="${page%/}"
    [[ "$page" =~ ^https://[A-Za-z0-9.-]+$ ]] || die "Give the page's address, for example: ./deploy.sh allow-page https://example.com"
    exists || die "Nothing is set up in $region yet."
    remote "/opt/m4avatar/deploy/server/allow-page.sh $page" 10 ;;
  status)
    exists || die "Nothing is set up in $region."
    url="$(address)"
    if [[ -n "$url" ]]; then finish "$url"; else echo "The server is not answering at its first address. (That is normal if you moved it to your own domain.)"; fi
    remote "tail -n 15 /var/log/m4avatar-install.log" 15 ;;
  remove)
    exists || die "Nothing is set up in $region."
    echo "This deletes the server, its address and its password in $region. The disk with your videos, agents and recordings is kept, and AWS keeps charging for it until you delete it."
    read -rp "Type remove to continue: " reply; [[ "$reply" == remove ]] || die "Nothing was changed."
    aws cloudformation delete-stack --stack-name "$stack"; aws cloudformation wait stack-delete-complete --stack-name "$stack"
    aws s3 rm --only-show-errors "s3://$bucket/m4avatar.zip" || true; aws s3api delete-bucket --bucket "$bucket" || true
    echo "Removed. Disks still kept, and charged, in $region:"
    aws ec2 describe-volumes --filters "Name=tag:Name,Values=$stack" --query 'Volumes[].[VolumeId,Size,CreateTime]' --output text
    echo "To delete one and all its data for good: aws ec2 delete-volume --region $region --volume-id <the vol-... id>" ;;
  *) die "Use: ./deploy.sh [update|allow-page|status|remove]" ;;
esac
