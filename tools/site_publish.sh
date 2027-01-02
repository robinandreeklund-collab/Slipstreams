#!/usr/bin/env bash
# Publishes site/ on slipstreams.dev in two steps: the files first, under the page that is live now, then the page that asks for them.
# In one step a visitor can ask for home.css?v=N while the old file is still served, and the cache then keeps the old file under the
# new address for hours. Afterwards every file is compared at the address the page itself uses. Raise ?v= for each changed file first.
set -euo pipefail
site="$(cd "$(dirname "$0")/../site" && pwd)"; url=https://slipstreams.dev; t="$(mktemp -d)"; trap 'rm -rf "${t:?}"' EXIT
native() { command -v cygpath >/dev/null && cygpath -m "$1" || echo "$1"; }
deploy() { (cd "$t" && wrangler pages deploy "$(native "$1")" --project-name slipstreams --branch main --commit-dirty=true | grep -i "complete"); }
check() { bad=0; for a in $(grep -oE '(href|src)="/[a-z]+\.(css|js)\?v=[0-9]+"' "$site/index.html" | cut -d'"' -f2); do
  curl -sf "$url$a" | tr -d '\r' | cmp -s - <(tr -d '\r' < "$site/${a%%\?*}") && echo "same     $a" || { echo "DIFFERS  $a"; bad=1; }; done; return $bad; }
cp -r "$site" "$t/first"; curl -sf "$url/" > "$t/first/index.html"; deploy "$t/first"
# An address nobody has asked for shows when the new files are served everywhere we can see.
for f in "$site"/*.css "$site"/*.js; do n=$(basename "$f"); for i in $(seq 30); do curl -sf "$url/$n?fresh=$RANDOM$RANDOM" | tr -d '\r' | cmp -s - <(tr -d '\r' < "$f") && break; [ "$i" = 30 ] && { echo "$n is not out; the page is left as it was"; exit 1; }; sleep 2; done; done
check || { echo "an address the page uses already holds an old file: raise its ?v="; exit 1; }
deploy "$site"; sleep 5; curl -sf "$url/" | tr -d '\r' | cmp - <(tr -d '\r' < "$site/index.html") && echo "same     /"; check
