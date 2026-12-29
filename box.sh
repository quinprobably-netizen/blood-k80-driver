#!/usr/bin/env bash
# Sandboxed runner for offline K80 driver tests:
# no network, no SSH agent, no host home/Blood cache, no GPU device nodes, host NVIDIA libs masked.
set -euo pipefail
umask 077
work=$(realpath -e -- "${1:?usage: box.sh WORK COMMAND ...}")
shift
[[ $work == "$HOME"/.cache/tmp/* && -d $work && -O $work && $(stat -c %a "$work") == 700 ]]
state=$(mktemp -d "$work/.host.XXXXXXXX")
trap 'rm -rf -- "$state"' EXIT
mkdir -p "$state"/{home/cache,tmp}
core=1
if [[ $(prlimit --core --noheadings --raw --output HARD) == 0 ]]; then core=0; fi
mask=()
while IFS= read -r -d '' path; do mask+=(--ro-bind /dev/null "$path"); done < <(
  find /usr/lib /usr/bin /usr/lib32 /usr/local/lib -maxdepth 4 -type f \
    \( -name 'libcuda*.so*' -o -name 'libnvidia*.so*' -o -name 'libnvcuvid.so*' -o -name 'nvidia-*' \) -print0 2>/dev/null)
blood_dir="$HOME/.local/blood/install"
if [[ ! -x "$blood_dir/blood" && -x "$HOME/.local/blood/blood" ]]; then
  blood_dir="$HOME/.local/blood"
fi
prlimit --core="$core:$core" env -i PATH=/usr/bin bwrap --clearenv --unshare-all --new-session --die-with-parent \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 \
  "${mask[@]}" --dev /dev --proc /proc --ro-bind "$blood_dir" /opt/blood \
  --bind "$work" "$work" --bind "$state/tmp" /tmp --chdir "$work" \
  --setenv HOME "$state/home" --setenv XDG_CACHE_HOME "$state/home/cache" --setenv TMPDIR /tmp \
  --setenv PATH /opt/blood:/usr/bin:/bin --setenv LC_ALL C --setenv BLOOD_CC /usr/bin/clang \
  --setenv BLOOD_NO_VERDICT_CACHE 1 --setenv RAYON_NUM_THREADS 2 -- "$@"
