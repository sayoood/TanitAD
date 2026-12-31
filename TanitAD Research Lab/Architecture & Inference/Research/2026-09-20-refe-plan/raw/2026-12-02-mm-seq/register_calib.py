"""MM 2026-12-02: register a frozen-card calibration sha in GOALS_AND_CLAIMS, then (and only then) release the chain.

Two modes, run in order:
  prepare <vagt|d7>  sha256 the CALIB file (checks the sidecar), fetch the remote tip, insert one registration sentence
                     into the claim row's evidence cell (the row stays one line), bank a copy of the CALIB file next to
                     the card, and write the lander items + message under mm/land/calib_<kind>/. Prints the land command.
  finish  <vagt|d7>  after the land: the REMOTE tip (ls-remote, not the local ref) must hold the row with the sha AND the
                     banked CALIB blob must hash to the sha; only then write the sha (only) into the chain's marker file.
Nothing here touches a running chain except that final marker write, which is the release the chain is waiting for.
"""
import hashlib, json, os, subprocess, sys, datetime

MIRROR = 'C:/Users/Admin/tanitad-push'
BRANCH = 'agent/arch-inf-20260803'
GAC = 'Project Steering/GOALS_AND_CLAIMS.md'
PK = 'TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/'
LANDPY = 'C:/Users/Admin/AppData/Local/Temp/claude/D--Projects-TanitAD/7bf339a1-1c82-4bf4-aa5a-1e55c3e7a0e1/scratchpad/land.py'
KINDS = {
    'vagt': dict(src='F:/vagt_run/read/CALIB.json', side='F:/vagt_run/read/CALIB.sha256',
                 marker='F:/vagt_run/read/CALIB_REGISTERED', row='| **H-VAGT-TRK-1,',
                 bank=PK + 'raw/2026-11-29-vagt/readchain/calib/CALIB.json',
                 what='VAGT read phase-1 calibration on HC40 (run_vagt_read.sh `calibrate`)', gate='phase 2 (navtest)'),
    'd7': dict(src='F:/vagt_run/joint/CALIB_D7.json', side='F:/vagt_run/joint/CALIB_D7.sha256',
               marker='F:/vagt_run/joint/CALIB_D7_REGISTERED', row='| **H-VTVA-TRK-1,',
               bank=PK + 'raw/2026-11-29-vagt/joint/calib/CALIB_D7.json',
               what='D7 joint calibration on HC40 (post_d7.sh step C1, calib_d7.py)', gate='the joint navtest read'),
    'fcst': dict(src='F:/vagt_forecast_run/read/CALIB_F.json', side='F:/vagt_forecast_run/read/CALIB_F.sha256',
                 marker='F:/vagt_forecast_run/CALIB_F_REGISTERED', row='| **H-VAGT-FCAST-1,',
                 bank=PK + 'raw/2026-11-29-vagt/forecast/post/calib/CALIB_F.json',
                 what='forecast-head HC40 calibration (post_fcst.sh S6, calib_f.py build: tau*_F, R*_JF)', gate='the J_F navtest read'),
}
LAND = 'E:/Projects/TanitAD-artifacts/mm/land/'


def git(*a, inp=None):
    r = subprocess.run(['git', '-C', MIRROR] + list(a), input=inp, capture_output=True)
    if r.returncode != 0:
        sys.exit('git %s failed: %s' % (' '.join(a), r.stderr.decode('utf-8', 'replace')[:400]))
    return r.stdout


def remote_tip():
    out = git('ls-remote', 'origin', 'refs/heads/' + BRANCH).decode().split()
    assert out, 'ls-remote returned nothing'
    tip = out[0]
    git('fetch', '-q', 'origin', BRANCH)
    git('cat-file', '-e', tip + '^{commit}')
    return tip


def sha_of(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def summary(path):
    d = json.load(open(path, encoding='utf-8'))
    keys = []
    for k in ('navtest_allowed', 'outcome', 'tau', 'threshold', 'ranking', 'chosen_ranking', 'n', 'n_tokens'):
        if k in d:
            keys.append('%s %s' % (k, json.dumps(d[k])[:60]))
    return '; '.join(keys) if keys else 'keys: ' + ', '.join(list(d)[:8])


def prepare(kind):
    K = KINDS[kind]
    sha = sha_of(K['src'])
    side = open(K['side'], encoding='utf-8').read().split()[0]
    assert side == sha, 'sidecar %s != sha256 %s' % (side, sha)
    if os.path.exists(K['marker']):
        sys.exit('marker already exists: ' + K['marker'])
    tip = remote_tip()
    blob = git('rev-parse', '%s:%s' % (tip, GAC)).decode().strip()
    text = git('show', '%s:%s' % (tip, GAC))
    nl = b'\r\n' if b'\r\n' in text[:5000] else b'\n'
    lines = text.split(nl)
    hits = [i for i, l in enumerate(lines) if l.startswith(K['row'].encode())]
    assert len(hits) == 1, 'row %r found %d times' % (K['row'], len(hits))
    i = hits[0]
    row = lines[i]
    assert sha.encode() not in row, 'sha already in the row'
    cut = row.rstrip().rfind(b' | ', 0, len(row.rstrip()) - 2)
    assert cut > 0 and row.rstrip().endswith(b'|'), 'row shape unexpected'
    r = subprocess.run(['git', '-C', MIRROR, 'cat-file', '-e', '%s:%s' % (tip, K['bank'])], capture_output=True)
    assert r.returncode != 0, 'bank path already exists at the tip: ' + K['bank']
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    bank_short = 'PK/' + K['bank'][len(PK):]
    sent = (' **CALIB REGISTERED (%s, MM, before any navtest read):** %s, `%s` sha256 `%s` (%s); '
            'the chain refuses %s unless its marker holds exactly this sha.' % (now, K['what'], bank_short, sha, summary(K['src']), K['gate']))
    lines[i] = row[:cut] + sent.encode('utf-8') + row[cut:]
    out = LAND + 'calib_%s/' % kind
    os.makedirs(out, exist_ok=True)
    open(out + 'GOALS_AND_CLAIMS.md', 'wb').write(nl.join(lines))
    open(out + os.path.basename(K['src']), 'wb').write(open(K['src'], 'rb').read())
    assert sha_of(out + os.path.basename(K['src'])) == sha
    items = [[GAC, out + 'GOALS_AND_CLAIMS.md', 'raw', 'base=' + blob],
             [K['bank'], out + os.path.basename(K['src']), 'raw', 'base=<absent>']]
    for it in items:
        assert len(it[0]) <= 200, it[0]
    json.dump(items, open(out + 'items.json', 'w'), indent=1)
    msg = ('REFe %s: register the CALIB sha %s in %s before the read\n\n%s.\nBanked: %s.\n\n'
           'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n') % (
        'VAGT' if kind == 'vagt' else 'D7', sha[:8], 'H-VAGT-TRK-1' if kind == 'vagt' else 'H-VTVA-TRK-1', K['what'], bank_short)
    open(out + 'msg.txt', 'w', encoding='utf-8', newline='\n').write(msg)
    print('sha256', sha)
    print('tip', tip, 'GAC blob', blob, 'row line', i + 1)
    print('LAND: cd /c/Users/Admin/tanitad-push; timeout 900 python "%s" "%sitems.json" "%smsg.txt"' % (LANDPY, out, out))
    print("THEN: python -I E:/Projects/TanitAD-artifacts/mm/reg/register_calib.py finish", kind)


def finish(kind):
    K = KINDS[kind]
    sha = sha_of(K['src'])
    tip = remote_tip()
    row = [l for l in git('show', '%s:%s' % (tip, GAC)).split(b'\n') if l.startswith(K['row'].encode())]
    assert len(row) == 1 and sha.encode() in row[0], 'remote tip %s: row does not carry %s' % (tip, sha)
    banked = git('show', '%s:%s' % (tip, K['bank']))
    assert hashlib.sha256(banked).hexdigest() == sha, 'banked CALIB on the remote does not hash to the sha'
    if os.path.exists(K['marker']):
        got = open(K['marker'], encoding='utf-8').read().strip()
        sys.exit('marker exists, holds %s (match=%s)' % (got, got == sha))
    with open(K['marker'], 'w', encoding='ascii', newline='') as f:
        f.write(sha)
    print('REGISTERED on remote tip', tip, '; marker', K['marker'], 'written:', sha)


if __name__ == '__main__':
    mode, kind = sys.argv[1], sys.argv[2]
    assert kind in KINDS and mode in ('prepare', 'finish')
    (prepare if mode == 'prepare' else finish)(kind)
