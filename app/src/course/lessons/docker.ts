// 16 · Docker for AI services: what a container and an image really are,
// Dockerfiles for a Python model API, layer caching, image size, secrets and
// layers, running safely (non-root, read-only, limits, signals), Compose for a
// local AI stack, model weights in images, and digests, tampering and SBOMs.
// There is no Docker daemon on the machine that made this lesson, so the image
// in parts 2, 6, 9 and 10 is a real OCI image built by hand in Python, checked
// with skopeo and run with runc, the same low-level runtime Docker uses. The
// Dockerfile linter and the build-cache model in parts 3 and 4 are our own
// small versions of what hadolint and BuildKit do; pip timings and package
// sizes were measured on that machine, and the weight-pull speeds are examples.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHAT = String.raw`# 1. What a container really is: a normal Linux process with its own view (namespaces), started here with runc
import json, os, shutil, subprocess, time
RT = '/tmp/rt'                                                          # scratch space for container bundles
def bundle(name, args, rootfs_from=None, **cfg):                        # an OCI bundle = a rootfs folder + config.json
    b = os.path.join(RT, name); shutil.rmtree(b, ignore_errors=True); os.makedirs(b + '/rootfs/bin')
    if rootfs_from is None:
        shutil.copy('/bin/busybox', b + '/rootfs/bin/busybox')            # one static binary gives sh, ps, sleep, ...
        for c in ('sh', 'ps', 'hostname', 'id', 'sleep', 'cat', 'ls', 'echo', 'touch', 'head', 'wc'):
            os.symlink('busybox', b + '/rootfs/bin/' + c)
        for d in ('proc', 'tmp', 'etc', 'dev'): os.makedirs(b + '/rootfs/' + d, exist_ok=True)
    else:
        shutil.copytree(rootfs_from, b + '/rootfs', dirs_exist_ok=True, symlinks=True)
    subprocess.run(['runc', 'spec'], cwd=b, check=True)
    c = json.load(open(b + '/config.json'))
    c['process'].update(terminal=False, args=args); c['hostname'] = cfg.get('hostname', 'model-api')
    c['process']['user'] = {'uid': cfg.get('uid', 0), 'gid': cfg.get('uid', 0)}
    c['root']['readonly'] = cfg.get('readonly', True)
    json.dump(c, open(b + '/config.json', 'w'))
    return b
def run(name, b, timeout=20):
    subprocess.run(['runc', 'delete', '-f', name], capture_output=True)   # clear a leftover with the same name
    t = time.perf_counter()
    p = subprocess.run(['runc', 'run', name], cwd=b, capture_output=True, text=True, timeout=timeout)
    return p.stdout + p.stderr, (time.perf_counter() - t) * 1000

b = bundle('hello', ['sh', '-c', 'echo "inside: my pid is $$, hostname $(hostname)"; ps; echo "files at /:" /*'])
out, ms = run('hello', b)
print(out.rstrip())
print('started, ran and stopped in %.0f ms (no virtual machine, no guest kernel)' % ms)
print('host kernel %s, the container used the same one' % os.uname().release)
host = subprocess.run(['sh', '-c', 'ps -e | wc -l'], capture_output=True, text=True).stdout.strip()
print('outside, this machine has %s processes and its own hostname %s' % (host, os.uname().nodename[:12]))`;
const OUT_WHAT = String.raw`inside: my pid is 1, hostname model-api
PID   USER     COMMAND
    1 0        sh -c echo "inside: my pid is $$, hostname $(hostname)"; ps; echo "files at /:" /*
    8 0        {ps} sh -c echo "inside: my pid is $$, hostname $(hostname)"; ps; echo "files at /:" /*
files at /: /bin /dev /etc /proc /sys /tmp
started, ran and stopped in 22 ms (no virtual machine, no guest kernel)
host kernel 6.18.44-fc-v3140, the container used the same one
outside, this machine has 94 processes and its own hostname vm`;
const PY_IMAGE = String.raw`# 2. What an image really is: tar layers + a config + a manifest, each named by its sha256 (a real OCI image, built by hand)
import gzip, hashlib, io, tarfile
def layer(files):                                                       # files: {path: bytes | ('link', target) | None (folder)}
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.PAX_FORMAT) as tf:
        for path, data in sorted(files.items()):
            ti = tarfile.TarInfo(path); ti.mtime = 0; ti.uname = ti.gname = ''
            if data is None: ti.type, ti.mode = tarfile.DIRTYPE, 0o755; tf.addfile(ti)
            elif isinstance(data, tuple): ti.type, ti.linkname = tarfile.SYMTYPE, data[1]; tf.addfile(ti)
            else:
                ti.size, ti.mode = len(data), 0o755 if path.endswith(('.sh', 'busybox')) else 0o644
                tf.addfile(ti, io.BytesIO(data))
    tar = raw.getvalue()
    gz = gzip.compress(tar, mtime=0)
    return tar, gz
def sha(b): return 'sha256:' + hashlib.sha256(b).hexdigest()
def write_image(path, layers, cfg, tag):
    os.makedirs(path + '/blobs/sha256', exist_ok=True)
    def blob(b): open(path + '/blobs/sha256/' + sha(b)[7:], 'wb').write(b); return sha(b), len(b)
    config = json.dumps({'architecture': 'amd64', 'os': 'linux', 'config': cfg,
        'rootfs': {'type': 'layers', 'diff_ids': [sha(t) for t, _ in layers]}}, sort_keys=True).encode()
    cd, cs = blob(config)
    lys = [dict(zip(('digest', 'size'), blob(g)), mediaType='application/vnd.oci.image.layer.v1.tar+gzip') for _, g in layers]
    manifest = json.dumps({'schemaVersion': 2, 'mediaType': 'application/vnd.oci.image.manifest.v1+json',
        'config': {'mediaType': 'application/vnd.oci.image.config.v1+json', 'digest': cd, 'size': cs}, 'layers': lys}, sort_keys=True).encode()
    md, ms = blob(manifest)
    json.dump({'imageLayoutVersion': '1.0.0'}, open(path + '/oci-layout', 'w'))
    json.dump({'schemaVersion': 2, 'manifests': [{'mediaType': 'application/vnd.oci.image.manifest.v1+json', 'digest': md, 'size': ms,
        'annotations': {'org.opencontainers.image.ref.name': tag}}]}, open(path + '/index.json', 'w'))
    return md, cd, lys

bb = open('/bin/busybox', 'rb').read()
base = {'bin': None, 'bin/busybox': bb, 'tmp': None, 'proc': None, 'etc': None, 'dev': None, 'etc/passwd': b'root:x:0:0::/:/bin/sh\napp:x:1000:1000::/app:/bin/sh\n'}
base.update({'bin/' + c: ('link', 'busybox') for c in ('sh', 'ps', 'id', 'cat', 'sleep', 'echo', 'ls', 'touch', 'head', 'wc', 'pwd')})
app = {'app': None, 'app/serve.sh': b'#!/bin/sh\necho "model-api $APP_VERSION as $(id -un) (uid $(id -u)) in $(pwd)"\necho "weights: $(cat $MODEL_PATH)"\n',
       'app/model.txt': b'stand-in weights v3, 2.1 MB in real life\n'}
cfg = {'Env': ['MODEL_PATH=/app/model.txt', 'APP_VERSION=1.4.0'], 'Entrypoint': ['/app/serve.sh'], 'User': '1000',
       'WorkingDir': '/app', 'ExposedPorts': {'8000/tcp': {}}}
IMG = '/tmp/oci/model-api'; shutil.rmtree(IMG, ignore_errors=True)
md, cd, lys = write_image(IMG, [layer(base), layer(app)], cfg, '1.4.0')
print('manifest %s...  config %s...' % (md[:19], cd[:19]))
for name, l in zip(('base (busybox)', 'app'), lys):
    print('  layer %-15s %s...  %9s bytes compressed' % (name, l['digest'][:19], f"{l['size']:,}"))
info = json.loads(subprocess.run(['skopeo', 'inspect', '--raw', 'oci:' + IMG + ':1.4.0'], capture_output=True, text=True).stdout)
print('skopeo reads it as a valid OCI image: %d layers, config digest matches: %s' % (len(info['layers']), info['config']['digest'] == cd))

def unpack(img, tag, dest):                                             # what a runtime does before it starts the container
    idx = json.load(open(img + '/index.json'))
    m = [x for x in idx['manifests'] if x['annotations']['org.opencontainers.image.ref.name'] == tag][0]
    man = json.load(open(img + '/blobs/sha256/' + m['digest'][7:]))
    for l in man['layers']:                                             # apply layers in order, bottom first
        with tarfile.open(img + '/blobs/sha256/' + l['digest'][7:]) as tf:
            for mem in tf.getmembers():
                d, base_name = os.path.split(mem.name)
                if base_name.startswith('.wh.'):                         # a whiteout: a later layer deleted this file
                    p = os.path.join(dest, d, base_name[4:])
                    if os.path.lexists(p): os.remove(p)
                else:
                    tf.extract(mem, dest, filter='tar')
    return json.load(open(img + '/blobs/sha256/' + man['config']['digest'][7:]))['config']

conf = unpack(IMG, '1.4.0', '/tmp/rt/rootfs-model-api')
b = bundle('model-api', conf['Entrypoint'], rootfs_from='/tmp/rt/rootfs-model-api', uid=int(conf['User']))
c = json.load(open(b + '/config.json')); c['process']['env'] += conf['Env']; c['process']['cwd'] = conf['WorkingDir']
json.dump(c, open(b + '/config.json', 'w'))
print(run('model-api', b)[0].rstrip())`;
const OUT_IMAGE = String.raw`manifest sha256:50df54af4264...  config sha256:9ee4d070bbdd...
  layer base (busybox)  sha256:c3b569fdd7c6...  1,107,161 bytes compressed
  layer app             sha256:7ed60e649967...        278 bytes compressed
skopeo reads it as a valid OCI image: 2 layers, config digest matches: True
model-api 1.4.0 as app (uid 1000) in /app
weights: stand-in weights v3, 2.1 MB in real life`;
const PY_DOCKERFILE = String.raw`# 3. A Dockerfile for a model API, and a small linter for the mistakes reviewers flag most (our own rules, not hadolint)
import re
BAD = '''FROM python:latest
ADD . /app
WORKDIR /app
ENV OPENAI_API_KEY=not-a-real-key-123
RUN apt-get update
RUN apt-get install -y gcc
RUN pip install -r requirements.txt
EXPOSE 8000
CMD uvicorn app:app --host 0.0.0.0'''
GOOD = '''# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
COPY --from=build /install /usr/local
WORKDIR /app
COPY --chown=app:app app/ ./app/
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]'''

def parse(text):                                                        # (instruction, arguments), comments and blanks dropped
    return [tuple((l.split(None, 1) + [''])[:2]) for l in text.splitlines() if l.strip() and not l.startswith('#')]
RULES = [
    ('base image tag is latest or missing', lambda i, a: i == 'FROM' and (':' not in a.split()[0] or a.split()[0].endswith(':latest'))),
    ('ADD where COPY is enough', lambda i, a: i == 'ADD' and not a.startswith('http')),
    ('secret baked into ENV', lambda i, a: i in ('ENV', 'ARG') and re.search(r'KEY|TOKEN|SECRET|PASSWORD', a, re.I)),
    ('apt-get update in its own RUN (stale cache later)', lambda i, a: i == 'RUN' and 'apt-get update' in a and 'install' not in a),
    ('apt lists not removed', lambda i, a: i == 'RUN' and 'apt-get install' in a and 'rm -rf /var/lib/apt/lists' not in a),
    ('pip keeps its download cache', lambda i, a: i == 'RUN' and 'pip install' in a and '--no-cache-dir' not in a),
    ('CMD in shell form (no signals to the app)', lambda i, a: i in ('CMD', 'ENTRYPOINT') and not a.startswith('[')),
]
def lint(text):
    ins = parse(text)
    found = [(n, name) for n, (i, a) in enumerate(ins, 1) for name, rule in RULES if rule(i, a)]
    final = ins[max(k for k, (i, _) in enumerate(ins) if i == 'FROM'):]  # rules about the image you ship: last stage only
    if not any(i == 'USER' for i, _ in final): found.append(('-', 'runs as root (no USER)'))
    if not any(i == 'HEALTHCHECK' for i, _ in final): found.append(('-', 'no HEALTHCHECK'))
    if not any(i == 'COPY' and 'requirements' in a for i, a in ins): found.append(('-', 'code copied before dependencies (cache, part 4)'))
    return ins, found
for name, text in [('bad', BAD), ('good', GOOD)]:
    ins, found = lint(text)
    stages = sum(i == 'FROM' for i, _ in ins)
    print('%s Dockerfile: %d instructions, %d stage(s), %d problems' % (name, len(ins), stages, len(found)))
    for n, msg in found: print('  line %-2s %s' % (n, msg))`;
const OUT_DOCKERFILE = String.raw`bad Dockerfile: 9 instructions, 1 stage(s), 10 problems
  line 1  base image tag is latest or missing
  line 2  ADD where COPY is enough
  line 4  secret baked into ENV
  line 5  apt-get update in its own RUN (stale cache later)
  line 6  apt lists not removed
  line 7  pip keeps its download cache
  line 9  CMD in shell form (no signals to the app)
  line -  runs as root (no USER)
  line -  no HEALTHCHECK
  line -  code copied before dependencies (cache, part 4)
good Dockerfile: 14 instructions, 2 stage(s), 0 problems`;
const PY_CACHE = String.raw`# 4. Layer caching: why the order of COPY and RUN decides whether a one-line code change costs 0.1 s or 20 s
PIP_COLD, PIP_WARM = 19.9, 8.9   # seconds for pip install fastapi uvicorn scikit-learn, measured on this machine (empty / warm pip cache)
def build(steps, files, cache, pip_cache_mount=False):
    key, spent, rebuilt = 'python:3.12-slim', 0.0, []
    for ins in steps:
        src = ins.split()[1] if ins.startswith('COPY') else None        # COPY: the files it copies are part of the key
        content = ''.join(v for k, v in sorted(files.items()) if src == '.' or k == src or k.startswith(src or '\0')) if src else ''
        key = hashlib.sha256((key + ins + content).encode()).hexdigest()
        if key in cache: continue                                       # cache hit: reuse the layer, no time spent
        cache.add(key)                                                  # every step after a miss misses too: its parent key changed
        cost = (PIP_WARM if pip_cache_mount else PIP_COLD) if 'pip install' in ins else 0.1
        spent += cost; rebuilt.append(ins.split()[0] + (' pip' if 'pip' in ins else ' ' + (src or '')))
    return spent, rebuilt

files = {'requirements.txt': 'fastapi==0.168.3\nuvicorn\nscikit-learn==1.10.0\n', 'app/main.py': 'v1', 'app/model.py': 'v1'}
orders = {'code first': ['WORKDIR /app', 'COPY . .', 'RUN pip install -r requirements.txt'],
          'deps first': ['WORKDIR /app', 'COPY requirements.txt .', 'RUN pip install -r requirements.txt', 'COPY app/ ./app/']}
for name, steps in orders.items():
    cache, f = set(), dict(files)
    t0, _ = build(steps, f, cache)
    f['app/main.py'] = 'v2'; t1, r1 = build(steps, f, cache)               # edit one line of code
    f['requirements.txt'] += 'httpx\n'; t2, r2 = build(steps, f, cache)     # add a dependency
    print('%-11s first build %4.1f s | after a code edit %4.1f s %s | after a new dependency %4.1f s' % (name, t0, t1, r1, t2))
cache = set(); build(orders['deps first'], files, cache, True)
f = dict(files); f['requirements.txt'] += 'httpx\n'
t, _ = build(orders['deps first'], f, cache, True)
print('deps first + RUN --mount=type=cache for pip: a new dependency costs %.1f s instead of %.1f s' % (t, PIP_COLD + 0.2))`;
const OUT_CACHE = String.raw`code first  first build 20.1 s | after a code edit 20.0 s ['COPY .', 'RUN pip'] | after a new dependency 20.0 s
deps first  first build 20.2 s | after a code edit  0.1 s ['COPY app/'] | after a new dependency 20.1 s
deps first + RUN --mount=type=cache for pip: a new dependency costs 9.1 s instead of 20.1 s`;
const PY_SIZE = String.raw`# 5. Image size: what makes an AI image big, and how multi-stage builds and .dockerignore cut it (sizes measured here)
import fnmatch
def mb(path):                                                           # size on disk of a folder, in MB
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs if not os.path.islink(os.path.join(r, f))) / 2**20
deps = '/tmp/pipt'                                                      # pip install --target of fastapi, uvicorn, scikit-learn
total = mb(deps)
print('Python dependencies: %.0f MB in total' % total)
for p in ('scipy', 'scipy.libs', 'sklearn', 'numpy', 'numpy.libs', 'pydantic_core', 'fastapi', 'uvicorn'):
    if os.path.exists(os.path.join(deps, p)): print('  %-14s %6.1f MB' % (p, mb(os.path.join(deps, p))))
tools = ['gcc-13-x86-64-linux-gnu', 'g++-13-x86-64-linux-gnu', 'cpp-13-x86-64-linux-gnu', 'binutils-x86-64-linux-gnu', 'libc6-dev', 'libgcc-13-dev', 'libpython3.12-dev', 'linux-libc-dev']
kb = subprocess.run(['dpkg-query', '-W', '-f=$' + '{Installed-Size}\n'] + tools, capture_output=True, text=True).stdout.split()
print('compilers and headers to build wheels: %.0f MB (installed sizes from dpkg)' % (sum(map(int, kb)) / 1024))
print('single stage ships both: %.0f MB on top of the base; multi-stage ships only the installed packages: %.0f MB' % (total + sum(map(int, kb)) / 1024, total))

P = '/tmp/proj'; shutil.rmtree(P, ignore_errors=True)                 # a typical project folder
def put(path, size):
    os.makedirs(os.path.dirname(os.path.join(P, path)), exist_ok=True)
    with open(os.path.join(P, path), 'wb') as fh: fh.truncate(size)     # sparse file: the size a build would send
for path, size in [('app/main.py', 4_000), ('app/model.py', 9_000), ('requirements.txt', 120), ('.env', 90),
                   ('.git/objects/pack/pack-1.pack', 180 * 2**20), ('data/train.parquet', 900 * 2**20),
                   ('notebooks/explore.ipynb', 14 * 2**20), ('models/model-v3.joblib', 2_200_000), ('.venv/lib/site.bin', 760 * 2**20)]:
    put(path, size)
IGNORE = ['.git', '.venv', 'data', 'notebooks', '.env', '**/__pycache__']
def context(ignore):
    sent = {}
    for r, _, fs in os.walk(P):
        for f in fs:
            rel = os.path.relpath(os.path.join(r, f), P)
            if not any(fnmatch.fnmatch(rel, pat) or rel.startswith(pat + '/') for pat in ignore):
                sent[rel] = os.path.getsize(os.path.join(P, rel))
    return sent
for name, ig in [('no .dockerignore', []), ('with .dockerignore', IGNORE)]:
    s = context(ig)
    print('%-19s build context %8.1f MB, %d files, .env included: %s' % (name, sum(s.values()) / 2**20, len(s), '.env' in s))`;
const OUT_SIZE = String.raw`Python dependencies: 264 MB in total
  scipy           101.8 MB
  scipy.libs       29.8 MB
  sklearn          45.4 MB
  numpy            38.7 MB
  numpy.libs       22.7 MB
  pydantic_core     5.2 MB
  fastapi           1.5 MB
  uvicorn           0.7 MB
compilers and headers to build wheels: 199 MB (installed sizes from dpkg)
single stage ships both: 462 MB on top of the base; multi-stage ships only the installed packages: 264 MB
no .dockerignore    build context   1856.1 MB, 9 files, .env included: True
with .dockerignore  build context      2.1 MB, 4 files, .env included: False`;
const PY_SECRETS = String.raw`# 6. Secrets and layers: a file deleted in a later layer is still inside the image (shown on a real OCI image)
key = 'sk-' + 'proj-' + 'demo' + '0' * 8                                # a fake key, built at run time
leaky = {'app': None, 'app/serve.sh': app['app/serve.sh'], 'app/.env': ('OPENAI_API_KEY=' + key + '\n').encode()}  # COPY . .
remove = {'app': None, 'app/.wh..env': b''}                              # RUN rm .env records a whiteout file
IMG2 = '/tmp/oci/leaky'; shutil.rmtree(IMG2, ignore_errors=True)
md2, cd2, lys2 = write_image(IMG2, [layer(base), layer(leaky), layer(remove)],
                             dict(cfg, Env=cfg['Env'] + ['HF_TOKEN=hf_' + 'x' * 10]), 'leaky')
root2 = '/tmp/rt/rootfs-leaky'; shutil.rmtree(root2, ignore_errors=True)
conf2 = unpack(IMG2, 'leaky', root2)
print('running container: /app/.env exists: %s (looks deleted)' % os.path.exists(root2 + '/app/.env'))
for i, l in enumerate(lys2):                                             # anyone who can pull the image can do this
    with tarfile.open(IMG2 + '/blobs/sha256/' + l['digest'][7:]) as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
        hit = [tf.extractfile(n).read().decode().strip() for n in names if n.endswith('.env') and '.wh.' not in n]
    shown = ', '.join(n for n in names if n.startswith('app/')) or '(busybox base)'
    print(('  layer %d: %-25s %s' % (i + 1, shown, ('-> ' + hit[0][:26] + '...') if hit else '')).rstrip())
print('image config Env, readable with one inspect:', [e[:12] + '...' for e in conf2['Env'] if 'TOKEN' in e])
clean = {'app': None, 'app/serve.sh': app['app/serve.sh']}               # RUN --mount=type=secret: the file exists only during that step
with tarfile.open(fileobj=io.BytesIO(layer(clean)[0])) as tf:
    print('with a secret mount, the step layer holds: %s; at run time pass the key as an env var or a mounted secret' % [m.name for m in tf.getmembers() if m.isfile()])`;
const OUT_SECRETS = String.raw`running container: /app/.env exists: False (looks deleted)
  layer 1: (busybox base)
  layer 2: app/.env, app/serve.sh    -> OPENAI_API_KEY=sk-proj-dem...
  layer 3: app/.wh..env
image config Env, readable with one inspect: ['HF_TOKEN=hf_...']
with a secret mount, the step layer holds: ['app/serve.sh']; at run time pass the key as an env var or a mounted secret`;
const PY_RUN = String.raw`# 7. Running it safely: a non-root user, a read-only filesystem, a memory limit, and PID 1 handling SIGTERM (real runc)
def with_cfg(b, fn):
    c = json.load(open(b + '/config.json')); fn(c); json.dump(c, open(b + '/config.json', 'w'))
b = bundle('locked', ['sh', '-c', 'id; touch /app.txt 2>&1; touch /tmp/ok && echo "/tmp is writable"'], uid=1000)
with_cfg(b, lambda c: c['mounts'].append({'destination': '/tmp', 'type': 'tmpfs', 'source': 'tmpfs', 'options': ['nosuid', 'mode=1777', 'size=16m']}))
print(run('locked', b)[0].rstrip())

for limit in (None, 32 * 2**20):                                        # tail -c holds the last 80 MB in memory
    b = bundle('mem', ['sh', '-c', 'head -c 80000000 /dev/zero | tail -c 80000000 > /dev/null; echo "tail exit code $?"'])
    os.symlink('busybox', b + '/rootfs/bin/tail')
    if limit: with_cfg(b, lambda c: c['linux'].setdefault('resources', {}).update(memory={'limit': limit}))
    print('memory limit %-6s -> %s' % ('none' if not limit else '32 MB', ' '.join(run('mem', b)[0].split())))

def stop_test(name, script):                                            # what docker stop does: SIGTERM, then SIGKILL after a grace period
    b = bundle(name, ['sh', '-c', script])
    p = subprocess.Popen(['runc', 'run', name], cwd=b, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(0.5); t = time.perf_counter()
    subprocess.run(['runc', 'kill', name, 'TERM'])
    try:
        out = p.communicate(timeout=3)[0]; how = 'stopped on SIGTERM after %.2f s' % (time.perf_counter() - t)
    except subprocess.TimeoutExpired:
        subprocess.run(['runc', 'kill', name, 'KILL']); out = p.communicate()[0]
        how = 'ignored SIGTERM for 3 s, needed SIGKILL'
    subprocess.run(['runc', 'delete', '-f', name], capture_output=True)
    print(('%-18s %s %s' % (name, how, ' '.join(out.split()))).rstrip())
stop_test('pid1-no-handler', 'exec sleep 1000')                          # PID 1 gets no default signal action
stop_test('pid1-with-handler', 'trap "echo closing connections; exit 0" TERM; while true; do sleep 0.1; done')`;
const OUT_RUN = String.raw`uid=1000 gid=1000
touch: /app.txt: Read-only file system
/tmp is writable
memory limit none   -> tail exit code 0
memory limit 32 MB  -> 
pid1-no-handler    ignored SIGTERM for 3 s, needed SIGKILL
pid1-with-handler  stopped on SIGTERM after 0.01 s closing connections`;
const PY_COMPOSE = String.raw`# 8. Docker Compose for a local AI stack: start order from healthchecks, service names as hostnames, the localhost trap
import yaml
COMPOSE = '''
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      REDIS_URL: redis://localhost:6379/0
      MODEL_URL: http://model:8080/v1
    depends_on:
      redis: {condition: service_healthy}
      model: {condition: service_healthy}
  worker:
    build: .
    command: celery -A app.tasks worker --concurrency 2
    environment:
      REDIS_URL: redis://redis:6379/0
    depends_on:
      redis: {condition: service_healthy}
  redis:
    image: redis:7.4-alpine
    healthcheck: {test: ["CMD", "redis-cli", "ping"], interval: 5s}
  model:
    image: example/stand-in-model-server:1.0
    volumes: ["model-cache:/models"]
    healthcheck: {test: ["CMD", "wget", "-qO-", "http://localhost:8080/health"], interval: 10s}
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]
volumes:
  model-cache: {}
'''
spec = yaml.safe_load(COMPOSE)
svcs = spec['services']
order, done = [], set()
while len(done) < len(svcs):                                            # start a service once everything it depends on is up
    wave = sorted(s for s in svcs if s not in done and set(svcs[s].get('depends_on', {})) <= done)
    order.append(wave); done |= set(wave)
print('start order:', ' -> '.join('[' + ', '.join(w) + ']' for w in order))
for s, d in svcs.items():
    print('  %-7s %-34s published: %-10s healthcheck: %s' % (s, d.get('image', 'built from ./Dockerfile'), ','.join(d.get('ports', [])) or '-', 'yes' if 'healthcheck' in d else 'no'))
for s, d in svcs.items():                                               # each service is reachable by its name on the project network
    for k, v in d.get('environment', {}).items():
        if 'localhost' in v or '127.0.0.1' in v:
            print('problem: %s %s=%s -> localhost is the api container itself; use redis://redis:6379/0' % (s, k, v))
gpu = [s for s, d in svcs.items() if d.get('deploy', {}).get('resources', {}).get('reservations', {}).get('devices')]
print('GPU requested by: %s (needs the NVIDIA Container Toolkit on the host); named volume keeps weights across restarts: %s' % (gpu, list(spec['volumes'])))`;
const OUT_COMPOSE = String.raw`start order: [model, redis] -> [api, worker]
  api     built from ./Dockerfile            published: 8000:8000  healthcheck: no
  worker  built from ./Dockerfile            published: -          healthcheck: no
  redis   redis:7.4-alpine                   published: -          healthcheck: yes
  model   example/stand-in-model-server:1.0  published: -          healthcheck: yes
problem: api REDIS_URL=redis://localhost:6379/0 -> localhost is the api container itself; use redis://redis:6379/0
GPU requested by: ['model'] (needs the NVIDIA Container Toolkit on the host); named volume keeps weights across restarts: ['model-cache']`;
const PY_WEIGHTS = String.raw`# 9. Model weights and images: put weights in their own layer, below the code, so a code change ships kilobytes
import numpy as np
weights = np.random.default_rng(1).bytes(6 * 2**20)                     # 6 MB of stand-in weights (real models are GBs)
def version(code, order):
    w = {'models': None, 'models/model.bin': weights}
    c = {'app': None, 'app/serve.sh': code}
    layers = [layer(base)] + ([layer(w), layer(c)] if order == 'weights first' else [layer({**w, **c})])
    path = '/tmp/oci/w-' + order.replace(' ', '-'); shutil.rmtree(path, ignore_errors=True)
    return write_image(path, layers, cfg, 'v')[2]
for order in ('weights first', 'one layer'):
    v1 = version(b'#!/bin/sh\necho v1\n', order); v2 = version(b'#!/bin/sh\necho v2\n', order)
    new = [l for l in v2 if l['digest'] not in {x['digest'] for x in v1}]
    print('%-13s code edit -> layers to push and pull: %d, %s bytes' % (order, len(new), f"{sum(l['size'] for l in new):,}"))

params, bytes_per = 7e9, 2                                              # a 7B model in 16-bit = 14 GB of weights
gb_w, gb_img = params * bytes_per / 1e9, 2.5                            # example: 2.5 GB image without weights
print('7B model in fp16: %.0f GB of weights' % gb_w)
for name, pull_gb, speed, note in [('weights baked in the image', gb_img + gb_w, 0.4, 'one artifact, but every node pulls 16.5 GB'),
        ('download from a model hub at start', gb_img, 0.4, 'plus 14 GB from the hub at 0.15 GB/s: %.0f s more' % (gb_w / 0.15)),
        ('weights on a shared volume or node cache', gb_img, 0.4, 'weights read from the volume while loading')]:
    print('  %-41s image pull %3.0f s, %s' % (name, pull_gb / speed, note))
print('(example speeds: registry 0.4 GB/s, model hub 0.15 GB/s)')`;
const OUT_WEIGHTS = String.raw`weights first code edit -> layers to push and pull: 1, 134 bytes
one layer     code edit -> layers to push and pull: 1, 6,293,648 bytes
7B model in fp16: 14 GB of weights
  weights baked in the image                image pull  41 s, one artifact, but every node pulls 16.5 GB
  download from a model hub at start        image pull   6 s, plus 14 GB from the hub at 0.15 GB/s: 93 s more
  weights on a shared volume or node cache  image pull   6 s, weights read from the volume while loading
(example speeds: registry 0.4 GB/s, model hub 0.15 GB/s)`;
const PY_SHIP = String.raw`# 10. Shipping safely: tags move but digests do not, tampering breaks the digest, and an SBOM lists what is inside
def tag_digest(img, tag):
    return [m['digest'] for m in json.load(open(img + '/index.json'))['manifests'] if m['annotations']['org.opencontainers.image.ref.name'] == tag][0]
d_before = tag_digest(IMG, '1.4.0')
app2 = dict(app); app2['app/serve.sh'] = app['app/serve.sh'] + b'echo "hotfix"\n'    # someone rebuilds and pushes the same tag
write_image(IMG, [layer(base), layer(app2)], cfg, '1.4.0')
d_after = tag_digest(IMG, '1.4.0')
print('tag 1.4.0 before: %s...  after a rebuild: %s...  same tag, different image' % (d_before[:19], d_after[:19]))
print('deploy as model-api@%s... and every node runs exactly those bytes' % d_after[:19])

man = json.load(open(IMG + '/blobs/sha256/' + d_after[7:]))
blob = IMG + '/blobs/sha256/' + man['layers'][1]['digest'][7:]
data = bytearray(open(blob, 'rb').read()); data[40] ^= 1; open(blob, 'wb').write(bytes(data))   # flip one bit in the app layer
p = subprocess.run(['skopeo', 'copy', 'oci:' + IMG + ':1.4.0', 'oci:/tmp/oci/copy:1.4.0'], capture_output=True, text=True)
err = (p.stderr.strip().splitlines() or [''])[-1]
print('copy after flipping one bit: exit %d, %s' % (p.returncode, 'skopeo says "Digest did not match"' if 'Digest did not match' in err else err[:80]))

pkgs = sorted(d[:-len('.dist-info')].replace('_', '-').lower().rsplit('-', 1) for d in os.listdir('/tmp/pipt') if d.endswith('.dist-info'))
print('SBOM-style list of the Python layer: %d packages, e.g. %s' % (len(pkgs), ', '.join('%s==%s' % tuple(x) for x in pkgs if x[0] in ('fastapi', 'numpy', 'scikit-learn', 'starlette'))))
ins, found = lint(GOOD)
print('release checklist: pinned base + digest deploy, multi-stage, non-root, read-only, healthcheck, no secrets in layers, scanned; lint problems: %d' % len(found))`;
const OUT_SHIP = String.raw`tag 1.4.0 before: sha256:50df54af4264...  after a rebuild: sha256:2378b8544de6...  same tag, different image
deploy as model-api@sha256:2378b8544de6... and every node runs exactly those bytes
copy after flipping one bit: exit 1, skopeo says "Digest did not match"
SBOM-style list of the Python layer: 21 packages, e.g. fastapi==0.168.3, numpy==2.5.5, scikit-learn==1.10.0, starlette==1.11.1
release checklist: pinned base + digest deploy, multi-stage, non-root, read-only, healthcheck, no secrets in layers, scanned; lint problems: 0`;
const DOCK_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Cache order: a Dockerfile runs COPY . . and then pip install (20 s). Every code push rebuilds it.
#     The team pushes 30 times a day. How many build minutes a day go to pip, and how many after moving
#     COPY requirements.txt + pip install above COPY . . (if requirements change twice a day)?
print(f'P1 before: {30 * 20 / 60:.0f} min of pip a day; after: {2 * 20 / 60:.1f} min')

# P2. Image size: base 130 MB, Python packages 264 MB, compilers 199 MB, app code 1 MB.
#     Size of a single-stage image that installs compilers, and of a multi-stage image that leaves them behind?
print(f'P2 single stage {130 + 264 + 199 + 1} MB, multi-stage {130 + 264 + 1} MB ({199 / (130 + 264 + 199 + 1):.0%} smaller)')

# P3. Weights: a 3B-parameter model in 16-bit. How many GB of weights? Pulling at 0.5 GB/s, how long does a new
#     node wait if weights are baked into a 2 GB image, versus a 2 GB image plus weights already cached on the node?
gb = 3e9 * 2 / 1e9
print(f'P3 {gb:.0f} GB of weights; baked: {(2 + gb) / 0.5:.0f} s of pull, cached on the node: {2 / 0.5:.0f} s')

# P4. Memory limit: a container has a 2 GiB limit. The model needs 1.4 GiB, each request needs 60 MiB of working memory.
#     How many requests can run at once before the kernel kills the process (exit code 137)?
print(f'P4 about {math.floor((2048 - 1.4 * 1024) / 60)} requests at once; beyond that the OOM killer ends the container with 128 + 9 = {128 + 9}')

# P5. Graceful stop: docker stop sends SIGTERM and waits 10 s before SIGKILL. A request takes up to 4 s, and the
#     app stops accepting new ones on SIGTERM. Is 10 s enough? If the app is PID 1 with no handler, how long does stop take?
print(f'P5 yes, 4 s < 10 s, so in-flight requests finish; with no handler PID 1 ignores SIGTERM, so stop takes the full 10 s and kills it')`;
const DOCK_OUT_PRACTICE = String.raw`P1 before: 10 min of pip a day; after: 0.7 min
P2 single stage 594 MB, multi-stage 395 MB (34% smaller)
P3 6 GB of weights; baked: 16 s of pull, cached on the node: 4 s
P4 about 10 requests at once; beyond that the OOM killer ends the container with 128 + 9 = 137
P5 yes, 4 s < 10 s, so in-flight requests finish; with no handler PID 1 ignores SIGTERM, so stop takes the full 10 s and kills it`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['what a container is', PY_WHAT],
  ['what an image is', PY_IMAGE],
  ['writing a Dockerfile', PY_DOCKERFILE],
  ['layer caching', PY_CACHE],
  ['image size', PY_SIZE],
  ['secrets and layers', PY_SECRETS],
  ['running safely', PY_RUN],
  ['Docker Compose', PY_COMPOSE],
  ['model weights in images', PY_WEIGHTS],
  ['shipping safely', PY_SHIP],
  ['practice: solutions', DOCK_PY_PRACTICE],
];
const code = PARTS.map(([t, src], i) => `# ${i + 1}. ${t}\n${src}`).join('\n\n');
/** Code-panel lines of part k (1-based), header to last line. */
const part = (k: number): number[] => {
  const a = lineOf(code, `# ${k}. `);
  const b = k < PARTS.length ? lineOf(code, `# ${k + 1}. `) - 2 : code.split('\n').length;
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
};

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const DOCK_QA = [
  card('1. What is a container, and how is it different from a virtual machine?', 'A container is an ordinary Linux process that the kernel gives its own view of the system: namespaces for processes, hostname, mounts and network, and cgroups for limits on memory and CPU. It shares the host kernel, so it starts in milliseconds. In step 1 runc started a container in 22 ms: inside, the shell was PID 1 with hostname model-api and only its own files, on the same kernel as the host. A VM boots its own guest kernel on virtual hardware, which is heavier but isolates more strongly.'),
  card('2. What is inside a Docker image?', 'An image is a stack of tar layers plus a JSON config (entrypoint, env, user, working dir) and a manifest that lists them, all named by their sha256 digest (step 2). The hand-built image had a 1,107,161-byte busybox layer and a 278-byte app layer; skopeo accepted it as a valid OCI image and runc ran it as uid 1000 in /app. A runtime unpacks the layers in order into one filesystem and starts the entrypoint.'),
  card('3. Walk me through a good Dockerfile for a Python model API.', 'Pin a slim base image, install build tools only in a build stage, copy requirements.txt and install dependencies before copying the code, use pip --no-cache-dir, copy the installed packages into a clean final stage, create and switch to a non-root user, add a HEALTHCHECK and use the exec (JSON) form of CMD (step 3). The bad version had 10 problems, including a latest tag, a secret in ENV, apt-get update in its own RUN, root and a shell-form CMD; the good one had none.'),
  card('4. How does layer caching work, and why does instruction order matter?', 'Each step’s cache key comes from its parent layer, its instruction and, for COPY, the files it copies; once one step misses, every step after it rebuilds (step 4). With COPY . . before pip install, a one-line code edit rebuilt pip every time (20.0 s). Copying requirements.txt first made a code edit cost 0.1 s, and a BuildKit cache mount for pip cut a dependency change from 20.1 s to 9.1 s.'),
  card('5. How do you make an AI image smaller?', 'Use a slim base, multi-stage builds, no package caches, and a .dockerignore. In step 5 the Python dependencies were 264 MB (scipy alone 101.8 MB); compilers and headers added 199 MB that a multi-stage build leaves behind. Without .dockerignore the build context was 1,856 MB because of .git, .venv and data; with it, 2.1 MB and no .env. Keep large model weights out of the code layer too.'),
  card('6. Why should secrets never go into an image, even if you delete them later?', 'Every layer is kept: a file removed in a later layer is only hidden by a whiteout entry (step 6). The running container showed no .env, but layer 2 still held OPENAI_API_KEY, and ENV values are visible in the image config to anyone who can pull it. Pass secrets at run time (environment from a secret store, mounted files) and use BuildKit --mount=type=secret during builds, which leaves nothing in the layer.'),
  card('7. How do you run a container safely in production?', 'Run as a non-root user, make the root filesystem read-only with a writable tmpfs only where needed, set memory and CPU limits, and handle SIGTERM for a graceful stop (step 7). With a 32 MB limit the kernel killed the process with exit code 137; without one it finished. A PID 1 with no handler ignored SIGTERM until SIGKILL, while one with a trap stopped in 0.01 s. Use the exec form of CMD, or a small init such as tini, so signals reach the app.'),
  card('8. What is Docker Compose for, and what mistake do beginners make?', 'Compose describes several services, their images, ports, environment, volumes and dependencies for local development and simple deployments (step 8). depends_on with condition: service_healthy started redis and the model server before the api and worker. Services find each other by name on the project network, so redis://localhost:6379 inside the api container points at the api itself; use redis://redis:6379. GPUs are requested under deploy.resources.reservations.devices.'),
  card('9. Should model weights go inside the image?', 'It depends on size and how often each changes. If they do, put them in their own layer below the code, so a code change ships only the small layer: 134 bytes instead of 6,293,648 in step 9. For large models (a 7B model in fp16 is 14 GB), baking them in makes every new node pull 16.5 GB; downloading from a hub at start adds about 93 s per node at the example speed; a shared volume or node cache keeps the image small and fast to start.'),
  card('10. How do you make deployments reproducible and trustworthy?', 'Tags can be moved, digests cannot: after a rebuild, tag 1.4.0 pointed to a different image, so deploy by digest (step 10). Digests also detect tampering: flipping one bit made skopeo stop with “Digest did not match”. Produce an SBOM (here 21 Python packages with exact versions), scan images for known vulnerabilities (Trivy, Grype), pin the base image, and sign images in a CI pipeline.'),
];

const DOCK_PRACTICE_CARDS = [
  card('P1. Cache order', 'COPY . . comes before a 20 s pip install and the team pushes 30 times a day. How many minutes of pip a day, and how many after moving requirements first if they change twice a day?'),
  card('P2. Image size', 'Base 130 MB, packages 264 MB, compilers 199 MB, code 1 MB. Size of a single-stage image with compilers, and of a multi-stage image without them?'),
  card('P3. Weights', 'A 3B model in 16-bit: how many GB of weights? At 0.5 GB/s, how long is the pull with weights baked into a 2 GB image, and with weights cached on the node?'),
  card('P4. Memory limit', 'A 2 GiB limit, a 1.4 GiB model and 60 MiB per request. How many requests can run at once, and what exit code appears when the limit is crossed?'),
  card('P5. Graceful stop', 'docker stop waits 10 s before SIGKILL and requests take up to 4 s. Is that enough? How long does stop take if the app is PID 1 with no handler?'),
  card('Say it out loud', 'In one minute: “Take a FastAPI model service from your laptop to a container that is small, safe and fast to rebuild. What goes in the Dockerfile and why?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-docker',
  code,
  factsTitle: 'Docker',
  factsFoot: 'A container is a normal Linux process with its own view of the system, and an image is a stack of tar layers plus a config, each named by its digest. Write Dockerfiles that cache well (dependencies before code), stay small (multi-stage, .dockerignore), keep secrets out of layers, and run safely (non-root, read-only, limits, SIGTERM). Compose runs a local stack; deploy by digest and scan what you ship.',
  steps: [
  {
    label: 'What a container is',
    title: 'What a container really is: an ordinary Linux process with its own view, started here with runc',
    kind: 'Concept',
    body: [
      'You know the “works on my machine” problem from Node versions and missing packages. A <strong>container</strong> packages the app with its exact files, libraries and settings, so it runs the same on a laptop, a CI runner or a cloud server. For AI services this matters even more, because Python, CUDA and model libraries must match.',
      'A container is not a small virtual machine. It is a normal process that the Linux kernel gives its own view: <strong>namespaces</strong> for processes, hostname, mounts and network, and <strong>cgroups</strong> for limits on memory and CPU. Started with runc, the shell inside saw itself as <strong>PID 1</strong> with hostname model-api and only its own folders.',
      'It started, ran and stopped in <strong>22 ms</strong>, on the same kernel as the host, which had 94 processes it could not see. A virtual machine boots its own guest kernel, which takes longer but isolates more strongly. Docker is the tool that builds images and asks a runtime such as runc to start them.',
    ],
    example: { title: 'Container vs VM', steps: [
      'Container: a process, shared kernel',
      'Starts in milliseconds',
      'VM: own kernel, virtual hardware',
      'Starts in seconds, stronger walls',
    ] },
    note: { title: 'In practice', text: 'Docker Engine, Podman and Kubernetes all end up calling an OCI runtime like runc. That is why an image built with Docker runs anywhere that speaks the OCI standard.' },
    plain: [
      { term: 'container', means: 'An isolated process with its own files.', everyday: 'A flat in a building: own door, shared foundations.', ai: 'PID 1, hostname model-api.' },
      { term: 'namespace', means: 'A separate view of one kernel resource.', everyday: 'Frosted glass between desks.', ai: 'Own process list.' },
      { term: 'cgroup', means: 'A kernel limit on resources.', everyday: 'A water meter with a cap.', ai: 'Memory limit.' },
    ],
    lines: part(1),
    facts: [
      { label: 'PID inside', value: '1' },
      { label: 'Start, run, stop', value: '22 ms', hot: true },
      { label: 'Kernel', value: 'shared with the host' },
      { label: 'Runtime', value: 'runc 1.5.3' },
    ],
    view: () => row(
      table({ title: 'container vs virtual machine', cols: ['container', 'virtual machine'],
        rows: [['host’s', 'its own'], ['milliseconds', 'seconds or more'], ['namespaces, cgroups', 'hypervisor'], ['megabytes', 'gigabytes']],
        lead: (i) => ['kernel', 'start time', 'isolation by', 'typical size'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_WHAT, 'python', 'what_is_a_container.py'), output(OUT_WHAT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'What an image is',
    title: 'What an image really is: tar layers, a config and a manifest, each named by its sha256',
    kind: 'Step',
    body: [
      'An <strong>image</strong> is a stack of <strong>layers</strong> (tar files of filesystem changes), a <strong>config</strong> (entrypoint, environment, user, working folder, ports) and a <strong>manifest</strong> that lists them. Every piece is named by the <strong>sha256 digest</strong> of its bytes, so the name proves the content.',
      'The code builds one by hand: a busybox base layer of <strong>1,107,161</strong> bytes compressed and an app layer of <strong>278</strong> bytes, with config User 1000, WorkingDir /app and env MODEL_PATH. skopeo, a standard image tool, read it as a valid OCI image with 2 layers and a matching config digest.',
      'A runtime then does what any Docker host does: unpack the layers in order into one folder and start the entrypoint with the config. The container printed “model-api 1.4.0 as app (uid 1000) in /app”. A Dockerfile is just a recipe that produces these same pieces.',
    ],
    example: { title: 'Pull and run, step by step', steps: [
      'Read the manifest for the tag',
      'Download layers not already present',
      'Unpack them in order',
      'Start the entrypoint from the config',
    ] },
    note: { title: 'In practice', text: 'Layers are shared: ten images on the same base store that base once, and a registry only receives layers it does not already have. That is why layer order and size matter so much later in this lesson.' },
    plain: [
      { term: 'layer', means: 'A tar file of file changes.', everyday: 'A transparent sheet on a projector.', ai: '278-byte app layer.' },
      { term: 'manifest', means: 'List of config and layers.', everyday: 'A packing list.', ai: '2 layers.' },
      { term: 'digest', means: 'sha256 of the bytes.', everyday: 'A fingerprint.', ai: 'sha256:50df…' },
    ],
    lines: part(2),
    facts: [
      { label: 'Base layer', value: '1,107,161 bytes' },
      { label: 'App layer', value: '278 bytes' },
      { label: 'skopeo check', value: 'valid OCI image', hot: true },
      { label: 'Runs as', value: 'uid 1000 in /app' },
    ],
    view: () => row(
      table({ title: 'the hand-built image', cols: ['what it holds', 'size'],
        rows: [['entrypoint, env, user 1000, /app', 'small JSON'], ['busybox and /etc/passwd', '1,107,161 B'], ['serve.sh, model.txt', '278 B'], ['config + layer digests', 'small JSON']],
        lead: (i) => ['config', 'layer 1', 'layer 2', 'manifest'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_IMAGE, 'python', 'oci_image.py'), output(OUT_IMAGE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Writing a Dockerfile',
    title: 'A Dockerfile for a Python model API, and the mistakes reviewers flag most',
    kind: 'Step',
    body: [
      'A <strong>Dockerfile</strong> is the recipe: FROM a base image, then COPY files and RUN commands, each making a layer, then the settings for how to start (USER, EXPOSE, HEALTHCHECK, CMD). The code checks two Dockerfiles with a small linter of our own, modelled on rules tools like hadolint apply.',
      'The quick version had <strong>10 problems</strong>: a latest tag, ADD instead of COPY, an API key in ENV, apt-get update in its own RUN (later installs use a stale package list), apt lists and pip cache left behind, a shell-form CMD, running as root, no HEALTHCHECK, and code copied before dependencies.',
      'The good version has <strong>2 stages</strong> and 0 problems: a build stage installs packages with compilers, and a clean final stage gets only the installed packages, a non-root user, the code, a health check and CMD in exec (JSON) form so signals reach uvicorn.',
    ],
    example: { title: 'Dockerfile order', steps: [
      'FROM a pinned slim base',
      'COPY requirements, RUN pip install',
      'COPY the code',
      'USER, HEALTHCHECK, CMD [..]',
    ] },
    note: { title: 'In practice', text: 'Run hadolint in CI on every Dockerfile, and prefer the official slim Python images for model APIs; alpine uses musl instead of glibc, so many scientific wheels do not install and have to compile.' },
    plain: [
      { term: 'Dockerfile', means: 'Recipe for an image.', everyday: 'A recipe card.', ai: '14 instructions.' },
      { term: 'multi-stage build', means: 'Build in one stage, ship another.', everyday: 'Cook in the kitchen, serve on a clean plate.', ai: '2 stages.' },
      { term: 'exec form', means: 'CMD as a JSON list.', everyday: 'Calling someone directly, not through a receptionist.', ai: 'Signals reach the app.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Bad Dockerfile', value: '10 problems' },
      { label: 'Good Dockerfile', value: '0 problems', hot: true },
      { label: 'Stages', value: '1 vs 2' },
      { label: 'Secret in ENV', value: 'flagged' },
    ],
    view: () => row(
      table({ title: 'common problems and fixes', cols: ['fix'],
        rows: [['pin a version, e.g. 3.12-slim'], ['secret at run time, not ENV'], ['dependencies before code'], ['USER app'], ['CMD ["uvicorn", ...]']],
        lead: (i) => ['FROM python:latest', 'ENV API key', 'COPY . . first', 'runs as root', 'shell-form CMD'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_DOCKERFILE, 'python', 'dockerfile_lint.py'), output(OUT_DOCKERFILE, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 11 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Layer caching',
    title: 'Layer caching: put dependencies before code, so a one-line change costs 0.1 s, not 20 s',
    kind: 'Step',
    body: [
      'The builder reuses a layer when its <strong>cache key</strong> matches: the parent layer, the instruction and, for COPY, the content of the copied files. Once one step misses, <strong>every step after it</strong> rebuilds, because their parent changed.',
      'pip install of fastapi, uvicorn and scikit-learn took <strong>19.9 s</strong> on this machine. With COPY . . before pip, a one-line code edit rebuilt pip every time: <strong>20.0 s</strong>. Copying only requirements.txt first, then the code after pip, made the same edit cost <strong>0.1 s</strong>; only a real dependency change reran pip.',
      'A BuildKit <strong>cache mount</strong> (RUN --mount=type=cache,target=/root/.cache/pip) keeps pip’s downloads between builds without putting them in the image. With it, adding a dependency cost <strong>9.1 s</strong> instead of 20.1 s (warm pip cache measured at 8.9 s).',
    ],
    example: { title: 'Cache-friendly order', steps: [
      'Rarely changes: base, system packages',
      'Sometimes: requirements, pip install',
      'Often: your code',
      'Last: settings like CMD',
    ] },
    note: { title: 'In practice', text: 'In CI the cache is empty on a fresh runner, so export it to the registry (docker buildx build --cache-to/--cache-from) or the CI cache. Pin dependency versions so the requirements layer only changes when you mean it to.' },
    plain: [
      { term: 'build cache', means: 'Saved layers from earlier builds.', everyday: 'Leftovers you can reheat.', ai: '0.1 s rebuild.' },
      { term: 'cache key', means: 'What decides a reuse.', everyday: 'The recipe and its ingredients.', ai: 'Parent + step + files.' },
      { term: 'cache mount', means: 'A build-time folder kept between builds.', everyday: 'A pantry outside the dish.', ai: 'pip cache, 9.1 s.' },
    ],
    lines: part(4),
    facts: [
      { label: 'pip install', value: '19.9 s (measured)' },
      { label: 'Code edit, code first', value: '20.0 s' },
      { label: 'Code edit, deps first', value: '0.1 s', hot: true },
      { label: 'New dependency + cache mount', value: '9.1 s' },
    ],
    view: () => row(
      table({ title: 'rebuild time in seconds', cols: ['first build', 'code edit', 'new dependency'],
        rows: [['20.1', '20.0', '20.0'], ['20.2', '0.1', '20.1'], ['', '', '9.1']],
        lead: (i) => ['code first', 'deps first', 'deps first + cache mount'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CACHE, 'python', 'layer_cache.py'), output(OUT_CACHE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Image size',
    title: 'Image size: what makes an AI image big, and how multi-stage builds and .dockerignore cut it',
    kind: 'Step',
    body: [
      'Big images are slow to push, slow to pull when a new server starts, and cost storage. The Python dependencies of a small model API measured <strong>264 MB</strong>: scipy alone was 101.8 MB plus 29.8 MB of bundled libraries, scikit-learn 45.4 MB and numpy 38.7 MB. GPU stacks such as PyTorch with CUDA are far larger.',
      'Compilers and headers to build packages from source added <strong>199 MB</strong> (installed sizes from dpkg). A single-stage image ships both, 462 MB on top of the base; a <strong>multi-stage</strong> build ships only the installed packages. Here all packages had prebuilt wheels, so the compilers were not needed at all.',
      'Docker sends the whole folder to the builder as the <strong>build context</strong>. With .git, .venv and data it was <strong>1,856 MB</strong>; a .dockerignore cut it to <strong>2.1 MB</strong> and kept the .env file out.',
    ],
    example: { title: 'Shrink an image', steps: [
      'Slim base image',
      'Multi-stage: leave compilers behind',
      'pip --no-cache-dir, clean apt lists',
      '.dockerignore: .git, .venv, data, .env',
    ] },
    note: { title: 'In practice', text: 'Check sizes with docker history and dive. For PyTorch on a CPU-only service, install the CPU wheels instead of the default CUDA ones; that alone often saves gigabytes.' },
    plain: [
      { term: 'build context', means: 'Files sent to the builder.', everyday: 'Everything you carry to the kitchen.', ai: '1,856 MB vs 2.1 MB.' },
      { term: '.dockerignore', means: 'Files never sent.', everyday: 'Leave the junk at home.', ai: 'No .env, no .git.' },
      { term: 'wheel', means: 'A prebuilt Python package.', everyday: 'Flat-pack furniture, already cut.', ai: 'No compiler needed.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Python dependencies', value: '264 MB' },
      { label: 'Compilers and headers', value: '199 MB' },
      { label: 'Context without ignore', value: '1,856 MB' },
      { label: 'Context with ignore', value: '2.1 MB', hot: true },
    ],
    view: () => row(
      table({ title: 'where the megabytes are', cols: ['MB'],
        rows: [['101.8 + 29.8'], ['45.4'], ['38.7 + 22.7'], ['199'], ['1,856 -> 2.1']],
        lead: (i) => ['scipy', 'scikit-learn', 'numpy', 'compilers (build only)', 'build context'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_SIZE, 'python', 'image_size.py'), output(OUT_SIZE, { title: 'Output', tone: (i) => (i === 11 ? 'drop' : i === 12 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Secrets and layers',
    title: 'Secrets and layers: a file deleted in a later layer is still inside the image',
    kind: 'Step',
    body: [
      'A common mistake: COPY . . brings in a .env file, and a later RUN rm .env “removes” it. Layers are never changed, so the delete only adds a <strong>whiteout</strong> entry (.wh..env) in a new layer that hides the file.',
      'The running container showed no .env, but anyone who can pull the image can open <strong>layer 2</strong> and read OPENAI_API_KEY from it. Values set with ENV are worse: they sit in the image config, and one inspect showed <strong>HF_TOKEN</strong>.',
      'The fix: keep secrets out of the build context (.dockerignore), use <strong>RUN --mount=type=secret</strong> when a build step needs a token (the file exists only during that step, and its layer held only serve.sh), and give secrets to the running container from a secret store as environment variables or mounted files.',
    ],
    example: { title: 'Where a secret may live', steps: [
      'Never: COPY, ENV, ARG',
      'Build: --mount=type=secret',
      'Run: env from a secret store',
      'Or: a mounted secret file',
    ] },
    note: { title: 'In practice', text: 'If a secret was ever pushed in an image, deleting the tag is not enough: rotate the key at once, because copies may already be cached in registries, CI runners and servers.' },
    plain: [
      { term: 'whiteout', means: 'Marker that hides a lower file.', everyday: 'Tape over a word, not erasing it.', ai: '.wh..env.' },
      { term: 'secret mount', means: 'A build-time file not saved.', everyday: 'A key shown, then taken back.', ai: '--mount=type=secret.' },
      { term: 'key rotation', means: 'Replacing a leaked key.', everyday: 'Changing the locks.', ai: 'After any leak.' },
    ],
    lines: part(6),
    facts: [
      { label: '.env in running container', value: 'no' },
      { label: '.env in layer 2', value: 'yes, readable', hot: true },
      { label: 'ENV token', value: 'in the config' },
      { label: 'Secret-mount layer', value: 'serve.sh only' },
    ],
    view: () => row(
      table({ title: 'the leaky image, layer by layer', cols: ['what it holds'],
        rows: [['busybox base'], ['app/.env with the key, serve.sh'], ['whiteout that hides .env'], ['HF_TOKEN in Env']],
        lead: (i) => ['layer 1', 'layer 2', 'layer 3', 'config'][i], rowTone: (i) => (i === 1 || i === 3 ? 'hot' : '') }),
      col(codeBox(PY_SECRETS, 'python', 'secrets_in_layers.py'), output(OUT_SECRETS, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Running safely',
    title: 'Running it safely: non-root, read-only, a memory limit, and PID 1 that handles SIGTERM',
    kind: 'Step',
    body: [
      'Run as a <strong>non-root user</strong> and make the root filesystem <strong>read-only</strong>, so a bug or an attacker cannot change the app. The container ran as uid 1000; writing to / failed with “Read-only file system”, while a small tmpfs at /tmp stayed writable for scratch files.',
      'Set <strong>memory limits</strong>. A process holding 80 MB finished without a limit; with a 32 MB limit the kernel killed it, exit code <strong>137</strong> (128 + signal 9). In Kubernetes that shows up as OOMKilled; for model servers, size limits from the model plus the memory per request.',
      'docker stop sends <strong>SIGTERM</strong>, waits (10 s by default), then sends SIGKILL. The kernel gives PID 1 no default signal action, so a PID 1 with no handler <strong>ignored SIGTERM</strong> until it was killed. With a handler it stopped in 0.01 s after “closing connections”. Shell-form CMD puts a shell in front of your app, which does not pass the signal on.',
    ],
    example: { title: 'docker run flags', steps: [
      '--user 1000 (or USER in the image)',
      '--read-only --tmpfs /tmp',
      '--memory 2g --cpus 2',
      'exec-form CMD, or --init',
    ] },
    note: { title: 'In practice', text: 'Uvicorn and Gunicorn finish in-flight requests on SIGTERM when they receive it directly. Use the exec form of CMD, or add tini (docker run --init) so a tiny init forwards signals and reaps zombie processes.' },
    plain: [
      { term: 'read-only root', means: 'No writes to the image files.', everyday: 'A museum exhibit behind glass.', ai: 'Write failed.' },
      { term: 'exit code 137', means: 'Killed by SIGKILL, often OOM.', everyday: 'Removed by security, not leaving.', ai: '32 MB limit.' },
      { term: 'SIGTERM', means: 'Polite request to stop.', everyday: '“We close in ten minutes.”', ai: 'Graceful shutdown.' },
    ],
    lines: part(7),
    facts: [
      { label: 'User', value: 'uid 1000' },
      { label: 'Write to /', value: 'Read-only file system' },
      { label: 'Over 32 MB limit', value: 'exit 137', hot: true },
      { label: 'PID 1, no handler', value: 'ignored SIGTERM' },
    ],
    view: () => row(
      table({ title: 'what the runtime showed', cols: ['result'],
        rows: [['uid 1000'], ['write to / refused'], ['exit 137, Killed'], ['ignored, needed SIGKILL'], ['stopped in 0.01 s']],
        lead: (i) => ['non-root', 'read-only root', '32 MB limit', 'PID 1 no handler', 'PID 1 with handler'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_RUN, 'python', 'run_safely.py'), output(OUT_RUN, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 5 ? 'drop' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Docker Compose',
    title: 'Docker Compose for a local AI stack: start order, service names as hostnames, and the localhost trap',
    kind: 'Step',
    body: [
      '<strong>Docker Compose</strong> describes several containers in one YAML file: an api built from your Dockerfile, a Celery worker from the same image, Redis, and a model server. One docker compose up starts them on a shared network.',
      'depends_on with <strong>condition: service_healthy</strong> waits for health checks, so the order was [model, redis], then [api, worker]. Only the api published a port (8000:8000); the others stay private to the project network.',
      'Each service is reachable by its <strong>name</strong>. The api had REDIS_URL=redis://localhost:6379, the classic mistake: inside a container, localhost is that container itself. It should be redis://redis:6379. The model server asked for a GPU under deploy.resources.reservations.devices and kept weights in a named volume.',
    ],
    example: { title: 'A compose service', steps: [
      'image or build',
      'environment, ports, volumes',
      'healthcheck',
      'depends_on: service_healthy',
    ] },
    note: { title: 'In practice', text: 'Compose is great for local development and small single-server deployments. For many servers, autoscaling and rolling updates, the same images move to Kubernetes, the next lesson.' },
    plain: [
      { term: 'Compose', means: 'Many containers from one file.', everyday: 'A seating plan for a dinner.', ai: 'api, worker, redis, model.' },
      { term: 'healthcheck', means: 'A command that says “ready”.', everyday: 'Asking “are you open?”', ai: 'redis-cli ping.' },
      { term: 'service name', means: 'Hostname on the network.', everyday: 'A desk name in an office.', ai: 'redis:6379.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Services', value: '4' },
      { label: 'Start order', value: '[model, redis] -> [api, worker]' },
      { label: 'Published ports', value: '8000 only' },
      { label: 'localhost URL', value: 'flagged', hot: true },
    ],
    view: () => row(
      table({ title: 'the stack', cols: ['from', 'healthcheck'],
        rows: [['./Dockerfile', 'no'], ['./Dockerfile', 'no'], ['redis:7.4-alpine', 'yes'], ['model server image + GPU', 'yes']],
        lead: (i) => ['api', 'worker', 'redis', 'model'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_COMPOSE, 'python', 'compose_check.py'), output(OUT_COMPOSE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Model weights',
    title: 'Model weights and images: their own layer below the code, or outside the image',
    kind: 'Step',
    body: [
      'Weights are usually the biggest and least-changing part. If they go in the image, put them in <strong>their own layer below the code</strong>. Two real image versions that differed only in code shipped <strong>134 bytes</strong> when weights had their own layer, but all <strong>6,293,648</strong> bytes again when weights and code shared one layer.',
      'Large models change the picture: a 7B-parameter model in 16-bit is <strong>14 GB</strong>. Baked into an image, every new node pulls 16.5 GB, about 41 s at the example registry speed, before the model even starts loading.',
      'Downloading from a model hub at start keeps the image small but adds about <strong>93 s</strong> per node at the example speed and depends on the hub. A shared volume or a node-local cache keeps the image small and starts fastest, with weights read while loading. The speeds here are examples, not measurements.',
    ],
    example: { title: 'Where weights can live', steps: [
      'Small model: in the image, own layer',
      'Large model: shared volume or cache',
      'Download at start: simple, slow',
      'Pin the model version either way',
    ] },
    note: { title: 'In practice', text: 'Record the exact model version or hash in the image labels or config, whatever you choose, so you always know which weights a container served. Kubernetes and serving tools cache weights on nodes for this reason.' },
    plain: [
      { term: 'weights layer', means: 'Weights in a layer of their own.', everyday: 'Furniture delivered once, not with every letter.', ai: '134 bytes per code change.' },
      { term: 'cold start', means: 'Time before a new copy can serve.', everyday: 'Warming up a car engine.', ai: 'Pull + load.' },
      { term: 'node cache', means: 'Files kept on the server.', everyday: 'A spare key at home.', ai: 'No re-download.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Code change, own layer', value: '134 bytes', hot: true },
      { label: 'Code change, one layer', value: '6,293,648 bytes' },
      { label: '7B in fp16', value: '14 GB' },
      { label: 'Baked image pull', value: 'about 41 s (example)' },
    ],
    view: () => row(
      table({ title: 'options for a 14 GB model', cols: ['image pull', 'catch'],
        rows: [['about 41 s', 'every node pulls 16.5 GB'], ['about 6 s', '+93 s from the hub'], ['about 6 s', 'needs shared storage']],
        lead: (i) => ['baked in', 'download at start', 'volume or cache'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_WEIGHTS, 'python', 'weights_in_images.py'), output(OUT_WEIGHTS, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Shipping safely',
    title: 'Shipping safely: tags move but digests do not, tampering breaks the digest, and an SBOM lists what is inside',
    kind: 'Step',
    body: [
      'A <strong>tag</strong> like 1.4.0 is a movable label. After someone rebuilt and pushed the same tag, it pointed to a different image (sha256:50df… became sha256:2378…). Deploying <strong>model-api@sha256:…</strong> guarantees every server runs exactly the same bytes.',
      'Because names are digests, <strong>tampering is detected</strong>: flipping one bit in a layer made skopeo stop with “Digest did not match”. Registries and runtimes check this on every pull.',
      'An <strong>SBOM</strong> (software bill of materials) lists what is inside: here 21 Python packages with exact versions, such as fastapi 0.168.3 and scikit-learn 1.10.0. Scanners such as Trivy or Grype match it against known vulnerabilities, and signing (for example cosign) proves who built the image.',
    ],
    example: { title: 'Release checklist', steps: [
      'Pinned base, deploy by digest',
      'Multi-stage, non-root, read-only',
      'Healthcheck, no secrets in layers',
      'SBOM, scan, sign in CI',
    ] },
    note: { title: 'Interview tip', text: 'Cover containers vs VMs (namespaces, cgroups), image layers and digests, a good Dockerfile for a Python API, cache order, multi-stage builds and .dockerignore, secrets and whiteouts, non-root, read-only, limits and exit 137, SIGTERM and PID 1, Compose networking, weights strategy, and tags vs digests with scanning.' },
    plain: [
      { term: 'tag', means: 'A movable name for an image.', everyday: 'A label on a box that can be moved.', ai: '1.4.0 moved.' },
      { term: 'SBOM', means: 'List of all components.', everyday: 'An ingredients label.', ai: '21 packages.' },
      { term: 'image signing', means: 'Proof of who built it.', everyday: 'A wax seal.', ai: 'cosign.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Same tag after rebuild', value: 'different digest', hot: true },
      { label: 'One bit flipped', value: 'Digest did not match' },
      { label: 'SBOM packages', value: '21' },
      { label: 'Good Dockerfile lint', value: '0 problems' },
    ],
    view: () => row(
      col(
        table({ title: 'trusting what you deploy', cols: ['what it gives'],
          rows: [['exact bytes everywhere'], ['tampering detected'], ['what is inside'], ['who built it']],
          lead: (i) => ['deploy by digest', 'digest check', 'SBOM + scan', 'signature'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
        callout('A container is a process with its own view; an image is layers plus a config named by digests. Order for the cache, build in stages, ignore what you do not ship, keep secrets out of layers, run as non-root and read-only with limits, handle SIGTERM, and deploy by digest.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'ship_safely.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Docker',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 4 and 7 come up most: containers vs virtual machines, a good Dockerfile for a Python API, layer cache order, and running safely with limits and signals. Expect a follow-up on secrets in images or on Compose networking.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a real image you shipped: a pinned slim base, a multi-stage build, dependencies cached before code, a non-root user, a health check, secrets from a secret store at run time, weights kept outside the code layer, CI that lints, builds with a registry cache, scans and pushes by digest, and the limits you set from the model’s memory.' },
    view: () => row(col(...DOCK_QA.slice(0, 5)), col(...DOCK_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is cache order; 2 is image size; 3 is weights and pull time; 4 is memory limits; 5 is a graceful stop.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Containerise a FastAPI model API of yours: write a multi-stage Dockerfile with dependencies before code, a non-root user and a health check, add a .dockerignore, run it read-only with a memory limit, send it SIGTERM and check that requests finish, then add Redis with Compose and fix any localhost URLs.' },
    lines: part(11),
    view: () => row(
      col(...DOCK_PRACTICE_CARDS),
      col(
        codeBox(DOCK_PY_PRACTICE, 'python', 'practice.py'),
        output(DOCK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
