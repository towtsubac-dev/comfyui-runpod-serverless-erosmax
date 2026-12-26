"""Repack only the PRISM startup scripts and omit the standalone stock video layer."""
import gzip
import hashlib
import io
import json
import os
import tarfile
from urllib.parse import urljoin, urlsplit


REPO = "towtsubac-dev/comfyui-runpod-serverless-erosmax"
URL = f"https://ghcr.io/v2/{REPO}/"
SOURCE = "sha256:0270118ba1b013b5577a4377a353100434892f9440f0872c2dc2f6ba40379058"
OLD_LAYER = "sha256:88fae78b01e3d1777ff88f789e50fb2f04d21aca813431614524e99ed5d36b6f"
RUNTIME = "sha256:352b80072f262a5f62bf5e38ae57a342846ff37075b096222aa8fe5c11a687ef"
OLD = 'minimax_h3_video_vae_int8_convrot.safetensors'
NEW = 'minimax_h3_crispvae_enc_int8_convrot.safetensors'


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def repack(data):
    assert digest(data) == RUNTIME
    buf = io.BytesIO()
    patched = set()
    with tarfile.open(fileobj=io.BytesIO(data)) as src, tarfile.open(fileobj=buf, mode='w') as dst:
        for item in src:
            if item.isdir():
                dst.addfile(item)
                continue
            assert item.isfile()
            content = src.extractfile(item).read()
            if item.name in ('workspace/download_models.py', 'workspace/handler.py'):
                code = content.decode()
                assert code.count(OLD) == 1
                if item.name.endswith('/download_models.py'):
                    start = code.index('# Official INT8 ConvRot video VAE.')
                    end = code.index('# Official H3 audio VAE.', start)
                    code = code[:start] + f"""# CrispVAE is bundled and validated offline.
video_path = os.path.join(COMFYUI_MODELS, 'vae', '{NEW}')
if os.path.getsize(video_path) != 2393202806:
    raise ValueError("Invalid PRISM CrispVAE size")

""" + code[end:]
                else:
                    # The pinned prism_crisp.py entrypoint routes base.VIDEO_VAE
                    # to MiniMaxH3CrispVAELoader when submitting each workflow.
                    code = code.replace(OLD, NEW)
                assert OLD not in code and NEW in code
                compile(code, item.name, 'exec')
                patched.add(item.name)
                content = code.encode()
                item.size = len(content)
            dst.addfile(item, io.BytesIO(content))
    assert len(patched) == 2
    return buf.getvalue()


def main():
    import requests
    auth = requests.get("https://ghcr.io/token", params={
        "service": "ghcr.io", "scope": f"repository:{REPO}:pull,push"
    }, auth=(os.environ['GITHUB_ACTOR'], os.environ['GH_TOKEN']), timeout=30)
    auth.raise_for_status()
    headers = {"Authorization": "Bearer " + auth.json()["token"],
               "Accept": "application/vnd.oci.image.manifest.v1+json"}

    def fetch(kind, sha):
        r = requests.get(URL + kind + '/' + sha, headers=headers, timeout=30)
        r.raise_for_status()
        assert digest(r.content) == sha
        return r.content

    def upload(blob):
        sha = digest(blob)
        r = requests.post(URL + 'blobs/uploads/', headers=headers, timeout=30)
        r.raise_for_status()
        location = urljoin(URL, r.headers['Location'])
        assert urlsplit(location).netloc == 'ghcr.io' and location.startswith(URL)
        r = requests.put(location, params={'digest': sha}, data=blob, timeout=30,
                         headers={**headers, 'Content-Type': 'application/octet-stream'})
        r.raise_for_status()
        assert fetch('blobs', sha) == blob
        return dict(digest=sha, size=len(blob))

    manifest = json.loads(fetch('manifests', SOURCE))
    config = json.loads(fetch('blobs', manifest['config']['digest']))
    assert config['config']['Entrypoint'] == ['python', '-u', '/workspace/prism_crisp.py']
    layers = manifest['layers']
    ids = config['rootfs']['diff_ids']
    history = config['history']
    indices = [i for i, x in enumerate(history) if not x.get('empty_layer')]
    assert len(ids) == len(layers) == len(indices) == 33
    original_size = sum(x['size'] for x in layers)
    assert layers[20]['digest'] == OLD_LAYER and OLD in history[indices[20]]['created_by']
    assert layers[27]['digest'] == RUNTIME
    assert NEW in history[indices[30]]['created_by']
    assert 'audio_vae_fp32' in history[indices[19]]['created_by']
    raw = repack(fetch('blobs', RUNTIME))
    layers[27].update(upload(gzip.compress(raw, mtime=0)))
    ids[27] = digest(raw)
    history[indices[27]]['created_by'] = 'PRISM runtime with offline CrispVAE validation'
    del layers[20], ids[20], history[indices[20]]
    assert len(layers) == len(ids) == sum(not h.get('empty_layer') for h in history)
    assert OLD_LAYER not in [x['digest'] for x in layers]
    manifest['config'].update(upload(json.dumps(config, separators=(',', ':')).encode()))
    body = json.dumps(manifest, separators=(',', ':')).encode()
    tag = 'prism-crisp-only-' + os.environ['GITHUB_SHA']
    r = requests.put(URL + 'manifests/' + tag, data=body, timeout=30,
                     headers={**headers, 'Content-Type': manifest['mediaType']})
    r.raise_for_status()
    assert fetch('manifests', digest(body)) == body
    size = sum(x['size'] for x in layers)
    print('PUBLISHED', digest(body), 'bytes', size, 'saved', original_size - size)


if __name__ == '__main__':
    main()
