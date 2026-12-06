# Kaggle GPU run: fill the dense-embedding cache

Why: on the dev laptop bge-base sustains ~1-2 chunks/s (CPU throttles after ~1 min), i.e.
~27 h for the `paragraph` variant alone. A Kaggle T4 embeds all three variants
(~254k chunks) in well under an hour of GPU quota. Only the CACHE is built there
(`index.py --embed-only`); indexing into Qdrant, search and tests stay local.

Safety by design: the cache key is sha256(dense model | sparse model | exact text), computed
by the same code on both machines. If anything differs (config, header text, model), the
keys don't match and the local `--require-cache` run fails loudly instead of re-embedding.

---------------------------------------------------------------------------------------------

## 1. Local: build the two upload zips (PowerShell, project root)

```powershell
# Code: src + configs + pyproject ONLY. Never .env (GROQ_API_KEY), data/, models/, qdrant_data/.
Compress-Archive -Force -Path src, configs, pyproject.toml -DestinationPath $env:TEMP\lexsc_code.zip
# Chunks: all three variants, both years (~565 MB raw, much smaller zipped)
Compress-Archive -Force -Path data\processed\chunks -DestinationPath $env:TEMP\lexsc_chunks.zip
Get-Item $env:TEMP\lexsc_code.zip, $env:TEMP\lexsc_chunks.zip | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}}
```

## 2. Kaggle: one-time account + dataset

1. Phone-verify the account (Settings) - required for GPU and internet.
2. Datasets -> New Dataset -> upload BOTH zips -> title `lexsc-inputs` -> **Private** -> Create.
   (Kaggle unpacks zips; the notebook finds the files wherever they land.)
3. Code -> New Notebook -> Add Input -> your `lexsc-inputs`.
   Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.

## 3. Notebook cells

### Cell 1 - locate inputs, copy code to a writable place
```python
import glob, os, shutil

def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"not found under /kaggle/input: {pattern}"
    return hits[0]

code_root = os.path.dirname(find("pyproject.toml"))
chunks_dir = os.path.dirname(os.path.dirname(find("paragraph/year=2022.jsonl")))
shutil.copytree(code_root, "/tmp/LexSC", dirs_exist_ok=True)  # /kaggle/input is read-only
print("code  :", code_root)
print("chunks:", chunks_dir, sorted(os.listdir(chunks_dir)))
```
Expect `chunks: ... ['fixed', 'paragraph', 'paragraph-noheader']`.

### Cell 2 - dependencies (GPU build of fastembed; same versions as local)
```python
!pip uninstall -y -q fastembed onnxruntime
!pip install -q "fastembed-gpu==0.9.1" "qdrant-client==1.20.0" pydantic-settings python-dotenv pyyaml tiktoken
```
If pip says `fastembed-gpu==0.9.1` does not exist, drop the pin and note the version it
installed (vectors from a different fastembed version are fine if the parity check in step 5
passes).

### Cell 3 - configuration via env vars (no file edits), GPU check, speed check
```python
os.environ.update({
    "LEXSC_ROOT": "/tmp/LexSC",                       # where configs/settings.yaml lives
    "PYTHONPATH": "/tmp/LexSC/src",                   # import lexsc without installing it
    "LEXSC_DATA__CHUNKS_DIR": chunks_dir,
    "LEXSC_DATA__EMBEDDINGS_DIR": "/kaggle/working/embeddings",  # /kaggle/working = output
    "LEXSC_EMBEDDING__CACHE_DIR": "/tmp/models",      # keep the 0.4 GB model OUT of the output
    "LEXSC_EMBEDDING__CUDA": "true",
    "LEXSC_EMBEDDING__BATCH_SIZE": "64",              # GPU likes bigger batches than the CPU
})
import onnxruntime as ort
print(ort.__version__, ort.get_available_providers())
!python -m lexsc.retrieval.embed --n 256 --log-level WARNING
```
Expect `CUDAExecutionProvider` in the provider list, `cuda=True`, and a dense rate in the
hundreds per second. If the rate is single digits, CUDA is not being used: stop and paste the
output (do not burn quota on a CPU run).

### Cell 4 - embed every variant (cache only, no Qdrant)
```python
for variant in ["paragraph", "paragraph-noheader", "fixed"]:
    !python -m lexsc.ingest.index --embed-only --variant {variant} --log-level INFO
```
Each prints a JSON report: `docs_written` ~1,871 (both years), `cache_misses_embedded` =
chunks of that variant (96,737 / 79,936 / 77,324), `docs_failed: []`.

### Cell 5 - check + package the output
```python
import collections, pathlib
root = pathlib.Path("/kaggle/working/embeddings")
print(collections.Counter(str(p.parent.relative_to(root)) for p in root.rglob("*.npz")))
shutil.make_archive("/kaggle/working/lexsc_embeddings", "zip", root)
shutil.rmtree(root)                                    # one zip is easier to download
print(round(os.path.getsize("/kaggle/working/lexsc_embeddings.zip") / 1e6), "MB")
```
Expect per variant `year=2022` ~1,017 and `year=2023` ~854 files; zip ~0.8-0.9 GB.

### Run it
Interactive run of cells 1-3 first (cheap: catches path/GPU problems). Then
**Save Version -> Save & Run All (Commit)**: it runs in the background (no idle timeout,
browser can be closed). When done: the version's **Output** tab -> download
`lexsc_embeddings.zip`.

---------------------------------------------------------------------------------------------

## 4. Local: install the cache (PowerShell, project root)

```powershell
# Keep the 3 CPU-embedded docs aside for the parity check, then unpack the GPU cache.
if (Test-Path data\processed\embeddings) { Move-Item data\processed\embeddings data\processed\embeddings_cpu_check }
Expand-Archive -Force $HOME\Downloads\lexsc_embeddings.zip data\processed\embeddings
Get-ChildItem data\processed\embeddings -Directory | ForEach-Object { $_.Name }   # 3 variants
```

## 5. Local: CPU-vs-GPU parity check (same text => nearly identical vectors)

```powershell
@'
from pathlib import Path
import numpy as np
cpu_root, gpu_root = Path("data/processed/embeddings_cpu_check"), Path("data/processed/embeddings")
worst, n = 1.0, 0
for cpu_file in cpu_root.rglob("*.npz"):
    gpu_file = gpu_root / cpu_file.relative_to(cpu_root)
    c, g = np.load(cpu_file), np.load(gpu_file)
    gpu = dict(zip(g["keys"].tolist(), g["vectors"]))
    for key, vec in zip(c["keys"].tolist(), c["vectors"]):
        cos = float(vec @ gpu[key])          # KeyError here = texts/config differ: stop
        worst, n = min(worst, cos), n + 1
print(f"{n} chunks compared | min cosine CPU vs GPU = {worst:.6f}")
'@ | uv run python -
```
Expect 217 chunks, min cosine >= 0.999 (only floating-point differences). Then
`Remove-Item -Recurse data\processed\embeddings_cpu_check`.

## 6. Local: Qdrant server + index all three variants from the cache

```powershell
# Named Docker volume (lives in Docker's VM, fast; not a Windows bind mount)
docker run -d --name lexsc-qdrant -p 6333:6333 -p 6334:6334 -v lexsc_qdrant:/qdrant/storage qdrant/qdrant
Invoke-RestMethod http://localhost:6333          # shows the server version: note it in DECISIONS
$env:LEXSC_QDRANT__URL = "http://localhost:6333"
foreach ($v in "paragraph", "paragraph-noheader", "fixed") {
  uv run python -m lexsc.ingest.index --variant $v --require-cache --log-level WARNING
}
```
Expect per variant: `cache_misses_embedded: 0`, `docs_failed: []`, `points_in_collection`
96,737 / 79,936 / 77,324. Later sessions: `docker start lexsc-qdrant`.
