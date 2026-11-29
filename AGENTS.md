# AGENTS.md — Maintaining this fork (`sjseo298/escha-mlx`)

> Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before modifying the runtime, server, or Metal kernels, or before synchronizing with upstream.

---

## 1. Fork Identity

| Item | Value |
|---|---|
| Fork (`origin`) | `https://github.com/sjseo298/escha-mlx` |
| Upstream (`upstream`) | `https://github.com/EschaLabs/escha-mlx.git` |
| Tracking branch | `main` (tracks `origin/main`, syncs from `upstream/main`) |
| Architecture doc | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Runtime venv | `~/.venv-escha-mlx` (`escha_mlx` editable install) |
| Orchestrator | `llamacppselector` (`EschaProvider` + `EngineUpdater.Component.escha`) |

---

## 2. Fork Improvements Over Upstream (MUST BE PRESERVED)

Every upstream sync MUST preserve all local fork enhancements (`git diff upstream/main...HEAD` is the source of truth):

1. **Metal Buffer LRU Cache Clear Endpoint (`GET/POST /v1/cache/clear`)**:
   - **File**: `escha_mlx/server.py` (`_install_cache_clear`, wired in `main()`).
   - **Why it exists**: MLX's Metal allocator recycles freed tensors into a byte-bounded pool, which can accumulate enough live+cached `MTLBuffer` objects across requests to hit `iogpu.rsrc_limit` (~499k) and crash mlx-lm's generate thread (`[metal::malloc] Resource limit (N) exceeded`) while `/health` still returns OK.
   - **Behavior**: Exposes `GET /v1/cache/clear` and `POST /v1/cache/clear`, invokes `mx.clear_cache()` when `mx.get_cache_memory() > 0`, and returns JSON `{ "object": "cache.clear", "status": "ok", "cached_bytes_before", "freed_bytes", "active_bytes" }`.
2. **Tool-Prefix Cache Support (`_install_tool_prefix_cache_support`)**:
   - **File**: `escha_mlx/server.py` (`_install_tool_prefix_cache_support`, wired in `main()`).
   - **Why it exists**: `mlx_lm.server`'s `ResponseGenerator._tokenize` skips turn segmentation when `messages[-1]["role"] != "user"` (e.g., agentic tool-call turns ending in `role == "tool"`), preventing `LRUPromptCache` from caching historical prefixes and forcing a cold prefill from token 0 on every agent step.
   - **Behavior**: Wraps `ResponseGenerator._tokenize` to detect the system-prompt boundary and historical prefix boundary up to `messages[:-1]` for multi-message chat requests with a chat template, emitting segmented `(prompt, new_segments, new_types, initial_state)` so `BatchGenerator` reuses the cached prefix across tool turns.
3. **Architecture Documentation**:
   - **Files**: `docs/ARCHITECTURE.md` (521-line technical architecture reference) and its reference in `README.md`.
4. **Core Numerical Invariant**:
   - Never break bit-exactness of `escha_mlx/ref.py` or the Metal kernels in `escha_mlx/msl.py` (see `docs/ARCHITECTURE.md` §"Numerical contracts and determinism").

---

## 3. Upstream Sync Procedure (Mandatory for Any Agent)

Follow these phases in order when synchronizing with `upstream/main`:

### Step 1 — Fetch & Fast-Exit Check
```sh
git status --short                               # must be clean
git fetch upstream main
git rev-list --count HEAD..upstream/main
```
- **Fast-exit**: If the count is `0` and `~/.venv-escha-mlx/bin/python -c 'import escha_mlx; print(escha_mlx.__file__)'` resolves cleanly to this repo, stop immediately and report that the repo is up to date.

### Step 2 — Inspect Fork Delta Before Merging
```sh
git log --oneline upstream/main..HEAD
git diff --stat upstream/main...HEAD
```

### Step 3 — Merge & Resolve Conflicts
```sh
git merge --no-edit upstream/main
```
- **Conflict resolution matrix**:
  - `escha_mlx/server.py`: **Union merge** — take all upstream server/MTP/mlx-lm updates, and preserve `_install_cache_clear(_server)`, `_install_tool_prefix_cache_support(_server)`, and their calls in `main()`. If upstream adopts an equivalent native `/v1/cache/clear` or tool-turn segmentation, verify exact behavioral parity before simplifying.
  - `docs/ARCHITECTURE.md` & `README.md`: **Preserve** `docs/ARCHITECTURE.md` (update it if upstream adds new models, kernels, or env vars) and keep the `README.md` pointer to it.
  - Kernels, codec, MTP, loaders (`escha_mlx/{ref,msl,quant,dense,moe,loader,gdn_cache,mtp,mtp_topk,mtp_batch,envs}.py`, `escha_mlx/models/*`): **Upstream wins**.
- Ensure zero conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) remain.

### Step 4 — Mandatory Editable Re-Install (Build & Ready-to-Use Runtime)
**Never finish a sync with only a git merge.** Always reinstall the package into `~/.venv-escha-mlx` so the runtime and server are updated and ready to use for the new `HEAD`:
```sh
~/.venv-escha-mlx/bin/python -m pip install -e . || ~/.venv-escha-mlx/bin/python -m pip install --upgrade escha-mlx
```

### Step 5 — Mandatory Verification & Tests
```sh
~/.venv-escha-mlx/bin/python -c 'import escha_mlx, escha_mlx.server as s; print(escha_mlx.__file__); assert hasattr(s, "_install_cache_clear") and hasattr(s, "_install_tool_prefix_cache_support")'
~/.venv-escha-mlx/bin/pytest tests/
```
(Note: `pytest tests/` automatically skips real-checkpoint tests when `ESCHA_MODEL`/`ESCHA_DENSE_MODEL` are unset.)

### Step 6 — Git Commit & Push Policy
- Leave the merge commit cleanly committed on local `main`.
- **Do NOT run `git push`** when invoked by `llamacppselector`'s `EngineUpdater` (the host pushes to `origin/main` after validating its venv snapshot smoke test). Only push manually when explicitly requested by the user.
