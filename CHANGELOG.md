# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 1.0.1 - Not released

### Added

- The weekly workflow `compatibility-matrix.yml` is back. It opens a pull request with the new matrix and merges it. If the status of a model is worse than before, the pull request stays open and the job fails.

### Fixed

- The `gnn` extra now needs `torch<2.16`. torch 2.16 removed `torch.jit.script`, which torch-geometric 2.8.1 and earlier call at import, so a PyG model stopped with an `AttributeError`. The core package and the other extras have no such limit. A later release removes the limit when a torch-geometric with a fix is available.

### Changed

- The error for a Hugging Face hub id now tells you to run `hf download`. The old `huggingface-cli` command does not work with `huggingface_hub` 1.x. The README, `docs/cli.md` and `llms.txt` use `hf download` too.
- `scripts/gen_matrix.py` ends with exit code `1` if the status of a model is worse than in the old `docs/compatibility.md`.
- The weekly workflow `real-models.yml` opens a pull request with the new table. `scripts/check_real_models.py` keeps the old row of a model that it cannot download.

## 1.0.0 - 2026-11-24

### Added

- A documentation site on Read the Docs (`https://downshift-server.readthedocs.io`). MkDocs builds it from `docs/` with `mkdocs.yml` and `.readthedocs.yaml`. It has two new reference pages: the HTTP API from the OpenAPI document (`docs/openapi.json`, which `scripts/gen_openapi.py` writes, and a test checks), and the Python API from the docstrings. `pyproject.toml` has a `Documentation` URL. The release workflow builds the site with `--strict` before the PyPI upload, and then starts the Read the Docs build of `stable`.
- `docs/architecture.md` and `docs/walkthrough.md`: a map of the project (the flow, the layers, the design rules, a glossary) and a guided tour with commands to run and code to read. `CONTRIBUTING.md`: set up, the checks, the rules and the recipes for a change.
- `scripts/check_real_models.py` and the weekly workflow `real-models.yml`. The script runs `downshift check` on public real models (embedding models, a classifier, a reranker, a PyG GCN) and writes the "Tested real models" table in `docs/compatibility.md` and the raw results in `bench/results/v1.0.0/real_models.json`. The workflow does not commit. It fails if a model FAILED or crashed.
- `--root-path`, `--forwarded-allow-ips` and `--timeout-graceful-shutdown` (and `DOWNSHIFT_ROOT_PATH`, `DOWNSHIFT_FORWARDED_ALLOW_IPS`, `DOWNSHIFT_TIMEOUT_GRACEFUL_SHUTDOWN`) for a server behind a proxy. `--root-path` sets the prefix that the proxy strips, so `GET /` and `GET /schema` show the right URLs. `--forwarded-allow-ips` sets the proxies whose `X-Forwarded-*` headers downshift trusts. `--timeout-graceful-shutdown` (default `30` seconds, `0` = no limit) is the time that the server waits for running requests after `SIGTERM`. `GET /ready` now gives `503` with `{"ready": false, "phase": "stopping"}` as soon as the server gets `SIGTERM` or `SIGINT`, so a load balancer drains the instance. `stopping` is a new value of `phase`. Refer to "Behind a proxy" and "Shut down" in `docs/production.md`.
- A serving check on a GPU. The verdict is made on the CPU. When the server serves on ONNX Runtime CUDA or on torch `cuda`, it now replays the inputs of all verification samples (the edge shapes too) through the serving backend at boot, and compares the result with the CPU result of the same model (with the tolerance of the verdict, and the cosine check for an embedding model). The `GPU check` row of the banner and the new `serving_numerics` field of `GET /metadata` show the result. If the check fails, the server logs one `WARNING` and serves torch instead, as for a DEGRADED verdict (unless you pass `--backend onnxruntime` or `--force-onnx`). The check is at boot only. Refer to "GPU" in `docs/production.md`.
- `--tf32` and `DOWNSHIFT_TF32`: allow TF32 math on the GPU. It is off by default. ONNX Runtime CUDA uses TF32 by default, so downshift now sets `use_tf32` to `0` for it, and sets `allow_tf32` to `False` for torch, unless you pass `--tf32`. With `--tf32`, the serving check uses the tolerances `DOWNSHIFT_TOL_TF32_ATOL` (`1e-3`) and `DOWNSHIFT_TOL_TF32_RTOL` (`1e-2`), which are experimental.
- A cosine check for text embedding models. At export, downshift computes the cosine similarity between each torch row and each ONNX Runtime row of the embedding. If the smallest value is lower than `DOWNSHIFT_TOL_COSINE` (default `0.9999`), the verdict is `DEGRADED`. The `atol` and `rtol` check stays. The verdict has the new field `numerics.min_cosine` (`null` for other models), and the `Numerics` row of the banner shows it. `DOWNSHIFT_TOL_COSINE` is experimental. The request path does not change.
- A result cache. A row that arrives a second time skips the model. It is on by default and keeps 100 rows in each worker. `--result-cache-rows N` (or `DOWNSHIFT_RESULT_CACHE_ROWS`) sets the number of rows. `0` turns it off. The cache counts rows and not bytes. The key of a row is a 256-bit BLAKE2b hash of its input. A row enters the cache on its second arrival. Two requests for the same new row run the model one time. A request in which all rows hit makes no inference. A request with some hits runs only the other rows. Each `/predict` response has `X-Downshift-Cache: hit | partial | miss`. With `--server-timing`, `Server-Timing` has a `cache` stage. `Cache-Control: no-cache` skips the lookup. `/metadata` has a `cache` block. `/predict/graph` does not use the cache. Refer to "Result cache" in `docs/production.md`. Read its warning for servers with more than one tenant: a hit is faster than a miss. A request that waits for a row of another request ends at `--request-timeout` (`503`).
- A row check. At export, downshift runs two different rows alone and together, on ONNX Runtime and on torch. The verdict has `row_independent` and `row_reason`. The `Rows` row of the banner and of the `check` report shows them. `/metadata` and `check --json` have them too. A model whose rows depend on each other (for example `x - x.mean(0)`, or token-level outputs) is not independent. The check also covers padding for text models: a left-padded BERT row changes in a mixed batch, and the check finds this. The check uses two rows. It cannot prove that a small effect is absent. If the numerics check failed, it does not run.
- `--server-timing` and `DOWNSHIFT_SERVER_TIMING` add the `Server-Timing` header to each predict response. It is off by default. Refer to `docs/cli.md`.
- `--metrics` and `DOWNSHIFT_METRICS` add `GET /metrics`: request counts, latency histograms, stage histograms, queue gauges and cache counters in the Prometheus text format. It is off by default. It needs one worker, and each series has the label `worker="0"`. `examples/grafana-dashboard.json` is a Grafana dashboard for the series. Refer to "Metrics" in `docs/production.md`.
- `DOWNSHIFT_CACHE_HEADER` sets the name of the result-cache header (default `X-Downshift-Cache`).
- `DOWNSHIFT_REQUEST_ID_HEADER` sets the name of the request-ID header (default `X-Request-Id`). The server reads the ID from this header and sets it on each response, also on a `500`. If the name is not a valid header name, downshift does not start, and the error says what to use. Refer to `docs/cli.md`.
- A stable `code` field on each error body: `{"detail": "...", "code": "text_too_long"}`. `detail` does not change. The list of codes (`invalid_request`, `invalid_input`, `missing_input`, `text_too_long`, `unknown_prompt`, `text_not_supported`, `not_graph_model`, `unauthorized`, `body_too_large`, `unsupported_media_type`, `not_found`, `method_not_allowed`, `http_error`, `not_ready`, `at_capacity`, `request_timeout`, `internal_error`, and the three codes below) does not change in 1.x. The `404`, `405` and `422` of FastAPI have a code too. Refer to "Error codes" in `docs/http-api.md`.
- `GET /v1/models`, `GET /v1/models/{id}` and `GET /version`. The model name is the last part of the model path. `--served-model-name NAME` (or `DOWNSHIFT_SERVED_MODEL_NAME`) sets another name. Refer to "Model name" in `docs/production.md`.
- `POST /v1/embeddings`, the OpenAI embeddings route, for a text embedding model. It takes `model`, `input` (a string or a list of strings), `encoding_format` (`float` or `base64`) and `user` (ignored). It has the same admission, body limit, timeout, result cache and row check as `/predict`. `usage.prompt_tokens` counts the tokens that are not padding, also for the rows that the cache serves. A text that is too long is a `400` and downshift never cuts it. `dimensions` is a `400` for now.
- On `/v1/*`, an error body has the OpenAI shape: `{"error": {"message", "type", "param", "code"}}`. The `code` is the downshift error code. The other routes keep `{"detail", "code"}`.
- `--matryoshka` and `DOWNSHIFT_MATRYOSHKA`: tell downshift that the model was trained for Matryoshka cuts. `POST /v1/embeddings` then accepts `dimensions`. It keeps the first values of each vector and scales the vector to unit length. The result cache keeps the full vector, so one entry serves all sizes. A `dimensions` outside 1 to the vector width is a `400` (`invalid_input`, `param` `dimensions`). Without the option, `dimensions` is a `400` (`dimensions_not_supported`).
- `--server-timing` also works on `POST /v1/embeddings`.
- Three error codes: `model_not_found` (`404`), `not_embedding_model` (`400`) and `dimensions_not_supported` (`400`). Refer to "Error codes" in `docs/http-api.md`.
- `docs/stability.md` lists the public surface that 1.0 freezes: the routes, the headers, the error codes, the metrics, the options, the exit codes, the `DOWNSHIFT_*` variables, `downshift.__all__`, the `Adapter` protocol and the manifest. It defines a breaking change and the deprecation rule: a deprecated item stays for one minor release, with a warning in the log and a `CHANGELOG.md` entry. A test checks that the page names each variable, public name, error code and metric.
- `format_version: 1` in `model.manifest.json` and in the export cache (each entry manifest and `index.json`). If a manifest or an index has another version (or none), downshift does not use it. It writes one warning and exports again. `index.json` now holds `{"format_version", "digests"}`: the first boot with an old index makes the digests again.
- `build_app` is now in `downshift.__all__`: `from downshift import build_app`. It imports lazily, so `import downshift` stays light. Refer to `docs/python-api.md`.
- `docs/stability.md` has a section "Experimental". These items can change in a 1.x minor release, with a note in this file: the `Adapter` protocol and `Prepared`, the `DOWNSHIFT_TOL_*` variables, `--execution`, `--axis-max`, `--middleware`, the header-name variables (`DOWNSHIFT_CACHE_HEADER` and `DOWNSHIFT_REQUEST_ID_HEADER`), the `Server-Timing` stage names and the value of the metrics label `worker`.
- The README has a quick start with no clone (a `model.py` file and three commands), the install steps for the CPU build of torch and for a GPU, a note on the result cache and the row check, and the section "When not to use downshift". It says that 1.0 has no container image (images come in 1.1) and that there are no chat or completions routes.
- `docs/production.md` and `examples/grafana-dashboard.json`: the queue-full alert is off when `--max-queue` is `0`, and the 5xx ratio leaves out `/health` and `/ready`. `docs/openai.md` says that the default model name of an import spec is the whole spec.
- The docs say that the default verification samples are synthetic (random values at the edge shapes). To verify on inputs like real traffic, use `--vary`.

### Changed

- Breaking change: the request ID, the access log and the metrics counters are three separate pieces. Before, one middleware did all three, and it was always on. Now the request ID and the metrics are off by default, and the access log is on by default. `--enable-request-id-headers` (or `DOWNSHIFT_ENABLE_REQUEST_ID_HEADERS`) turns on the request ID: downshift reads `X-Request-Id`, sets it on each response, and puts it in the log lines and in the body of a `500`. Without it, there is no `X-Request-Id` header and no `request_id` in a `500` body, and the access log line has no `request_id`. `--no-access-log` and `--metrics` did not change. With the request ID, the access log and the metrics all off, the server has no request middleware. `build_app` has the new argument `request_id_headers`. `DOWNSHIFT_REQUEST_ID_HEADER` has an effect only with `--enable-request-id-headers`. The class `RequestIdMiddleware` now only handles the ID. A new `RequestObserverMiddleware` runs the access log and the metrics, and a server installs it only if one of them is on.
- Breaking change: `--fp16` and `check(fp16=True)` now convert the fp32 ONNX graph to fp16. They no longer export a `.half()` torch model. The converted graph keeps fp32 inputs and outputs, so a client sends and receives float32 and `/schema` shows float32. Before, the graph had fp16 inputs and outputs. The weights are fp16, and ONNX Runtime keeps the operations that fp16 would break in fp32. The verdict compares the graph with the fp32 torch model, with the `float16` tolerances. The torch backend of such a verdict serves the model in fp32. The model of the caller is not copied or changed. The export cache key already holds `fp16`, so an old fp16 entry does not match. If ONNX Runtime has no CPU kernel for an fp16 operation, the verdict is `FAILED` and the reason says to export without `--fp16`, or to use a newer ONNX Runtime. The `--fp16` help text now says the same as this entry: it changes the fp32 graph to fp16 weights after the export. The serving check on a GPU, and `intake` with `--reference`, use the `float16` tolerances for a graph with fp16 weights.
- Breaking change: the floors of `numpy` (now `2.0`; numpy 1.x is no longer supported), `fastapi` (now `0.115`), `uvicorn` (now `0.30`) and `pydantic` (now `2.5`, the first version with Python 3.12 support). `fastapi` 0.100 and `uvicorn` 0.23 failed the type check of the `floor` job. The floor of `typer` is now `0.19` (it was `0.12`; typer 0.18 and earlier import rich at load time, which the CLI must not do), the floor of `orjson` is now `3.10.7` (orjson 3.9 cannot serialize float16 numpy arrays), and the floor of the `gnn` extra `torch-geometric` is now `2.7` (it was `2.5`; the `EdgeIndex` of 2.5 fails under `torch.export` of torch 2.8). The `floor` CI job pins each of these, so CI proves each declared minimum.
- Breaking change: the floor of `torch` is now `2.8` (it was `2.5`), the floor of `onnx` is now `1.23` (it was `1.16`), the floor of `onnxruntime` is now `1.20` (it was `1.17`), and the floor of the `hf` extra `transformers` is now `5.17` (it was `4.40`). CI tests only these floors. torch 2.7 and earlier, onnx before 1.23, onnxruntime before 1.20, and transformers before 5.17 are no longer supported. Reasons: torch 2.6 and 2.7 cannot export a Hugging Face encoder up to its position limit (`torch.export` raises `Constraints violated (seq)`); torch 2.8 writes IR version 10 graphs, which onnxruntime 1.17 cannot load; onnxruntime 1.18 has no CPU kernel for `ArgMax(13)`, which last-token pooling needs; downshift uses only the dynamo exporter (`torch.onnx.export(dynamo=True)`), so no legacy exporter limits the `onnx` version. To upgrade, install torch 2.8 or later, onnx 1.23 or later and onnxruntime 1.20 or later, and transformers 5.17 or later if you use the `hf` extra. There is no upper cap.
- The trove classifier is `Development Status :: 5 - Production/Stable`.
- The package metadata uses the PEP 639 license form (`license = "MIT"`, `license-files`). The build needs `hatchling>=1.27`. The source archive (sdist) holds only the source, `tests/`, `docs/`, `examples/` and the project files. It no longer holds `bench/`, `.docs/` or the scripts.
- Breaking change: the variable `DOWNSHIFT_SERVER_API_KEY` is now `DOWNSHIFT_API_KEY`. The old name still works for one minor release. Downshift removes it in 1.1 at the earliest. If only the old name is set, downshift uses it and logs one warning. If both are set, `DOWNSHIFT_API_KEY` wins. To upgrade, rename the variable in your deployment.
- Breaking change: the keyword argument `k` is now `samples` in `check()`, `export()`, `intake()`, `build_verdict()` and `ServeOptions`. There is no alias. If you pass `k=...` or `ServeOptions(k=...)`, change it to `samples=...`. The CLI option `-k` and `--samples` does not change.
- Breaking change: the field `source_model` of `model.manifest.json` is now `source`. Its value does not change. If a script reads `source_model`, change it to `source`. Downshift itself does not read this field. A manifest without `format_version: 1` is not reused, so no old manifest is read by mistake.
- Breaking change: `--device` and `DOWNSHIFT_DEVICE` accept only `auto`, `cpu`, `cuda` and `cuda:N` (N is 0 or more). Any other value is now a usage error (exit code `4`), and the message lists the allowed values. Before, a wrong value worked by accident or failed later. To upgrade, use one of the allowed values.
- The export cache of 0.5.x exports again one time. The version of downshift is part of its key, and 1.0.0 adds the row check to the verdict.
- A bare `serve` or `app_for` on a model with independent rows now has the result cache on. To keep the old behavior, set `--result-cache-rows 0`.
- `/predict` with the cache on does the encoding on a prep thread and not on an inference thread.
- Breaking change: predict responses no longer have the `Server-Timing` header by default. The timings show how the server works, and a fast cache hit shows that another client sent the same row. To get the header back, pass `--server-timing` or set `DOWNSHIFT_SERVER_TIMING=1`. The access log still has the timings.
- `--axis-max` can also raise a default bound: the Hugging Face `batch` (4096), a Hugging Face `seq` without a position limit (4096), the PyG `num_nodes` and `num_edges` (65536), and the generic `dim0` and `--dynamic` axes (65536). Verification runs one sample at exactly `N`. The position limit of a Hugging Face model is still a limit. A value above it is a usage error, and the message gives the largest value. For a third-party adapter, `lower_axis_max` takes the hard limits as `limits`.
- The docs have a new structure. The pages of `docs/code-docs/` are now in `docs/` (`docs/cli.md`, `docs/http-api.md`, `docs/python-api.md`, `docs/serving.md`, `docs/adapters.md`, and the index `docs/README.md`). The README is shorter: it has the quick start, the gate, the model forms and the matrix. The reference material is in `docs/`. The GPU notes and the export cache are now in `docs/production.md`.
- The `400` for a graph batch that a model with a fixed-size output cannot split no longer says that graph-level batching is planned for 0.6.
- The code is simpler. The behavior of the CLI, the HTTP API, the environment variables and the names in `downshift.__all__` does not change. Some internal modules moved. If your code imports them, change the import:
  - `downshift.core.prevalidated.intake` is now `downshift.core.verdict.intake`. `downshift.intake` does not change.
  - `downshift.core.inputs.synthesize` is removed. `downshift.core.verdict.prepare_model` raises the same error.
  - `downshift.serve.middleware.load_middleware` is now `downshift.serve.app.load_middleware`.
  - `downshift.serve.engine.serving_state_from_artifact` and `serving_state_from_torch_artifact` are removed. Use `downshift.serve.engine.state_from_entry`.
  - `downshift.core.verify.quiet_ort_logging` is removed. `new_session` silences the ONNX Runtime logger itself.
- `import downshift` does not read the environment. `export()` reads `DOWNSHIFT_EXPORT_CACHE_DIR` when you call it, not at import. `export_cache_dir=None` still means no disk tier.

### Removed

- The weekly workflow `compatibility-matrix.yml`. It opened a pull request each week with a new compatibility matrix. To make the matrix again, run `python scripts/gen_matrix.py`.

### Fixed

- `check --json` and `export --json` could print `Applied N of general pattern rewrite rules.` before the JSON, with `onnxscript` 0.5 (it prints this line on stdout during the export). The export now drops what `onnxscript` prints on stdout, so stdout holds only the JSON.
- With `--workers N`, an input named `file` or `allow_pickle` no longer breaks the hand-off of the example inputs to the workers. The file uses the `in.` name prefix, as the export cache does.
- `--device auto` now serves on the CPU if torch has a GPU but ONNX Runtime has no CUDA provider (or the provider does not start). The server logs one line. Before, the boot failed. An explicit `--device cuda` still fails with a message.
- `--device cuda:N` with N at or above the number of GPUs now gives a usage error that names the valid range. Before, it gave a raw error and exit code `5`.
- A `serve` process now frees the bytes of the ONNX graph after the boot. The session has its own copy.
- `downshift.export()` and `downshift export` now write nothing when the verdict is FAILED. Before, they wrote the `.onnx` file and the manifest if ONNX Runtime could not run the graph.
- `check()` and `app_for()` now work with a model on a CUDA device. Before, the verdict was FAILED with the message that ONNX Runtime cannot run the graph.
- The export cache now removes the `.tmp-*` and `.old-*` directories of a killed writer when they are more than 1 hour old.
- The export cache now keeps an example input that is named `file` or `allow_pickle`. Before, saving it raised an error.
- The opset in the verdict now comes from the default domain of the graph. Before, it came from the first domain.
- A NaN or inf in an output no longer gives "max abs err 0.00e+00" with no worst element. The error numbers use the finite values only. The report counts the non-finite mismatches and names the first as the worst element. The pass or fail rule did not change.
- A usage error of a command (an unknown flag, a missing argument, a bad value such as `--workers 0`) now exits with `4`. Before, it exited with `2`, which is the DEGRADED code.
- A bad `DOWNSHIFT_*` value (for example `DOWNSHIFT_PORT=abc`) now gives a one-line error that names the variable, and exit code `4`. Before, it gave a traceback, also for `--help`.
- `--metrics` with `--workers N` (N above 1) is now a usage error (exit code `4`). A scrape reaches one worker only. Run one worker for each container and scale with replicas.
- On ONNX Runtime, `--device cuda:N` now serves on GPU `N`. Before, it served on the CPU with no error.
- With the result cache on, a request no longer gets the error of another request. Before, if the first request for a row failed (for example, a `400` for another row of its batch), each request that waited for that row got the same error. Now each waiting request computes the row itself.
- With the result cache on, a request that ends late no longer frees a row that a newer request owns. A request that ends with an output without a row axis no longer makes the other requests wait for its rows. A request that is past `--request-timeout` no longer claims rows.
- `/predict` with `"text": []` now gives `400` (`invalid_input`).
- The token count in `usage` of `/v1/embeddings` now comes from the tokenizer. Before, a model with no `attention_mask` input gave the padded length, and the count changed with the longest row of the batch.
- An `HTTPException` that your own `--middleware` raises now gives its own status and the code `http_error`. Before, it gave `500` (`internal_error`).
- A `TimeoutError` inside a backend or your own code is no longer reported as `request_timeout` (`503`). Only the `--request-timeout` limit gives that code.
- The server now keeps a request ID from a client only if it has 1 to 128 characters from `A-Z a-z 0-9 . _ : -`. If not, it makes a new ID.
- If `DOWNSHIFT_API_KEY` is set to an empty value, it now turns the key off, even if the old name `DOWNSHIFT_SERVER_API_KEY` is set. Before, the old name was used.
- `GET /v1` (with no slash) now gives the OpenAI error shape.
- `/v1/embeddings` with `dimensions` no longer overflows when the model gives `float16` vectors.
- `--request-timeout` now stops the request at the set time. Before, a running step could pass the limit, and the `503` came late.
- `--request-timeout` is now the time limit for the whole request, from its admission: the body read, the queue, the inference and the encoding. At the limit, the client gets a `503` (`request_timeout`) and the slot is free. The thread of an inference that already runs is not stopped. The docs and the `--help` said that the limit was a queue wait only. They now agree with the code.
- The `--help` of `--workers` said that each worker exports the model. The parent exports and verifies one time, and each worker loads that result.
- The docs agree with the code again. `docs/cli.md` lists `--axis-max`, `--export-cache-dir`, `--tokenizer-from`, `DOWNSHIFT_AXIS_MAX` and `DOWNSHIFT_EXPORT_CACHE_DIR`, and its steps to add a `serve` option are correct. `docs/serving.md` has the current signatures, `ServingState` fields and backend errors. `docs/python-api.md` says that `check()` never reads the export memo. `docs/production.md` says that each `--workers` worker gives `503` on `/ready` while it loads.

## 0.5.1 - 2026-10-11

### Added

- HTTPS. `serve --ssl-certfile PATH --ssl-keyfile PATH` (or `DOWNSHIFT_SSL_CERTFILE` and `DOWNSHIFT_SSL_KEYFILE`) serves HTTPS with your certificate. For an encrypted key, set `DOWNSHIFT_SSL_KEYFILE_PASSWORD`. Downshift loads the files before the model. A bad file is a usage error (exit code `4`) with a next step. Downshift uses the TLS settings of `ssl.create_default_context`: TLS 1.2 or later and the cipher list of the standard library. The default of uvicorn also enables NULL and anonymous ciphers. `--workers N` works with HTTPS. The banner, the `will listen on` line and `example_curl` in `/schema` show `https://`. The `serving with:` block has a `tls` row. Refer to "HTTPS" in `docs/production.md`.
- `GET /`. It gives the service name, the version, `ready`, the model, all routes, and the next step (`GET /schema`). A client that knows only the base URL can find the input format. If the API key is active, this route needs the key.
- `llms.txt` and `AGENTS.md` at the root of the repo. `llms.txt` tells an LLM agent how to call a server and how to host a model. `AGENTS.md` tells a coding agent how to set up, test and change this repo.
- `--help` of `check`, `export` and `serve` shows the exit codes and an example.

### Changed

- More usage errors give a next step. These errors changed:
  - A missing adapter file.
  - A missing or read-only `--export-cache-dir`.
  - `export` of a `.onnx` file.
  - `--backend torch` with no PyTorch model.
  - A repo with `auto_map`.
  - A pooling recipe that downshift cannot apply.

  A client or script that matches the old text must change.
- The `400` for text that is too long had a doubled word. The message now also gives the next step: send shorter text, or split the text into more rows.

## 0.5.0 - 2026-10-10

### Added

- Safetensors request and response bodies. `/predict` and `/predict/graph` accept `Content-Type: application/vnd.safetensors` (`application/octet-stream` is an alias). The body has one tensor for each input name. A reader that we wrote decodes it. There is no pickle, no `np.load`, no BF16 and no silent dtype cast. To get the outputs in this format, send `Accept: application/vnd.safetensors` or `"output_encoding": "safetensors"`. The predictions and the embedding information are in `__metadata__`. Any other binary content type gets a 415.
- Graph batches on `/predict/graph`. Send `graphs: [{x, edge_index, edge_attr?}, ...]`, or a safetensors body with `num_nodes` and `num_edges`. The batch runs as one inference. The server then splits the outputs for each graph. Verification classifies axis 0 of each output as node, edge or fixed. A model whose output cannot be split (a pooled or fixed-size output) refuses a batch of more than one graph. `/schema` lists `graph_batching` for each output.
- Decoder-based text embedders (Qwen3-Embedding style). A `...ForCausalLM` repo with a sentence-transformers embedding recipe, or with `--pooling`, loads its backbone without the LM head. Downshift serves the pooled output. It uses the padding side of the tokenizer and verifies it. Left padding works. Pooling with `lasttoken` and `weightedmean` is supported. `prompt_name` on a predict adds one of the named prompts of the repo at the start of the text. `/schema` lists the prompts.
- `--axis-max NAME=N` and `DOWNSHIFT_AXIS_MAX` lower a dynamic axis to N. They use one verification sample at exactly N. An unknown name, or a value above the ceiling of the model, is a usage error.
- Sampled and served ranges. The verdict, the banner, `/metadata` and `/schema` show the served bounds of each dynamic axis next to the range that verification sampled. The banner marks axes that are served beyond twice the verified range. The batch axis is an exception.
- An export cache. The last two verified exports stay in memory. A repeat `check()`, `export()` or `app_for()` in the same process then skips the export and the verification. A hit for a Hugging Face repo never calls `from_pretrained`. `--export-cache-dir DIR` adds a disk tier. Its key is the content of the weights, so a restart reuses the export. It uses atomic writes, hashes the manifest again when it reads it, and uses feeds without pickle. A directory that cannot be written gives exit code 4. The `Boot` row of the banner says when the cache was reused.
- A separate prep pool and the option `--prep-threads` (default `min(4, usable CPUs)`) for the parsing and conversion of requests. A large text request does not hold an inference slot. `Server-Timing` and the access log have two new stages: `prep_wait` and `infer_wait`. The request timeout ends when the inference starts. CPU counts follow cgroup quotas.
- ONNX external data. A model of more than 1.8 GB exports as `model.onnx` and `model.onnx.data`. Before, it failed. Verification, `export`, the manifest and the `--workers` handoff all follow this.
- `downshift serve --log-level info` prints all settings of the server as one `serving with:` block, directly before `ready`. The settings are the host, the port, the workers, the log level, all serve options, and `api_key` as `set` or `unset`. The banner and the `loading` line now name the model by its file name and not by its path.
- `--execution threadpool|inline` and `DOWNSHIFT_EXECUTION` (default `threadpool`). `inline` parses, infers and encodes small JSON bodies on the event loop, with no thread hop. A small body has a Content-Length of up to 64 KiB and no `text`. This mode helps only models that take less than about 1 ms for one inference. A slow model stalls `/health` and `/ready`. The banner has an `Execution` row. `/metadata` has an `execution` field.
- `--middleware` also accepts pure ASGI middleware classes, such as `starlette.middleware.gzip:GZipMiddleware`. It still accepts `BaseHTTPMiddleware` subclasses and `async (request, call_next)` functions.

### Changed

- A predict request makes two thread hops. Before, it made four. The prep pool parses, validates and converts the body as one step. The inference thread encodes the response directly after the inference. The encoding therefore holds the inference slot. The predict routes also skip the own body handling of FastAPI. These numbers compare 0.4.0 and 0.5.0 in the same benchmark session. They are the peak requests per second at batch 1: `clean_mlp` 1030 against 866, `mlp_large` 815 against 696, `bert_small` 106 against 102. For all-MiniLM-L6-v2 with 8 clients: 282 against 239, and 483 against 434 at `--max-concurrency 4`. Refer to `bench/results/v0.5.0/REPORT.md`. `--prep-threads` now covers only the parsing and conversion of requests.
- `--max-concurrency` and `DOWNSHIFT_MAX_CONCURRENCY` default to 4. Before, the default was 1. At 1, a hand-written FastAPI `def` server was faster than the defaults of downshift under load. These measurements used 4 to 8 concurrent clients. For all-MiniLM-L6-v2 (batch 8): 52 req/s at 1 and 134 req/s at 4. For Qwen3-Embedding-0.6B (one query, CPU): 7.2 at 1 and 14.6 at 4. The latency of a single request did not change. Each inference in progress holds its own activation memory. To get the old behaviour, pass `--max-concurrency 1`.
- `--backend auto` does not export a model whose floating weights are all bfloat16. The CPU kernels of ONNX Runtime have no bf16 Gemm. The export always ended in a graph that ONNX Runtime could not load. For Qwen3-Embedding-0.6B, this wasted 89 s and 1.35 GB of RAM at boot. Downshift now serves torch immediately, and the banner gives the reason. `check` and `--backend onnxruntime` still try the export.
- The description of `--intra-op-threads` is now correct. It sets the number of threads inside one operation, for the backend that serves (ONNX Runtime, or `torch.set_num_threads`). More threads decrease the latency of one request. They decrease throughput under concurrent load.
- `--max-body-bytes` defaults to 32 MiB. Before, it was 64 MiB.
- Breaking change for third-party adapters. `Adapter.prepare(model, example_inputs)` is now `prepare(model, example_inputs, axis_max=None)`. Add the parameter. To support `--axis-max`, lower the named `torch.export.Dim` objects with `downshift.core.shapes.lower_axis_max`. Then pin verification sample 1 at those sizes (`pin_vary_fn`). An adapter that ignores the parameter serves its own bounds.
- Breaking change: an adapter has one identity, its `name`. `Adapter.family` is removed. `model_family` is now the adapter name. This applies to the manifest, `check --json`, `family` in `/metadata`, and `/schema`. `hf` was `hf-transformers`. `generic` was `generic-torch`. `pyg` and `onnx` do not change. To upgrade, remove `family` from a custom adapter. Build its `Prepared` with `family=self.name`.
- Breaking change: `execution` in `/metadata` is a plain string (`"threadpool"` or `"inline"`). Before, it was `{"mode": ...}`. `limits` in `/metadata` is a typed block. `limits` in `/schema` now has the same five fields. Before, it had only the two byte limits.
- Breaking change: a failed request is a 400 only when ONNX Runtime rejects the input itself (`InvalidArgument`). Every other failure inside the inference is a 500. Downshift now checks the rank and the fixed axes of the input against the model before the inference (`"x axis 1 is 5; this model takes 16"`). The common mistakes of clients are therefore still 400 errors on both backends. An error that torch raises from inside the model is no longer a client error because of its message.
- Breaking change: `ExportVerdict.status` is a `Status` string enum (`downshift.core.verdict.Status`). It is still equal to `"CLEAN"` and the other values. It serializes in the same way.
- Breaking change: `NumericsReport.session` is removed. The verdict keeps the ONNX Runtime session that verification used, as a private value. It gives the session to the server one time.
- Breaking change: `downshift.loading` no longer re-exports `IN_PROCESS_MODULE` and `SOURCE_KIND_HELP`. Import them from `downshift.sources`. `downshift.cli.main._serve_app_factory` is removed. It is now in `downshift.cli.runtime`.
- Breaking change: the `downshift.demo` models are no longer in the wheel. They are in `examples/` at the root of the repo. The README commands run from a clone as `examples.scatter_include_self_false:make_model`.
- The wording of error messages changed in the prose rewrite. This includes the `detail` text of 400 responses (for example `"x axis 1 is 5; this model takes 16"`), the CLI help, and the errors of the model loader. A load error now starts with `unknown file type` or `incomplete Hugging Face repo`, and an import error starts with `cannot import`. Before, these started with `don't know how to load`, `can't load` and `can't import`. A client or script that matches the old text must change.
- `check`, `export` and `serve` on the command line do not hash all weights for the in-process export memo. One export for each process cannot reuse it. With `--export-cache-dir`, downshift still computes the key for the disk tier.
- `export` writes the graph that it already serialized. It does not serialize it a second time.
- `serve --workers N`: the parent reuses the ONNX Runtime session of the verification. Before, it built a second session only to print the banner. Workers boot from the export of the parent in the same way as for a cache hit.
- A batched safetensors body on `/predict/graph` is no longer cut into one piece for each graph and then joined again. Downshift checks and offsets the node ids in one pass.
- Downshift decodes a safetensors request body one time and gives it to the route as it is. An unknown `output_encoding` in its `__metadata__` gives a 400.
- A bad `DOWNSHIFT_BACKEND` or `DOWNSHIFT_OUTPUT_ENCODING` fails at startup. The error gives the name of the variable and the accepted values.

### Fixed

- A stored export failure no longer keeps all `torch.export` frames (and the model) alive. Before, this happened for the whole life of a server that falls back to torch.

## 0.4.0 - 2026-09-26

### Fixed

- `downshift serve mymodel:build` now finds `mymodel.py` in the current directory, as
  `python -m downshift` always did; the `downshift` console script used to fail with
  "No module named 'mymodel'". An import spec that names a file (`mymodel.py:build`) is a
  usage error that gives the module form, and the docs that showed the file form are fixed.
- A Hugging Face model's numerics check now always includes one full-length sample at the
  longest sequence the model declares (512 tokens for all-MiniLM-L6-v2). Before, every
  sample stayed within twice the example's length (16 tokens), so a graph that diverged
  only on long inputs could be verdicted CLEAN.
- `GET /metadata` and `GET /schema` no longer send the server's directory layout to whoever
  can reach the port: `model` and `source.spec` are the file or directory name only
  (`/srv/models/bert` reports `bert`; an import spec is unchanged), `verdict.onnx_path` is
  gone from `/metadata`, and paths quoted in `verdict.reason`, `verdict.warnings` and `notes`
  (ONNX Runtime's and transformers' load errors) are cut to their file name.
- The export manifest records `source_model` and `verdict.onnx_path` as file names, not the
  absolute paths of the machine that exported it, since the manifest travels with the `.onnx`.
- `--adapter <typo>` on `check`/`export`/`serve` is now a usage error (exit code 4), not an
  unhandled `KeyError` reported as exit code 5.
- The pinned dependency floors (`torch>=2.0`, `onnx>=1.14`, `onnxscript>=0.1`) didn't
  actually install or export together: `onnxscript>=0.1` requires `onnx>=1.16`, and
  `onnxscript` below `0.5` fails to translate ops torch 2.5's exporter emits for a
  plain dynamic-batch `Conv2d`. Raised the floors; a new `floor` CI job pins and tests them.
- A model whose parameters are `.double()` (float64) now gets float64 tolerances
  (`1e-6, 1e-5`) instead of silently checking against float32's looser default.
- A Hugging Face model whose example sits at `max_position_embeddings` (the model's own
  sequence-length ceiling) used to crash `check`/`export`/`serve` with a torch export error
  once the sampler tried a longer sequence; the sampler now clamps varied sequence lengths
  to that ceiling.
- `/health` and `/ready` no longer share a thread pool with in-flight predicts, so they stay
  fast (well under a millisecond) no matter how many predicts are running or queued; before,
  every route was a sync `def` on starlette's default 40-token thread pool, and enough
  predicts parked on it made `/health` wait behind them (measured: 5.7s at 60 in-flight).
- Overload used to mean a growing, unbounded queue of predicts until clients timed out; a
  predict past `--max-concurrency + --max-queue` admitted requests now gets an immediate
  `503` instead.
- `/ready` now means something: `serve` (single worker) binds the port first and loads,
  exports, verifies and warms up on a background thread; `/ready` is `503` with
  `{"ready": false, "phase": "export"}` (`phase` is `load`, `export`, `verify`, `session`
  or `warmup`, whichever the loader is in) until that lands, then `200`, with no restart in
  between. `/metadata` and both predict routes are `503` with `Retry-After` in the same
  window. Before, `/ready` was already `200` by the time uvicorn started serving, so it
  never carried information a client could act on. A failed load still exits the process
  with the same code `check`/`export` would use for the same error, instead of leaving the
  server up and permanently unready. With `--workers N`, a worker that fails to load stops
  the whole server instead of being respawned by uvicorn into the same failure forever.
- `downshift --help` (and every other subcommand's `--help`) no longer imports torch,
  onnxruntime, fastapi or uvicorn, and returns in well under a second instead of about
  5s. `downshift/__init__.py` is lazy (PEP 562): `check`, `intake`, `ExportVerdict` and
  the rest of `downshift.__all__` resolve on first access instead of at import time, and
  `downshift.cli.main` defers its own heavy imports into each command's body.
- A Hugging Face repo whose `config.json` declares a sequence- or token-classification
  architecture was loaded with `AutoModel`, which drops the head: `serve` returned the
  encoder's hidden states (the load report listed `classifier.weight` as `UNEXPECTED`), not
  the class logits. It now loads with its head. On Llama Prompt Guard 86M this also cleared a
  DEGRADED verdict that had sent the server to eager torch: the hidden states differed from
  ONNX Runtime by 5.6e-4 on values near 7, and the logits differ by 4e-05, so it is CLEAN and
  served on ONNX Runtime.
- A bfloat16 model on the torch fallback now boots (numpy has no bfloat16). bf16 and fp16
  models are served on a float32 wire: floating inputs are cast to the module's own dtype
  inside the torch backend and outputs are widened back, and `GET /schema` reports float32.
  On ONNX Runtime, a bfloat16 output needs an onnxruntime whose `OrtValue` supports DLPack;
  an older one gets an error that points at `--backend torch`.
- A negative token id sent to a Hugging Face repo model was wrapped around by ONNX Runtime
  and came back as a confident `200`. `input_ids` outside `[0, vocab_size)` is now a `400`
  naming the value, before inference.
- The torch backend answered every `RuntimeError`/`ValueError` from the model with a `400`,
  blaming the client for bugs and unsupported ops. Server-side faults are now a `500`: out of
  memory (CPU or GPU), a CUDA/cuDNN/cuBLAS error, an internal assert, a missing kernel, or
  tensors on different devices. The rest stay a `400`, since torch reports the client's
  shape, dtype and index mistakes in too many phrasings to list.
- The usable sequence length of a RoBERTa-family Hugging Face model is
  `max_position_embeddings - (pad_token_id + 1)` (514 positions serve 512 tokens), not
  `max_position_embeddings`.
- `--device cuda` without CUDA silently ran on the CPU. It is now an error (exit code 4) on
  both backends.
- A predict is admitted, or refused with a `503`, before its body is read, and a chunked
  body over `--max-body-bytes` is refused with a `413` as soon as its running total passes
  the limit, instead of after the whole body was buffered.
- A graph that exported but that ONNX Runtime could not load or run (for example, bfloat16
  weights, which have no CPU Gemm kernel) used to crash `check`/`export`/`serve` with exit
  code 5. It is now a FAILED verdict whose reason carries ONNX Runtime's own error message,
  and the model is served via PyTorch instead.
- The numerics pass/fail rule is now the same one `numpy.allclose` uses, applied per element:
  `abs_err <= atol + rtol * |expected|`. Before, a sample failed only when its per-sample
  maximum absolute error *and* maximum relative error both exceeded tolerance, and those two
  maxima could come from different elements; models whose outputs mix large logits with
  near-zero values could be marked DEGRADED wrongly, or pass wrongly. Output shape or count
  mismatches between the torch and ONNX Runtime outputs now fail the sample with a note in
  `numerics.notes` instead of raising.
- bfloat16 and float16 model outputs are compared correctly (widened to float32 first)
  instead of hitting numpy's missing bfloat16 dtype.
- `check(model, fp16=True)` (and `downshift export --fp16`) no longer converts the caller's
  model to float16 in place; it now works on a deep copy.
- Importing `downshift` no longer changes global logging levels.
- On the torch fallback, `GET /schema` treated every input's first axis as the batch axis,
  so a graph model's `edge_index` (`[2, E]`) got an `example_request` of shape `[1, E]` that
  `/predict` then rejected. The torch backend now reports the axes the adapter actually made
  dynamic and keeps every other axis at its real size, like ONNX Runtime does.
- CI was red on every job: two tests built ONNX graphs stamped with the installed onnx's
  newest IR version (14), which the installed onnxruntime can't read (it stops at 13), and a
  failing worker load ended the whole `floor` pytest run through `os._exit`. The test graphs
  now pin their IR version, a test calling `os._exit` fails just that test, and the tests
  that export a Hugging Face encoder, which torch 2.5's exporter can't handle, carry
  `needs_torch_26` so the `floor` job skips them. Checked locally on Python 3.12 (floor pins
  and current releases) and Python 3.14.
- `docs/compatibility.md` and the README's matrix are regenerated (torch 2.14, onnx 1.22,
  onnxruntime 1.30): same verdict and backend for every fixture.

### Added

- **An optional API key.** Set `DOWNSHIFT_SERVER_API_KEY` and every route except `/health`
  and `/ready` requires `Authorization: Bearer <key>` (constant-time compare); anything else
  is a `401` with `WWW-Authenticate: Bearer` and `{"detail": "Authorization header is not
  set or incorrect"}`. Unset or empty logs one `WARNING` at startup that the endpoints are
  unauthenticated (set the key or add your own middleware). `build_app(..., api_key=)` and
  `app_for(..., api_key=)` read the variable by default.
- `GET /schema` inputs carry the adapter's axis names and per-axis `bounds` (`min`, `max`)
  for a model downshift exported itself, and a request outside them is a readable `400`
  (`input_ids axis 1 is 65; this model accepts 1 to 64`) instead of an ONNX Runtime or torch
  error. A `--workers N` worker answers the same way. A bare `.onnx` with no `--reference`
  has no bounds.
- `Server-Timing` includes `parse`, the time spent parsing the request's JSON.
- The boot banner has a `Verified on` row (the numerics check runs on the CPU only, and
  the row says so when the server runs elsewhere), and one `Capacity` row (`--max-concurrency`,
  `--max-queue`, `--request-timeout`) in place of the separate `Queue` and `Concurrency`
  rows. Its endpoint reads `localhost`, plus the bind address when it is `0.0.0.0`.
- `.gitattributes` (`* text=auto eol=lf`).
- `POST /predict` takes `{"text": ...}` for a Hugging Face repo directory that has tokenizer
  files: the server tokenizes and pads the batch. A row longer than the model reads is refused
  with a 400 rather than cut; the only cap on input size is the request body limit.
  `GET /schema` gains a `text_input` block.
- A sequence classifier answers with `predictions` (label, score and per-label probabilities:
  softmax, or sigmoid for a multi-label config) next to the raw logits.
- **Embedding models.** A sentence-transformers repo (`modules.json`, `1_Pooling/config.json`)
  is served as an embedding model: the pooling (mean, cls, max, mean-sqrt-len) and optional
  L2 normalisation are read from the repo and put inside the exported graph, so `output_0` is
  `[batch, dim]` and ONNX Runtime runs the whole thing. Checked on all-MiniLM-L6-v2: CLEAN
  (max abs err 4e-07), and within 1.5e-07 of a reference computed the sentence-transformers
  way. Text longer than the repo's own `max_seq_length` (256 for MiniLM, not its 512 position
  embeddings) is refused with a 400; `GET /schema` gains an `embedding` block.
- `--pooling mean|cls|max|mean_sqrt_len|none` and `--normalize/--no-normalize` on `check`,
  `export` and `serve`, for a repo that declares no recipe or to override one. `none` serves
  token vectors. A recipe downshift cannot apply faithfully (a Dense module, last-token or
  weighted pooling, several poolings at once) is refused at load rather than approximated.
- `serve model.onnx --tokenizer-from path/to/repo/dir/` loads the repo directory's tokenizer,
  pooling recipe and label metadata, so `{"text": ...}` and embedding/classifier output work
  on an already-exported `.onnx` the same way they do when the repo itself is MODEL. The
  served graph is used as-is: `GET /schema` reports the repo's pooling recipe only when the
  graph's output is already one vector per row, and `--pooling`/`--normalize` are ignored
  with a banner note, since they can't change a graph that is already built.
  Independent of `--reference`, which stays purely numeric: the two flags can name the same
  directory or different ones, and neither implies the other. A `--workers N` worker gets the
  resolved path from the parent rather than re-validating `--tokenizer-from` itself.
- **`GET /schema`**: what to POST, without having to have seen the model. Every input's
  name, dtype and shape (read off the graph that is actually running, not off the source
  model), the outputs, the three accepted wire formats, the body-size limits, and an
  `example_request` that can be posted straight back to `/predict` unchanged - plus
  `example_curl`, the same body as a runnable command against the server's own URL. A
  dynamic axis is reported by the name its adapter chose (`batch`, `seq`) or as the plain
  word `dynamic`, never as `torch.export`'s internal `s77`. On a model whose example would
  run past 256 elements, `example_request` is `null` and `notes` gives the shape to build.
  `/metadata` stays the operator's view (verdict, boot timings, warmup); `/schema` is the
  caller's.
- `/schema`'s `source` block says which accepted form a server was given
  (`onnx-file`, `torch-checkpoint`, `hf-repo-dir`, `import-spec`, `in-process-module`),
  with `fetched_at_runtime: false` - a client can see the server is pinned to one artifact
  already on that machine. The `serve` boot banner labels the same thing on its `Model`
  row, and `downshift.loading.source_kind()` exposes it to library callers.
- `python -m downshift` works as an alternative to the `downshift` script.
- CI: a `floor` job (the oldest torch/onnx/onnxruntime/onnxscript the pins allow) and a
  `windows` job.
- `--atol`/`--rtol` on `check`, `export` and `serve` override the tolerance `verify()`
  would otherwise pick from the model's floating dtype. The `check` table gets a
  `Tolerance` row, and `NumericsReport.tolerance_dtype` records which dtype chose it.
- `--seed` (default 0) on `check`, `export` and `serve` makes verification samples
  reproducible; recorded on `NumericsReport.seed` and so in `--json`/the manifest.
- `--vary pkg.module:fn` on `check`, `export` and `serve` (and `vary=` on the library
  `check()`/`prepare_model()`) supplies your own `fn(i) -> inputs` for verification samples
  in place of the adapter's own; `fn(0)` must return the example inputs.
- `downshift.core.shapes.dim_bounds(spec, axis)` reads a dynamic axis's `(min, max)` off
  its `torch.export.Dim`, falling back to `(1, 1 << 16)` if the attributes aren't there.
  The default sampler and the `pyg`/`hf` adapters now clamp their varied sizes to it, so a
  generated sample never exceeds what the model was actually declared to support.
- `NumericsReport.worst`, the single largest-error output element across every sample tried
  (output index, unravelled element index, expected value, got value, input shapes);
  rendered as a `Worst` row in the `check` table on DEGRADED.
- `NumericsReport.sample_shapes`, the input shapes of every verification sample tried;
  rendered as a `Samples` row.
- A FAILED `Reason` row now points at `--log-level debug`, which logs torch's export
  stderr and every strategy's traceback (`ExportVerdict.capture_stderr`,
  `.capture_exceptions`).
- The `Tolerance` row says `(--atol/--rtol)` instead of naming a dtype that didn't choose
  the values, when either flag overrides the default (`NumericsReport.tolerance_overridden`).
- `serve` now warms up a bare `.onnx` served without `--reference` too:
  `engine.synthesize_feeds()` builds one dummy input per input the graph declares (dynamic
  or unknown axes at 1, floats from `randn`, integers/bools zero), so first-call costs no
  longer land on the first real request. `warmup()` returns `WarmupStats` (count, mean ms,
  whether inputs were synthesized), stored on `ServingState.warmup_stats`.
- `--max-queue N` (env `DOWNSHIFT_MAX_QUEUE`, default 64) caps predicts admitted past
  `--max-concurrency`; past `max-concurrency + max-queue` a predict gets an immediate `503`
  with `Retry-After: 1` and a body naming how many are running and queued, instead of
  joining an unbounded queue. `/metadata`'s `limits` and the banner's `Capacity` row
  report it.
- `--request-timeout SECONDS` (env `DOWNSHIFT_REQUEST_TIMEOUT`, default 30; `0` turns it
  off) fails an admitted predict with a `503` if it is still waiting for its turn once the
  limit passes, so it counts time queued; a request already running is never interrupted.
  Reported in `/metadata`'s `limits`.
- Every response carries an `X-Request-Id` header: echoed from the client's own if it sent
  one, otherwise a generated `uuid4().hex[:16]`.
- `/predict` and `/predict/graph` responses carry `Server-Timing: parse;dur=<ms>,
  codec;dur=<ms>, infer;dur=<ms>`, splitting JSON parsing and request/response conversion
  from the backend call.
- `--access-log`/`--no-access-log` (default on) controls one log line per request on the
  `downshift.access` logger: `METHOD PATH STATUS N ms request_id=...`. See "Logging" under
  Changed.
- The `serve` banner explains its own verdict: `Tolerance`, `Worst` (DEGRADED only) and
  `Samples` rows (from V4/V5's `NumericsReport` fields), a `Warmup` row (from `WarmupStats`),
  a `Capacity` row (`--max-concurrency`, `--max-queue`, `--request-timeout`), and a `Boot`
  row breaking the time to ready down into `load`, `export`, `verify`, `session` and
  `warmup` seconds (`ServingState.timings`).
- `/metadata` gains `boot` (the same per-phase timings as the banner's `Boot` row) and
  `warmup` (`count`, `mean_ms`, `synthesized`).
- `downshift.serve.app_for(model, example_inputs=None, *, source=, reference=,
  middleware=, api_key=, **options)`: `LoadedModel` + `prepare_serving()` + `build_app(state=...)`
  in one synchronous call, for mounting downshift's routes inside an existing FastAPI app
  (`app.mount("/model", app_for(model))`) instead of running a whole process. `model` is
  a `torch.nn.Module` or a pre-built `.onnx` path (`reference` then verifies it, like
  `--reference`). Exported from `downshift.__all__` too.
- [docs/production.md](docs/production.md): the API key, probe semantics per `--workers`
  mode, admission control and what a `503` means, thread budgeting, sizing off the banner's
  `Boot` row, logging, request ids and `Server-Timing`, and a Kubernetes snippet. Linked
  from the README's Serve section.
- [docs/code-docs/](docs/code-docs/README.md): reference pages for the CLI, the HTTP API,
  the Python API, the serving layer and adapters, with a module map.
- Binary tensor I/O: any input on `/predict` (and `x`, `edge_index`, `edge_attr` on
  `/predict/graph`) accepts `{"data": <base64>, "dtype": ..., "shape": [...]}`, and
  `"output_encoding": "base64"` (or `--output-encoding base64` /
  `DOWNSHIFT_OUTPUT_ENCODING`) returns outputs the same way. Decoded inputs are validated and
  capped by `--max-input-bytes` / `DOWNSHIFT_MAX_INPUT_BYTES` (default 256 MiB). Request
  bodies on every route are parsed with orjson. The `[fast]` extra installs `pybase64` for a
  SIMD codec; without it the stdlib codec is used and the banner prints a tip.
- `--max-body-bytes` / `DOWNSHIFT_MAX_BODY_BYTES` (default 64 MiB) caps every request body.
  Over the limit is a `413` whose body says the observed size and the limit. There is no
  text-length limit; the body cap covers a `{"text": ...}` request.
- `--max-concurrency` / `DOWNSHIFT_MAX_CONCURRENCY` (default 1): inferences allowed to run at
  once per worker process. ONNX Runtime's intra-op threads still parallelise inside one
  inference. Shown in the `serve` banner.
- `/metadata` includes `limits` (`max_body_bytes`, `max_input_bytes`, `max_concurrency`).
- `downshift --version`.
- `downshift.demo` models (`clean_mlp`, `scatter_include_self_false`, `data_dependent_branch`)
  shipped inside the package, so the README's own commands work right after
  `pip install downshift-server`.
- `downshift.OnnxRuntimeError`, `NumericsReport.notes`.
- `py.typed`, project URLs on PyPI, Python 3.14 in CI.

### Changed

- **Adapters are classes; the registry creates their instances.** The built-in adapter
  modules no longer export module-level singletons (`downshift.adapters.generic.ADAPTER`,
  `downshift.adapters.hf.HF_ADAPTER` and `downshift.adapters.pyg.PYG_ADAPTER` are gone). Use
  `registry.get("generic")`, or construct `GenericAdapter()`, `HFAdapter()` or `PyGAdapter()`
  directly. The Hugging Face repo readers (`load_pretrained`, `load_text_io`, ...) moved from
  `downshift.adapters.hf` to `downshift.hf_repo`, so loading and serving no longer import
  the adapter. The documented way to register a plugin is now to
  point the entry point at the class (`myfamily = "my_pkg.adapter:MyAdapter"`), and the
  registry instantiates it with no arguments. Entry points and `--adapter file.py` specs that
  point at an instance still work.
- **Python 3.12 is now the minimum** (`requires-python = ">=3.12,<3.15"`); 3.11 is no longer
  supported. CI drops the 3.11 leg from the test matrix, and the `floor` job (oldest
  torch/onnx/onnxruntime/onnxscript pins) now runs on 3.12. Ruff targets `py312`.
- **`downshift` only serves models already downloaded onto this machine, and says so
  everywhere.** The accepted set is three kinds of artifact on disk - a `.onnx` file, a
  PyTorch checkpoint (`.pt`/`.pth`/`.bin`/`.ckpt`), and a Hugging Face repo directory,
  recognised by the `config.json` in it - plus an import spec naming a model already
  importable in the process. A bare repo id (`bert-base-uncased`, `org/repo`) is not an
  accepted `MODEL` argument and is rejected with an error pointing at
  `huggingface-cli download`; the `hf` adapter loads with `local_files_only=True`, so no
  model load reaches the network. A `serve` in an air-gapped or egress-restricted
  environment can no longer silently depend on a download at startup. `--help`, the load
  errors, the boot banner and `GET /schema` are all framed in those terms.
- `downshift.export` (the subpackage) is renamed to `downshift.core`, with no compatibility
  shim. `downshift.export(...)` the function (write a `.onnx` and its manifest) is unchanged.
- `torch` floor raised to `2.5` (the dynamo exporter accepting an `ExportedProgram` with
  `report=` is a 2.5 feature); `onnx` floor raised to `1.16`; `onnxscript` floor raised to
  `0.5`. See Fixed above.
- The default tolerance policy now checks bfloat16, then float16, then float64 (only when
  it's the sole floating dtype present), then falls back to float32 - the narrowest
  floating dtype present picks the tolerance, not the widest as the README used to say.
- Verification samples after the first now vary a floating input by tiling or slicing the
  example's own rows and adding noise scaled to the example's own spread, instead of
  drawing pure `torch.randn`. Samples look like plausible inputs instead of unrelated
  noise. Checked this against the fixture corpus: every fixture's verdict, shape
  generalization, and backend stayed the same; only the reported `max_abs_err` moved
  (still comfortably inside tolerance everywhere it was CLEAN before).
- The built-in `hf` and `pyg` adapters' verification samples now draw their sizes from
  torch's global RNG (already seeded and forked per sample by `verify()`) instead of a
  `random.Random(0)` fixed at `prepare()` time, so `--seed` actually reproduces them.
- Verification samples after the first Hugging Face one now vary per-row sequence length
  and zero `attention_mask` beyond it (every row keeps at least one attended position), so
  padding is actually exercised instead of every sample using a full mask.
- When a downshift-generated verification sample (not the caller's own example) makes the
  model raise, the error now says the sample came from downshift's sampler, gives the
  shapes and bounds it was drawn from, and points at `--vary` or a custom adapter, instead
  of suggesting `--dynamic`/`--inputs` as if it were the user's own input.
- `op_types` is a count-descending histogram now, not a flat list: `["Gemm", "Relu", "Gemm"]`
  is `{"Gemm": 2, "Relu": 1}`. Affects `CaptureResult.op_types`, `ExportVerdict.op_types`,
  and so `check --json`, the manifest, and `/metadata`.
- `shape_generalization` is `null` (not `false`) when the baseline sample itself failed,
  since shape generalization was never evaluated in that case; a new
  `shape_generalization_reason` string in `to_dict()` says why. The `check` table's
  `Shape-general` row shows `n/a (baseline fails)`, `no`, or `yes` accordingly
  (`NumericsReport.baseline_failed`).
- A FAILED verdict's `reason` now quotes the first export strategy's exception
  (`strict=False`) instead of the last (`strict=True`), and `unsupported_ops` is mined from
  every strategy tried, not just the one whose message happened to survive.
- `capture()` serialises the ONNX graph to bytes exactly once (`CaptureResult.onnx_bytes`,
  `ExportVerdict.onnx_bytes`); `verify()` and `serve`'s backend selection both consume it,
  and `serve` reuses `verify()`'s own `InferenceSession` when the serving options mean the
  same thing (CPU, default thread counts), instead of building a second session from a
  second serialisation. One `InferenceSession` per default boot instead of two.
- `serve --workers N` now captures and verifies the model exactly once, in the parent
  process, instead of once per worker. When the chosen backend is ONNX Runtime, the parent
  writes the exported graph (and, if it had real example inputs, a `.npz` of them) to a
  temp file and ships them plus the verdict to every worker (`ExportVerdict.from_dict()`,
  `NumericsReport.from_dict()`, `engine.serving_state_from_artifact()`); workers just load
  the graph and warm up. When the backend is torch (DEGRADED, FAILED, `--backend torch`),
  workers still load the model (there is no way around N eager copies) but skip
  capture/verify and take the verdict as given. The startup warning about
  per-worker cost is now printed only in that torch case, since the ONNX Runtime path no
  longer pays it.
- `serve --workers N` with `--intra-op-threads` left at its default now splits the logical
  CPU count across workers (`max(1, cpu_count // N)`) instead of leaving every worker free
  to claim every core, N-fold oversubscription on the flag the README recommends for more
  throughput. Passing `--intra-op-threads` explicitly still wins. The torch backend calls
  `torch.set_num_threads` with the same budget. The banner gets a `Threads` row when
  `--workers` is more than 1.
- `predict`/`predict/graph` are `async def` now. The missing-input check and admission
  happen on the event loop; conversion of the request body, the inference itself, and
  response encoding run in a per-`ServingState` `ThreadPoolExecutor(max_workers=
  max_concurrency)` instead of inline behind a semaphore, so a large JSON body's conversion
  never blocks the loop either. `ServingState.inference_semaphore` is gone, replaced by
  `.executor` and an `.in_flight` counter.
- A `500`'s body now carries `"request_id"` alongside `"detail"`, and every log line
  written while that request was served carries the same id, so "see the server log" has a
  key to search for.
- `serve --backend onnxruntime` on a DEGRADED verdict is now a usage error (exit code 4)
  naming `--force-onnx`, instead of a second warning next to the one `--force-onnx` already
  prints. `--backend onnxruntime --force-onnx` still serves the ONNX graph.
- `build_app(state, ...)` becomes `build_app(state=None, *, loader=None, middleware=(),
  api_key=<DOWNSHIFT_SERVER_API_KEY>, access_log=True)`: pass `state` for the old
  synchronous behaviour, or `loader` for the bind-first behaviour above.
  `run_predict`/`_predict_body` are unchanged.
- **Logging.** Everything goes through Python `logging` into one plain-text sink on stdout:
  the boot banner, the `check`/`export` reports, uvicorn's own startup and error lines,
  `warnings`, and the request line. There are no colours, no box drawing and no JSON format.
  `--log-level` defaults to `warning` for `check`, `export` and `serve`; the banner, the
  reports and the `loading` / `will listen on` / `ready in X s` lines are logged on
  `downshift.report`, which always prints. `--log-level info` adds uvicorn's lines and one
  line per request (`downshift.access`; `/health` and `/ready` are `DEBUG` only, and `4xx`
  and `5xx` are `WARNING`, so they show at the default level); `debug` adds tracebacks.
  With `check --json` or `export --json` the verdict is the only thing on stdout and log
  lines go to stderr. Every line written while serving a request carries its
  `request_id`.
- Every `DOWNSHIFT_*` environment variable now also applies to library use (`app_for()`,
  `ServeOptions()`), not only to the CLI. They are read once, at import time.
- With `--workers N` the parent frees its copy of the model before the workers start.
- **Internals.** The Hugging Face text and embedding pieces live in `adapters/text.py`,
  `adapters/pooling.py` and `adapters/embedding.py`. The CLI is split into `cli/main.py` (commands), `cli/options.py` (typer option types) and
  `cli/runtime.py` (`ServeArgs`, the `--workers` handoff); `ServeArgs` is
  `{load: LoadSpec, options: ServeOptions, ...}`, so a new `serve` option is a typer
  parameter, a `ServeOptions` field and a `_collect_serve_args` parameter. The `serve`
  package is split into `predict.py` and `describe.py` beside `app.py`. New stdlib-only leaf
  modules: `logs.py`, `_imports.py` (`import_object`; `loading.py` re-exports it) and
  `sources.py`. A `Phase` `StrEnum` (`load`, `export`, `verify`, `session`, `warmup`, in
  `core/phase.py`) drives `Boot` timings, `/ready`'s `phase` and the banner.
- `/predict` and `/predict/graph` return `400` only for client-caused problems (bad JSON
  shape/dtype, an input the backend rejects). Server-side faults are now a `500` with the
  fixed body `{"detail": "inference failed on the server; see the server log"}`; the
  exception text is logged, not returned to the client.
- Responses from `/predict` and `/predict/graph` are now serialized by orjson straight from
  the numpy buffers. The API is unchanged; two things on the wire are not:
  - `NaN` and `Inf` outputs serialize as `null`, which is valid JSON, instead of the
    `NaN`/`Infinity` tokens the stdlib encoder emitted. A client that parsed those tokens
    must handle `null`.
  - float32 values print with the shortest decimal that round-trips as float32 (`0.1`, not
    `0.10000000149011612`). Cast back to float32 and the values are bit-identical to before.

### Removed

- The `downshift version` subcommand. Use `downshift --version`.
- The built-in `generic`/`pyg`/`hf` adapters are no longer registered as `downshift.adapters`
  entry points. `downshift.adapters.registry` loads them directly, gated on
  `transformers`/`torch_geometric` already being imported, so discovering adapters for a
  plain PyTorch model no longer imports either.
- The `examples/` directory (seven tutorials as scripts and notebooks, and the notebook
  builder) and the CI `examples` job that ran them. The README, `docs/production.md` and
  `docs/code-docs/` carry inline snippets instead.
- The `rich` dependency: the banner and reports are plain text now.

## 0.2.0 - 2026-09-13

### Fixed

- `requires-python = ">=3.11,<=3.14"` was a PEP 440 trap: `<=3.14` matches only the exact
  `3.14.0` release, so pip refused to install on every real 3.14 patch version. Changed to
  `<3.15`.
- `__version__` had drifted from `pyproject.toml`'s version after a bump, so `downshift
  version`, the `serve` banner, `/metadata`, and export manifests all recorded the wrong
  version.
- `BackendName(str, Enum)` printed as `BackendName.onnxruntime` in the `serve` banner on
  Python 3.11+; it now prints the plain string.
- Dropped the deprecated `typer[all]` extra, which printed an install-time warning.
- The default `--host` is `127.0.0.1`, not a wildcard bind.

### Added

- Custom adapters can be loaded directly from a standalone `.py` file with `--adapter
  path/to/adapter.py[:Class]`, no install or entry point required.
- Loading a locally downloaded Hugging Face repo directory (one containing `config.json`).
- Python 3.13 exercised in the CI and release test matrices (already declared in
  classifiers and `requires-python`).

### Changed

- Manifest dtype names moved from a plain dict to an enum internally; no user-facing change.

## 0.1.0 - 2026-09-12

Initial release.

### Added

- `downshift.check()` / `downshift check`: export a PyTorch model to ONNX in memory via
  `torch.export`, verify its numerics against `k` random samples (varying dynamic axes so
  some samples have shapes the exporter never saw), and return one of four verdicts: CLEAN,
  DEGRADED, FAILED, UNVERIFIED.
  `--json`, `-k/--samples`, `--dynamic`, `--adapter`, `--inputs`.
- `downshift.export()` / `downshift export`: write the `.onnx` artifact plus a
  `.manifest.json` sidecar recording source/artifact checksums, library versions, opset,
  observed weight dtype, and the full verdict. `--fp16`, `--no-verify`.
- `downshift serve`: a FastAPI app that picks a backend (ONNX Runtime or eager PyTorch) from
  the verdict and serves `/predict`, `/predict/graph`, `/health`, `/ready`, and `/metadata`.
  `--backend`, `--force-onnx`, `--reference`, `--middleware`, `--device`, `--warmup`,
  `--workers`.
- Model-family adapters: `generic` (any `nn.Module`), `pyg` (PyTorch Geometric), `hf`
  (Hugging Face encoders), plus a documented `Adapter` protocol for third-party adapters
  registered under the `downshift.adapters` entry-point group.
- Model loading from an import spec (`pkg.module:attr`), a pre-built `.onnx` file, a
  `weights.pt` state dict with `--model-class`, or a Hugging Face hub id.
- `scripts/gen_matrix.py`: a compatibility matrix generated from a fixture corpus in
  `tests/models/`, one fixture per export hazard, published to `docs/compatibility.md` and
  refreshed weekly by CI.
- Seven runnable tutorials under `examples/`, each as both a plain script and a Jupyter
  notebook.
