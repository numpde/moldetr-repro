# MolDeTr provider

The provider and worker use the shared provider SDK. `make help` lists the build,
test and deployment lanes. The CPU worker uses Python 3.14; CUDA uses Python 3.12.
Each role has a complete Wheelhouse lock under `builds/`.

## Scientific input boundary

`nmr-input` owns source access, discovery, exact selection and scientific decoding.
[`model/input.py`](model/input.py) owns the conversion into a MolDeTr
`PredictionRequest`. Run it in the scientific environment, where the shared
package and scientific libraries are installed. Preserve its `provenance` beside
the prediction and pass its `prediction_input` into the existing `PredictionBatch` path.
The provider's array-based request contract stays available.

Create an `InputSession` and `SourceAccess`, discover the uploaded bytes, and let
the caller select an exact representation. Then call:

```python
from model.input import prepare_selection
from model.wire import InputSelection, PredictionBatch

prepared = prepare_selection(
    session, access,
    context_ref=context,
    selection=InputSelection(
        representation_id=selected_id,
        processing="as_stored",
        ppm_left=8.0, ppm_right=6.0, frequency_mhz=500.0,
        sampling="linear", padding_before=512,
    ),
)
batch = PredictionBatch(requests=[prepared.prediction_input])
```

The region and spectrometer frequency are explicit inputs. Choose a region that
keeps coupled spin systems together. Sampling modes are:

- `linear`: interpolate a fully covered region of at most 1200 Hz at 5.12
  points/Hz. It uses `round(width_hz * 5.12)` samples starting at the high-ppm
  bound; the lower bound is excluded. Leading padding is explicit, and trailing
  zeros fill the remaining space to 6144 points. Calibration includes both.
- `as_stored`: preserve an existing uniform 6144-point spectrum. Supply its exact
  axis bounds and `padding_before=0`. Its measured sampling density and amplitudes
  pass through unchanged. Upstream validation reports off-grid sampling.

`processing` is the independent shared-package choice: `as_stored` for processed
spectra or `auto` for supported FIDs. Magnitude output is rejected because
MolDeTr expects real absorption data. Noise injection and min-max normalization
remain in the upstream model implementation.

`make test/unit DOCKER_CONTEXT=<context>` checks preparation against an analytic
signal and the existing experimental S10 ROI, including equality with upstream
normalization. It reads only numeric NPZ members with object loading disabled.
The spectrum is retained in [`tests/fixtures`](tests/fixtures/README.md), with its
source, checksum and CC BY 4.0 attribution.

## Package inputs

The CPU worker pins published `nmr-input` 0.2.3, `provider-core` 0.10.0 and
`nmr-diagnostics` 0.1.1 through immutable package pages and SHA-256 wheel locks;
the provider pins the same shared releases.

SDK `AnalysisCalls` and `UploadFileSet` own the shared input-call and verified
file contracts. The migration's exact-wheel qualification is retained under
`tmp/qualification/sdk010/`.
Wheelhouse 0.2.1 owns metadata-only resolution and verifies cached wheels before
offline installation. `make lock` refreshes a profile's complete dependency lock
without downloading wheel payloads. CUDA release adoption remains deferred; its
declaration and lock retain their earlier candidate inputs.

```sh
make build PROFILE=worker-cpu DOCKER_CONTEXT=<context> WHEELHOUSE=<pool>
make test/unit DOCKER_CONTEXT=<context>
```

`make test/model DOCKER_CONTEXT=<context>` qualifies the built CPU worker with
the retained checkpoint prepared by `make weights/download` and
`make weights/sanitize`. It fails when the image, checkpoint or receipt is
missing. It runs offline with read-only checkpoint access and needs no API
deployment or credentials.

The check compares the public S10 spectrum's three detections against upstream's
published shifts, couplings, linewidths and proton counts. It then requires exact
agreement between direct inference and SDK process results, checks a warm batch
with a failed middle entry, and confirms worker exit and scratch release. The
JSON report includes versions, the prepared checkpoint digest, timings and
predictions. This qualifies that CPU case; CUDA execution and broader scientific
accuracy require their own checks.

`containers/provider/job_input.py` connects SDK `JobUploads` and `UploadWorkspace`
to one dedicated input-reader analysis per Job, independently of the resident
prediction host. SDK `AnalysisCalls` owns serial typed calls, result release,
confirmed start-deadline refusal and reader settlement. `UploadFileSet` carries
only the workspace's current selected receipts and original Upload byte limits;
the worker uses its verified read operation. The adapter refreshes membership,
reuses receipts for
unchanged Uploads, and retains inspected representation identities across input
corrections. Preparation records the interpreter's stated frequency and region evidence
alongside source hashes and processing facts. The caller supplies an absolute
cache expiry and separate file and aggregate retirement allowances. The SDK
automatically seals access and stops readers before removing source files;
unconfirmed cleanup is an explicit failure. An uncertain worker outcome prevents
another proposal.
Composition must provide a private workspace visible to the worker at the same
absolute path. Its `interpret` operation uses SDK turns, typed tools and bounded
Upload feedback to list, inspect, correct and prepare a selection. A model window
can hand off only after the original work is confirmed unstarted and settled.
`main.py` now composes SDK `JobService` with an application resource factory. Each
Attempt interprets its Uploads in a dedicated reader scope, retires that scope,
then reserves one shared prediction-batch entry. Completed model failures retain
their original diagnostic occurrence through SDK terminal delivery. Lost or
unverified outcomes stay unresolved.

Runtime configuration and deployment remain outstanding. In addition to the
shared API, interpreter, model, batch, execution and service sections, supply:

- `service.maximum_preparations = 1` for the single serial input runner.
- `service.policy`: explicit SDK pacing fields `feed_seconds`, `hello_seconds`,
  `observation_seconds`, `drain_retry_seconds` and `settle_seconds`.
  Supply `service.allowed_job_states` and separate `service.delivery_retry`
  fields `initial_seconds`/`max_seconds`; observation recovery uses
  `gap_seconds`/`backoff_max_seconds`, and condition recovery uses
  `window_seconds`/`backoff_max_seconds`, in their respective service tables.
  Shutdown retains the existing shared admission/execution stop event and Hello
  failure stops the service. MolDeTr's readiness callback supplies the current
  interpreter cooldown to the SDK before START; it starts no polling loop.
- `input_runner`: a separate SDK runner socket/lease and startup/retirement
  allowances. Its CPU worker must have the scientific input dependencies.
- `input_execution`: SDK process-host, operation and resource settings for that
  reader. It must use the process backend.
- `input.directory`: a private, absolute source-cache root visible at the same
  path in provider and input worker. Supply `cache_seconds`,
  `file_retirement_seconds`, `filesystem_retirement_seconds` and
  `maximum_feedback_bytes` in the same section. The application derives the
  aggregate teardown reserve from native, API, store, file and filesystem
  allowances; the interpreter stops admission before that reserve begins.
  `cache_seconds` must leave a work interval beyond that aggregate reserve;
  the SDK refuses opening a workspace when no such interval remains.
- `input.limits`: explicit SDK UploadLimits fields `per_source_bytes`,
  `total_bytes`, `requests` and `seconds`; acquisition does not renew them.
- `upload_store`: explicit `origin`, `exchange_seconds` and
  `retirement_seconds`, with `ca_file` when private trust is needed and
  `proxy_socket` when the store uses a delegated transport. API and
  store exchanges have separate owners from Attempt observation and delivery.

The in-process workspace deadline covers a running provider. Strict expiry after
provider death requires an externally supervised bounded storage/lifetime owner
for the shared source cache. A persistent Docker volume alone does not establish
that guarantee. No deployment or post-crash cache-lifetime qualification is
claimed here.
