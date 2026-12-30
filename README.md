# MolDeTr provider

The provider and worker use the shared provider SDK. `make help` lists the build,
test and deployment lanes. Both CPU and CUDA workers use Python 3.14.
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
from model.wire import CenterWindow, ExplicitWindow, InputSelection, PredictionBatch

prepared = prepare_selection(
    session, access,
    context_ref=context,
    selection=InputSelection(
        representation_id=selected_id,
        processing="as_stored",
        frequency_mhz=500.0,
        window=ExplicitWindow(
            ppm_left=8.0, ppm_right=6.0, sampling="linear", padding_before=512,
        ),
    ),
)
batch = PredictionBatch(requests=[prepared.prediction_input])
```

The region request and spectrometer frequency are explicit inputs. Choose a
region that keeps coupled spin systems together. A location request uses the
separate center window:

```python
window=CenterWindow(center_ppm=7.25)
```

This always uses a 6144-point grid at 5.12 points/Hz. For frequency `f` MHz
and requested center `c` ppm, the sample spacing is `1 / (5.12 * f)` ppm and
the actual first and last sample coordinates are `c ± (6143 / 2) / (5.12 * f)`.
Only grid points outside the measured source coverage are zero-filled; all
in-coverage points are interpolated. The center must be within measured source
coverage and at least two grid points must overlap the source.

An explicit interval uses `ExplicitWindow` and the following sampling modes:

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

For explicit linear intervals, the interpreter must also quote the exact Job
request in `evidence.interval_quote`; the quote is checked against the original
Job text before worker dispatch. The interval endpoints remain the interpreter's
semantic selection and are not inferred from the quote.

`make test/unit DOCKER_CONTEXT=<context>` checks preparation against analytic
signals, centered-window boundaries and the existing experimental S10 ROI,
including equality with upstream normalization. It reads only numeric NPZ
members with object loading disabled.
The spectrum is retained in [`tests/fixtures`](tests/fixtures/README.md), with its
source, checksum and CC BY 4.0 attribution.

## Package inputs

The CPU worker and provider pin published `nmr-input`, `provider-core` and
`nmr-diagnostics` through immutable package pages and SHA-256 wheel locks.
Their exact versions are recorded in `builds/{provider,worker-cpu}/pyproject.toml`
and the corresponding `wheelhouse.lock` files.

The CPU worker image also runs the provider/native integration and model tests.
It retains the SDK's `api` extra for those tests, which exercise upload handling
and the real native reader together. The deployed worker retains its existing
network and credential restrictions.

SDK `AnalysisCalls` and `UploadFileSet` own the shared input-call and verified
file contracts. The maintained build and test targets below reproduce the
selected source; local CPU results are recorded below. ProArt runtime
qualification remains open.

For a new checkout run `make hub/setup NETWORK_INTERFACE=YOUR_INTERFACE`,
`make upstream/init`, `make images/acquire` and `make packages/tool`.
Select the network interface, local Docker context, profile and existing
pool outside the checkout when prompted. Replace the example values below.
With a complete pool start at `make build`, which verifies the wheels offline.
For dependency changes use `packages/prepare`, then `packages/lock` or
`packages/stage` followed by `packages/apply STAGE=...` after review.

CUDA uses the same declared targets. Its Python 3.14/current SDK and
input intent requires fresh complete resolution and installed GPU scientific
qualification before activation; historical lock bytes do not establish that proof.

```sh
make packages/acquire PROFILE=worker-cpu DOCKER_CONTEXT=science WHEELHOUSE=/absolute/pool NETWORK_INTERFACE=YOUR_INTERFACE
make build PROFILE=worker-cpu DOCKER_CONTEXT=science WHEELHOUSE=/absolute/pool
make test/unit DOCKER_CONTEXT=science
```

Image builds and dependency operations retain UTC date-first directories under
`tmp/`, with captured inputs, private logs and their actual output receipts.
Build results identify the admitted Bake plan and exact loaded Buildx output;
dependency results retain Wheelhouse responses or the original published lock
hash. Successful output recency orders the profile menu; the configured choices
remain authoritative. Unresolved runs keep their inputs. Cleanup protects the
latest successful output for each operation, engine and profile, unfinished work
and declared dependencies. Other completed inputs expire after seven days;
complete unprotected run directories expire after thirty days. Run
`make tmp/clean` for cleanup, and `make tmp/timer/install` once to install this
checkout's daily user timer. Older layouts remain outside this cleanup's
authority until migrated.

`make test/model DOCKER_CONTEXT=<context>` qualifies the built CPU worker with
the retained checkpoint prepared by `make weights/download` and
`make weights/sanitize`. It fails when the image, checkpoint or receipt is
missing. It runs offline with read-only checkpoint access and needs no API
deployment or credentials. To run the same checks on the built CUDA worker,
select its profile and one GPU explicitly. Set `GPU_UUID` to the chosen UUID
reported by `nvidia-smi`:

```bash
make test/model PROFILE=worker-cuda CANDIDATE_GPU="$GPU_UUID" DOCKER_CONTEXT=science
```

The CUDA service exposes only that GPU as `cuda:0`. The check requires CUDA
availability and model parameters on that device; it never substitutes CPU.

The check compares the public S10 spectrum's three detections against upstream's
published shifts, couplings, linewidths and proton counts. It then requires exact
agreement between direct inference and SDK process results, checks a warm batch
with a failed middle entry, and confirms worker exit and scratch release. The
JSON report includes versions, the prepared checkpoint digest, timings and
predictions. A successful run qualifies that case on its reported device;
broader scientific accuracy requires separate checks.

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
cache expiry and an aggregate retirement allowance. The SDK keeps source files
and writer descriptors in the dedicated reader process. Its independent runner
enforces expiry even if the provider stops, killing and reaping an uncooperative
reader before removing source files;
unconfirmed cleanup is an explicit failure. An uncertain worker outcome prevents
another proposal.
The provider requires no source-cache directory or shared source volume. Its
`interpret` operation uses SDK turns, typed tools and bounded
Upload feedback to list, inspect, correct and prepare a selection. A model window
can hand off only after the original work is confirmed unstarted and settled.
`main.py` now composes SDK `JobService` with an application resource factory. Each
Attempt interprets its Uploads in a dedicated reader scope, retires that scope,
then reserves one shared prediction-batch entry. Completed model failures retain
their original diagnostic occurrence through SDK terminal delivery. Lost or
unverified outcomes stay unresolved.

`deployments/nmr-dapp32-com/` supplies the matching CPU source target for
ProArt: `https://nmr.dapp32.com`, profile `run`, provider `moldetr-pa-a` and
same-origin Upload storage. Select it with `DEPLOYMENT=nmr-dapp32-com`; the
ordinary Make/Compose workflow is unchanged. It uses system API trust and the
existing production interpreter DNS route, with only its own canonical signer
and ordered interpreter directory mounted read-only from
`/home/ra/.local/share/nmr/credentials/nmr.dapp32.com/run/moldetr-pa-a/`.

This production target is source preparation, not a deployed or qualified Mol
service. Before startup, provision the selected images, external checkpoint
volume with the verified checkpoint and adjacent sanitized marker, and admitted
shared API/store/outbox and interpreter routes. No production checkpoint or
model volume is created by this port, no model is downloaded, and CPU policy
values are the existing local baseline rather than a production capacity claim.
CPU deployments use the normal acquisition, build and deployment owners.
Scientific qualification and CUDA work retain their separately stated scope.

`deployments/<name>/config/provider.toml` supplies each CPU deployment's configuration
for `localhost` and `nmr-dapp32-com`.
Startup still requires the external API and shared services described below.
The provider receives only this configuration directory at `/config`, read-only;
signing and interpreter credentials keep their separate grants. Startup and later
reporting reads admit the same regular-file rules and 64 KiB limit. To update
reporting atomically, prepare the replacement inside this directory, preserve the
admitted ownership and permissions, flush the file, replace `provider.toml`, then
flush the directory. New operations read the replacement; existing Sessions keep
their captured settings. Other deployment fields and provider-process logging
thresholds require a controlled restart.

One prediction batch is one scientific operation and captures the current
execution reporting settings when its native analysis starts. Each participant
Session retains its own interpretation, input-reader and output settings.
Different participant policies do not split the batch or change the shared
host's loader. Execution capture may discard diagnostic text that a participant
would otherwise permit; an output policy cannot recover discarded evidence.

The common API service recipe is `compose/provider.yaml`, shared with ChefNMR2.
The localhost provider overlay extends `compose/input.yaml` for the dedicated
CPU reader, using the existing worker recipe and keeping the model runner
outside the source-cache profile. Its separate IPC volume is mounted read-only
at `/run/input-runner` in the provider. Set `input_runner.role = "moldetr"`,
`socket = "/run/input-runner/runner.sock"` and
`lease_file = "/run/input-runner/.owner-session.lock"` to match this wiring.
The image seeds the reader's own IPC directory and owner-only lease; the provider
never receives its source scratch or checkpoints through that volume.

The reader has a 512 MiB private scratch cap and a 2 GiB memory limit. Select
Upload admission and parser working budgets with headroom within those limits;
the filesystem cap does not guarantee every admitted archive fits. The current
parser permits expanded inspection scopes up to 256 MiB. The localhost TOML
supplies bounded Upload/work allowances, a cache deadline, the provider identity
and the selected multiplet offering. Its analysis kind must be registered in the
API before startup; configuration alone grants neither that offering nor store
access. Keep the local API CA at `secrets/localhost/api-ca.pem`. The local private
keys are explicitly provisioned runtime snapshots at
`/home/ra/.local/share/nmr/credentials/nmr.localhost/dev-local/moldetr-fw-a/credential.json`
and `interpreters/provider/openai-chat-completions.d/`, mounted read-only.
The directory holds ordered endpoint TOMLs and their sibling keys. Ancestor
directories belong to the operator with mode `0700`; the mounted endpoint
directory belongs to the operator and provider's mapped group with mode `0750`. The files belong to that UID
and retain owner-only permissions. The API issuer originals remain separate.
`make up` neither copies keys nor rotates them. Signing-key rotation requires
API issuance, explicit installation and provider recreation, followed by a
signed check. An ordinary `make up` does not force that recreation. Review
pending outbox use before retiring the old credential.
The shared API proxy must be running with the configured authority admitted,
and the outbox must be running.
Store access uses that proxy too; the provider has no network interface.
The local provider allows ten minutes for graceful shutdown across interpreter,
input, model and API/delivery retirement. This is separate from the five-minute
source-cache deadline; unresolved delivery can still exceed the shutdown grace.

Image builds, `make up` and `make down` hold an exclusive lease on this checkout.
Existing containers must match this checkout
and project. Up also admits the exact selected provider image's mounted API key,
ordered interpreter keys and static SDK settings before signalling the incumbent.
This does not enter application resources or load models. On 2026-12-02,
revision `e3aacb3` was deployed to `localhost` on fw's rootless `science` engine
with nmr-input 0.2.5 and provider-core 0.12.3. All 77 installed provider/input
checks passed. The API accepted a fresh signed Hello at 19:36:27 UTC; the four
containers had zero restarts at acceptance. Provider credential mounts are
read-only; workers receive no credentials or GPU grants.

Scientific package versions were unchanged. The resolver also updated filelock
4.2.4 to 4.3.2 and MarkupSafe 3.0.3 to 3.0.4. This dependency update did not rerun
the earlier real-model qualification. No live API Jobs were submitted; ProArt
runtime qualification remains open.

Both actions send SIGTERM to the exact provider and wait for a clean SDK exit
without forcing it. `make down DEPLOYMENT=localhost DOCKER_CONTEXT=science` then
stops the selected graph and preserves named volumes. Unconfirmed retirement
leaves workers intact; unresolved work can keep the command waiting. A later
startup failure preserves its actual state for status/log inspection and does
not trigger an inferred rollback. Container startup does not prove API acceptance.

Before stopping any service, `make up` checks the selected provider configuration
and reader image against the rendered scratch and memory limits. Supply
`input.working_bytes` as explicit parser/work headroom. Retained Upload bytes,
the installed parser's staging allowance and that headroom must fit both limits.
Missing policy or an insufficient limit refuses the operation before shutdown;
this check does not predict model memory use or arbitrary archive expansion.

For adapter changes, update `make/deploy.sh` and `make/deployment.py` together.
The internal `prepare` step plans configuration and capacity from one Compose
render. Only an explicit `null` capacity projection produces `inputs/native.skip`.
Otherwise the native reader must confirm capacity before the config check.

Deployment preflights run offline through the released SDK worker owner, with
captured request files and only the configuration's read-only file grants.
They do not mount persistent runtime volumes. The Bash caller joins their
cleanup before stopping the provider, and records the operation under dated
`tmp/*_deployment` directories. A known preflight refusal produces a failed
record; missing retirement evidence or an interrupted Compose mutation remains
unfinished. In particular, failure during the native-owner handoff cannot yet
distinguish no dispatch from an unconfirmed child operation. Such a record does
not establish that work is still running and is not automatically settled by a
later container census.

Configure the shared API, interpreter, model, batch, execution and service
sections, including:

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
  allowances. Start that runner with `--source-cache`; its Linux x86-64 worker
  permits threads and refuses process creation. It must have the scientific
  input dependencies. Keep the resident prediction runner outside this profile.
- `input_execution`: SDK process-host, operation and resource settings for that
  reader. It must use the process backend.
- `input`: supply `cache_seconds`, `maximum_feedback_bytes` and `working_bytes`.
  The application derives the aggregate teardown reserve from reader, API and
  store retirement allowances, with the native session allowance reserved for the final
  source-close acknowledgement. This is graceful-close headroom; the independent
  runner owns the fixed removal deadline. The interpreter stops admission before
  the aggregate reserve begins.
  `cache_seconds` must leave a work interval beyond that aggregate reserve;
  the SDK refuses opening a workspace when no such interval remains.
- `input.limits`: explicit SDK UploadLimits fields `per_source_bytes`,
  `total_bytes`, `requests` and `seconds`; acquisition does not renew them.
- `upload_store`: explicit `origin`, `exchange_seconds` and
  `retirement_seconds`, with `ca_file` when private trust is needed and
  `proxy_socket` when the store uses a delegated transport. API and
  store exchanges have separate owners from Attempt observation and delivery.

The source-cache runner enforces its lease independently of the provider. Runner
or host death still requires lifecycle-scoped storage removal by deployment;
a persistent Docker volume alone does not establish that guarantee. No deployed
cache-lifetime guarantee is claimed here.
Production uses `restart: unless-stopped` for the provider and both workers.
Docker restarts the entire input worker with a fresh `/run/runner-scratch`
tmpfs. Never restart just the reader process inside the existing filesystem.
If scratch survives a restart, replace the container before resuming work.

Host operation records, output suggestions and cleanup use the verified archive
selected by [hub/release.json](hub/release.json). The existing
daily cleanup timer invokes that archived owner; runtime SDK locks are separate.
`make test/operator` requires the Docker Compose CLI and util-linux `script`;
its deployment parsing does not contact a Docker engine.

The selected host archive also owns checkpoint download orchestration, the captured
worker-grant projection and the acquisition CLI. `make weights/download` and
dependency acquisition call those released helpers directly. The local copies
are removed. Host-source updates and runtime SDK wheel upgrades use separate
release pins; changing the host pin does not update running providers.
