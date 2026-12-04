"""Keep downloaded Upload copies while a Job can inspect or prepare their spectra.

Composition supplies JobUploads with its API/store authority and budgets, and
a started SDK contribution whose runner owns the source-cache lifetime. This
owner borrows that contribution. Retirement closes this
Job's analysis and source workspace; the SDK may retire the native host when
its readers do not settle. Composition must isolate it from unrelated work.

Each worker call opens the downloaded copies and verifies a snapshot in memory
before parsing. A cancelled waiter does not establish that those reads happened.
The SDK confirms reader retirement before the workspace deletes its files.
The worker's parser scratch has a separate, per-call lifetime.
"""

import asyncio
import pathlib
import tomllib
from dataclasses import asdict, dataclass

from nmr_diagnostics import DiagnosticSnapshot, Sensitive, Sensitivity
from provider_core.conversation import ToolRejected
from provider_core.failure_collection import FailureCollector
from provider_core.hosting import StartDeadlineExpired
from provider_core.analysis_calls import AnalysisCalls
from provider_core.attempt_record import AcknowledgedAttempt
from provider_core.diagnostic_reporting import AttemptDiagnostic, ReportingSettings
from provider_core.type_requirements import require_type
from provider_core.uploads import UploadInputRejected
from provider_core.upload_workspace import UploadWorkspace
from provider_core.validation.errors import ValueRejected

if __package__:
    from model.binding import InputReader

    from model.wire import (
        CenterWindow,
        ExplicitWindow,
        InspectionRequest,
        InputSelection,
        PreparationRequest,
        PreparedInput,
    )
else:
    from binding import InputReader
    from wire import CenterWindow, ExplicitWindow, InspectionRequest, InputSelection, PreparationRequest, PreparedInput


@dataclass(frozen=True)
class SelectionEvidence:
    """Stated reasons and any exact interval quote, retained in provenance.

    The interpreter adapter checks an interval quote occurs in the original Job
    text. The remaining rationale records model reasoning, not independent proof.
    """

    frequency: str
    region: str
    interval_quote: str | None = None


class JobInput:
    """Serialize source selection; keep one SDK analysis across corrections.

    Call open before inspection. After any interrupted or operationally failed
    worker call, retire this owner before starting another input session; only
    confirmed input rejection permits another proposal. Failed retirement keeps
    source files owned and can be joined again with retire.
    """

    def __init__(
        self,
        *,
        acknowledged: AcknowledgedAttempt,
        reporting: ReportingSettings,
        diagnostic_secrets: tuple[str, ...],
        uploads,
        host,
        contribution,
        operation_policy,
        retirement_seconds,
        expires_at,
    ) -> None:
        require_type(acknowledged, AcknowledgedAttempt)
        require_type(reporting, ReportingSettings)

        if not (uploads.job_ref == acknowledged.start.input.job_ref):
            raise ValueError('Cannot bind input diagnostics: the Upload owner belongs to another Job.')

        self.acknowledged = acknowledged
        self.reporting = reporting
        self.diagnostic_secrets = diagnostic_secrets
        self._input_diagnostics: tuple[AttemptDiagnostic, ...] = ()
        self.uploads = uploads

        self.calls = AnalysisCalls(
            host=host,
            contribution=contribution,
            operation_policy=operation_policy,
            reporting=reporting
        )

        self.workspace = UploadWorkspace(
            self.calls.source_workspace(expires_at=expires_at),
            uploads=uploads,
            retirement_seconds=retirement_seconds,
            retire_readers=self.calls.close,
        )

        self._inspected_membership = None
        self._inspection_failure = None
        self._representations = {}
        self._serial = asyncio.Lock()
        self._opened = False
        self._retiring = False

    async def open(self):
        async with self._serial:
            if not ((not self._opened) and (not self._retiring)):
                raise RuntimeError(f'Cannot open this Job input session again: {self._opened=}, {self._retiring=}')

            try:
                await self.workspace.open()
                await self.workspace.inspect()
            except BaseException as original:
                self._retiring = True

                try:
                    await self.workspace.retire()
                except BaseException as cleanup:
                    raise BaseExceptionGroup('Job input startup and retirement failed', [original, cleanup]) from None

                raise

            self._opened = True

        return self.members

    @property
    def members(self):
        return self.workspace.membership

    @property
    def input_diagnostics(self) -> tuple[AttemptDiagnostic, ...]:
        """Retain admitted input failures after their source readers retire."""

        return self._input_diagnostics

    def _require_open(self):
        self.workspace.require_available()

        if not ((self.members is not None) and (not self._retiring)):
            raise RuntimeError(f'Cannot select input outside an open Job input session: {self.calls=}, {self._retiring=}')

        if not (self._inspection_failure is None):
            raise self._inspection_failure

    async def _refresh(self):
        await self.workspace.inspect()
        self._check_membership()

    def _check_membership(self, *, cause=None):
        current = self.members

        if self._inspected_membership is not None:
            previous = {member.upload_ref: member for member in self._inspected_membership.members}
            present = {member.upload_ref: member for member in current.members}

            if not (present == previous):
                self._representations.clear()
                self._inspected_membership = None

                raise ToolRejected(
                    t'The Job Uploads changed; inspect the current Upload list again. {len(previous)=}, {len(present)=}.'
                ) from cause

    def _sources(self, upload_refs):
        return self.workspace.selection(upload_refs)

    async def inspect_uploads(self, *, require_execution):
        async with self._serial:
            self._require_open()
            require_execution()
            await self._refresh()

            return self.members

    async def inspect_source(self, upload_ref, *, member=None, require_execution, start_not_after=None):
        async with self._serial:
            self._require_open()
            require_execution()
            await self._refresh()
            require_execution()

            try:
                await self.workspace.acquire(upload_ref)
            except UploadInputRejected as error:
                if not (error.cleanup_failures == ()):
                    raise

                self._check_membership(cause=error)

                raise ToolRejected(
                    t'The Upload selection is unavailable; inspect the current Job Uploads and select a readable source.'
                ) from error

            inventory_result = await self._invoke(
                InputReader.inspect_source,
                InspectionRequest(self._sources({upload_ref}), upload_ref, member),
                require_execution,
                start_not_after=start_not_after,
            )

            observed_sources = [
                source
                for representation in inventory_result.representations
                for source in representation.sources
            ]

            observed_sources.extend(issue.source for issue in inventory_result.issues)

            if not all((source.upload_ref == upload_ref) for source in observed_sources):
                requested_upload = Sensitive(upload_ref, Sensitivity.OPERATOR)
                observed_uploads = Sensitive({source.upload_ref for source in observed_sources}, Sensitivity.OPERATOR)

                self._inspection_failure = ValueRejected(
                    t'Cannot use this inspection: its source references include another Upload; {requested_upload=}, {observed_uploads=}.'
                )

                raise self._inspection_failure

            self._inspected_membership = self.members

            for representation in inventory_result.representations:
                self._representations[representation.id] = {source.upload_ref for source in representation.sources}

            return inventory_result

    async def prepare_input(
        self,
        selection: InputSelection,
        *,
        evidence: SelectionEvidence,
        require_execution,
        start_not_after=None
    ):
        async with self._serial:
            self._require_open()
            require_execution()
            await self._refresh()

            if not (selection.representation_id in self._representations):
                raise ToolRejected(t'Inspect the representation in this Job input session before selecting it; {len(self._representations)=} choices are available.')

            frequency_present = bool(evidence.frequency.strip())
            region_present = bool(evidence.region.strip())

            if not (frequency_present and region_present):
                raise ToolRejected(t'Record the evidence for the spectrometer frequency and selected region; {frequency_present=}, {region_present=}.')

            prepared = await self._invoke(
                InputReader.prepare_input,
                PreparationRequest(self._sources(self._representations[selection.representation_id]), selection),
                require_execution,
                start_not_after=start_not_after,
            )

            match prepared.outcome:
                case DiagnosticSnapshot() as diagnostic:
                    # The refreshed membership and inspected representation select
                    # the exact current-Job sources consumed by this worker call.
                    source = AttemptDiagnostic(
                        self.acknowledged,
                        diagnostic,
                        reporting=self.reporting,
                        diagnostic_secrets=self.diagnostic_secrets,
                    )

                    self._input_diagnostics += (source,)

                    raise source.tool_rejection(self.acknowledged)
                case PreparedInput() as prepared_input:
                    prepared_input.provenance['selection_evidence'] = asdict(evidence)

                    return prepared_input

    async def _invoke(self, method, scientific_input, require_execution, *, start_not_after=None):
        def require_reader():
            require_execution()
            self.workspace.require_available(selection=scientific_input.sources)

        try:
            return await self.calls.invoke(
                method=method,
                scientific_input=scientific_input,
                require_execution=require_reader,
                start_not_after=start_not_after,
            )
        except StartDeadlineExpired as error:
            if not (self.calls.last_call_start_deadline_expired):
                raise

            from provider_core.interpreter import ModelWindowExpired

            raise ModelWindowExpired() from error

    async def retire(self):
        self._retiring = True

        failures = FailureCollector(message='MolDeTr input retirement and unobserved work failed')

        with failures.capture():
            async with self._serial:
                await self.workspace.retire()

        unreported = self.calls.unreported_failure

        if unreported is not None:
            with failures.capture():
                raise unreported

        failures.raise_if_any()


@dataclass
class ListUploads:
    """List the current Job's Uploads without accepting extra arguments."""


@dataclass
class InputProposal:
    """The inspected selection and the interpreter's stated evidence."""

    selection: InputSelection
    evidence: SelectionEvidence


@dataclass
class InterpretationProblem:
    """An unverified model explanation, retained by the SDK interpreter."""

    explanation: str


async def interpret(
    interpreter,
    source,
    *,
    inputs,
    not_after,
    maximum_feedback_bytes,
    diagnostic_secrets,
    require_execution,
    reporting
):
    """Use SDK turns and typed tools to establish one calibrated input.

    The caller owns the opened JobInput and interpreter lifetimes. Only a
    verified preparation finishes interpretation; operational source failures
    leave that owner responsible for settling and retiring its original work.
    """
    from nmr_input.inspection import Inventory
    from nmr_input.refs import SourceRef
    from provider_core.conversation import ToolFinished, ToolReply
    from provider_core.input_tool import InputToolDefinition
    from provider_core.interpreter import ModelReportedInterpretationProblem, ModelWindowExpired
    from provider_core.model_feedback import ModelFeedbackBudgetExceeded, UploadDiagnostic, UploadFeedback
    from provider_core.payload import JsonDataclassCodec, PayloadRejected
    from provider_core.validation.upstream.nmr.v1.upload_response import UploadSet

    prompts = pathlib.Path(__file__).with_name('prompts')
    prompt = (prompts / 'interpreter.md').read_text(encoding='utf-8')
    descriptions = tomllib.loads((prompts / 'tools.toml').read_text(encoding='utf-8'))

    definitions = {
        tool.name: tool
        for tool in (
            InputToolDefinition(
                name='list_uploads',
                description=descriptions['list_uploads'],
                codec=JsonDataclassCodec.for_type(ListUploads),
            ),
            InputToolDefinition(
                name='inspect_source',
                description=descriptions['inspect_source'],
                codec=JsonDataclassCodec.for_type(SourceRef),
            ),
            InputToolDefinition(
                name='prepare_input',
                description=descriptions['prepare_input'],
                codec=JsonDataclassCodec.for_type(InputProposal),
            ),
            InputToolDefinition(
                name='report_interpretation_problem',
                description=descriptions['report_interpretation_problem'],
                codec=JsonDataclassCodec.for_type(InterpretationProblem),
            ),
        )
    }

    async def dispatch(name, arguments, *, not_after):
        def require_current_window():
            require_execution()

            if not (asyncio.get_running_loop().time() < not_after):
                raise ModelWindowExpired()

        require_current_window()

        try:
            proposal = definitions[name].decode(name=name, arguments=arguments)
        except PayloadRejected as error:
            raise ToolRejected(error, diagnostic_secrets=diagnostic_secrets) from error

        match proposal:
            case InterpretationProblem():
                raise ModelReportedInterpretationProblem(model_summary=proposal.explanation)
            case InputProposal():
                if (
                    isinstance(proposal.selection.window, ExplicitWindow) and
                    (
                        proposal.selection.window.sampling == 'linear'
                    )
                ):
                    quoted_interval = proposal.evidence.interval_quote

                    if not ((quoted_interval is not None) and quoted_interval and (quoted_interval in source)):
                        raise ToolRejected('For an explicit ppm interval, quote the exact interval request in evidence.interval_quote.')

                prepared_input = await inputs.prepare_input(
                    proposal.selection,
                    evidence=proposal.evidence,
                    require_execution=require_current_window,
                    start_not_after=not_after,
                )

                return ToolFinished(prepared_input)
            case ListUploads():
                observation = await inputs.inspect_uploads(require_execution=require_current_window)
                codec = JsonDataclassCodec.for_type(UploadSet)
                sources = [member.upload_ref for member in observation.members]
                diagnostics = ()
            case SourceRef():
                observation = await inputs.inspect_source(
                    proposal.upload_ref,
                    member=proposal.member,
                    require_execution=require_current_window,
                    start_not_after=not_after,
                )

                codec = JsonDataclassCodec.for_type(Inventory)

                sources = [
                    source.upload_ref
                    for representation in observation.representations
                    for source in representation.sources
                ]

                sources.extend(issue.source.upload_ref for issue in observation.issues)

                diagnostics = [
                    UploadDiagnostic(issue.source.upload_ref, issue.diagnostic)
                    for issue in observation.issues
                ]

        require_current_window()

        feedback = UploadFeedback(
            job_ref=inputs.uploads.job_ref,
            uploads=inputs.members,
            maximum_bytes=maximum_feedback_bytes,
            secrets=diagnostic_secrets,
            reporting=reporting,
        )

        try:
            return ToolReply(
                feedback.encode(codec=codec, value=observation, sources=tuple(sources), diagnostics=tuple(diagnostics))
            )
        except ModelFeedbackBudgetExceeded as error:
            raise ToolRejected(error, diagnostic_secrets=diagnostic_secrets) from error

    require_execution()

    interpretation = await interpreter.run(
        messages=[{'role': 'system', 'content': prompt}, {'role': 'user', 'content': source}],
        tools=[
            tool.definition
            for tool in definitions.values()
        ],
        dispatch=dispatch,
        not_after=not_after,
    )

    return interpretation.value
