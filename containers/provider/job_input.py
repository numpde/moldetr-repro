"""Keep downloaded Upload copies while a Job can inspect or prepare their spectra.

Composition supplies JobUploads with its API/store authority and budgets, and
a started SDK contribution whose worker can read the workspace at the same
absolute path. This owner borrows that contribution. Retirement closes this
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
from provider_core.hosting import DispatchState, NotAdmitted, ResourceState, ResultConsumption, StartDeadlineExpired
from provider_core.scientific_call import AdmissionRejected
from provider_core.submission import Submission
from provider_core.upload_workspace import UploadWorkspace
from provider_core.validation.errors import ValueRejected

if __package__:
    from model.binding import InputReader
    from model.wire import InspectionRequest, InputSelection, PreparationRequest, PreparedInput, UploadSources
else:
    from binding import InputReader
    from wire import InspectionRequest, InputSelection, PreparationRequest, PreparedInput, UploadSources


@dataclass(frozen=True)
class SelectionEvidence:
    """Caller-reviewed reasons for the frequency and region, retained in provenance.

    The interpreter adapter establishes these from Job instructions and inspected
    facts. Recording text here does not independently verify that reasoning.
    """

    frequency: str
    region: str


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
        uploads,
        directory,
        host,
        contribution,
        operation_policy,
        maximum_bytes,
        maximum_total_bytes,
        retirement_seconds,
        file_retirement_seconds,
        expires_at
    ):
        self.uploads = uploads
        self.host = host
        self.contribution = contribution
        self.operation_policy = operation_policy
        self.maximum_bytes = maximum_bytes
        self.maximum_total_bytes = maximum_total_bytes

        self.workspace = UploadWorkspace(
            directory,
            uploads=uploads,
            retirement_seconds=retirement_seconds,
            file_retirement_seconds=file_retirement_seconds,
            expires_at=expires_at,
            retire_readers=self._close_input_analysis,
        )

        self.members = None
        self.analysis = None
        self.submission = None
        self._representations = {}
        self._selected_members = {}
        self._serial = asyncio.Lock()
        self._retiring = False
        self._unresolved = False

    async def open(self):
        async with self._serial:
            if not ((self.analysis is None) and (not self._retiring)):
                raise RuntimeError(f'Cannot open this Job input session again: {self.analysis is None=}, {self._retiring=}')

            try:
                self.workspace.open()
                self.analysis = self.host.open_analysis(allocations=frozenset({self.contribution.allocation}))
                self.members = await self.workspace.inspect()
            except BaseException as original:
                self._retiring = True

                try:
                    await self.workspace.retire()
                except BaseException as cleanup:
                    raise BaseExceptionGroup('Job input startup and retirement failed', [original, cleanup]) from None

                raise

        return self.members

    def _require_open(self):
        self.workspace.require_available()

        if not ((self.analysis is not None) and (self.members is not None) and (not self._retiring) and (not self._unresolved)):
            raise RuntimeError(f'Cannot select input outside an open, settled Job input session: {self.analysis is None=}, {self._retiring=}, {self._unresolved=}')

    async def _refresh(self):
        current = await self.workspace.inspect()
        previous = {member.upload_ref: member for member in self.members.members}
        present = {member.upload_ref: member for member in current.members}
        self.members = current

        if not (present == previous):
            self._representations.clear()
            self._selected_members.clear()
            raise ToolRejected(t'The Job Uploads changed; inspect the current Upload list again. {len(previous)=}, {len(present)=}.')

    def _sources(self, upload_refs):
        current = {member.upload_ref: member for member in self.members.members}

        receipts = {
            ref: receipt for (ref, receipt) in self.workspace.receipts.items()
            if (ref in upload_refs) and (current.get(ref) == self._selected_members.get(ref))
        }

        return UploadSources(
            self.uploads.job_ref,
            str(self.workspace.directory),
            receipts,
            self.maximum_bytes,
            self.maximum_total_bytes,
        )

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
            selected = next((candidate for candidate in self.members.members if candidate.upload_ref == upload_ref), None)

            if not (selected is not None):
                raise ToolRejected(t'Choose an Upload in the current Job Upload list; {upload_ref=} is absent.')

            if (upload_ref not in self.workspace.receipts) or (self._selected_members.get(upload_ref) != selected):
                require_execution()
                await self.workspace.acquire(upload_ref)
                self._selected_members[upload_ref] = selected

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
                self._unresolved = True

                requested_upload = Sensitive(upload_ref, Sensitivity.OPERATOR)
                observed_uploads = Sensitive({source.upload_ref for source in observed_sources}, Sensitivity.OPERATOR)

                raise ValueRejected(t'Cannot use this inspection: its source references include another Upload; {requested_upload=}, {observed_uploads=}.')

            for representation in inventory_result.representations:
                self._representations[representation.id] = {
                    source.upload_ref for source in representation.sources
                }

            return inventory_result

    async def prepare_input(self, selection: InputSelection, *, evidence: SelectionEvidence, require_execution, start_not_after=None):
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
                    # A worker snapshot grants no source or input disclosure authority.
                    raise ToolRejected(diagnostic)
                case PreparedInput() as prepared_input:
                    prepared_input.provenance['selection_evidence'] = asdict(evidence)

                    return prepared_input

    async def _invoke(self, method, scientific_input, require_execution, *, start_not_after=None):
        call = self.contribution.call(method=method)

        self.submission = Submission.from_call(
            analysis_executor=self.analysis,
            call_binding=call,
            scientific_input=scientific_input,
            states={},
            reservation_ref=self.analysis.reservation(allocation=self.contribution.allocation),
            operation_policy=self.operation_policy,
            start_not_after=start_not_after,
        )

        require_execution()
        self.workspace.require_available()
        self._unresolved = True

        try:
            operation = self.submission.submit()
        except StartDeadlineExpired as error:
            if not (self.submission.operation is None):
                raise

            from provider_core.interpreter import ModelWindowExpired

            self._unresolved = False

            raise ModelWindowExpired() from error

        match operation:
            case NotAdmitted() as refusal:
                self._unresolved = False

                raise AdmissionRejected(refusal)

        observation = await self.submission.wait()

        if (
            observation.finished and
            (observation.dispatch is DispatchState.NOT_STARTED) and
            (observation.resources is ResourceState.RELEASED) and
            (len(observation.failures) == 1)
        ):
            (failure,) = observation.failures

            match (failure.phase, failure.cause):
                case ('start', StartDeadlineExpired() as error):
                    from provider_core.interpreter import ModelWindowExpired

                    self._unresolved = False

                    raise ModelWindowExpired() from error

        result_ref = observation.require_result()

        decoded = None

        async def receive(payload):
            nonlocal decoded
            decoded = call.result_codec.decode(payload)

        async with ResultConsumption(operation=operation, result=result_ref, receive=receive) as consumption:
            await consumption.consume()

        self._unresolved = False

        return decoded

    async def _close_input_analysis(self, *, deadline):
        self._retiring = True

        if self.analysis is not None:
            await self.host.retire_readers(analysis=self.analysis, deadline=deadline)

    async def retire(self):
        self._retiring = True

        async with self._serial:
            await self.workspace.retire()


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


async def interpret(interpreter, source, *, inputs, not_after, maximum_feedback_bytes, diagnostic_secrets, require_execution):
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
            InputToolDefinition(name='list_uploads', description=descriptions['list_uploads'], codec=JsonDataclassCodec.for_type(ListUploads)),
            InputToolDefinition(name='inspect_source', description=descriptions['inspect_source'], codec=JsonDataclassCodec.for_type(SourceRef)),
            InputToolDefinition(name='prepare_input', description=descriptions['prepare_input'], codec=JsonDataclassCodec.for_type(InputProposal)),
            InputToolDefinition(name='report_interpretation_problem', description=descriptions['report_interpretation_problem'], codec=JsonDataclassCodec.for_type(InterpretationProblem)),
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
            raise ToolRejected(error) from error

        match proposal:
            case InterpretationProblem():
                raise ModelReportedInterpretationProblem(model_summary=proposal.explanation)
            case InputProposal():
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
                sources = [source.upload_ref for representation in observation.representations for source in representation.sources]

                sources.extend(issue.source.upload_ref for issue in observation.issues)
                diagnostics = [UploadDiagnostic(issue.source.upload_ref, issue.diagnostic) for issue in observation.issues]

        require_current_window()

        feedback = UploadFeedback(
            job_ref=inputs.uploads.job_ref,
            uploads=inputs.members,
            maximum_bytes=maximum_feedback_bytes,
            secrets=diagnostic_secrets,
        )

        try:
            return ToolReply(feedback.encode(codec=codec, value=observation, sources=tuple(sources), diagnostics=tuple(diagnostics)))
        except ModelFeedbackBudgetExceeded as error:
            raise ToolRejected(error) from error

    require_execution()

    interpretation = await interpreter.run(
        messages=[{'role': 'system', 'content': prompt}, {'role': 'user', 'content': source}],
        tools=[tool.definition for tool in definitions.values()],
        dispatch=dispatch,
        not_after=not_after,
    )

    return interpretation.value
