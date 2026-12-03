"""Run the NMR API provider using the selected deployment."""

import argparse
import asyncio
from functools import partial
from hashlib import sha256
import pathlib
import tomllib

from provider_core.adapters.nmr.v1.hello import hello_body
from provider_core.execution import ConditionRecovery, ObservationRecovery, require_execution_settings
from provider_core.delivery_worker import require_delivery_retry_settings
from provider_core.tools import require_positive_number
from provider_core.type_requirements import require_type
from provider_core.interpreter_settings import InterpreterSettings, read_interpreter_endpoints
from provider_core.provider_clients import ProviderClients
from provider_core.job_service import JobOffering, JobService, JobServicePolicy, HostFailurePolicy, serve_provider
from provider_core.lifetime import ProviderLifetime
from provider_core.ownership import LiveAttemptLimits
from provider_core.shared_grants import SharedGrants
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.diagnostic_text import configure_logging
from provider_core.startup_file import read_startup_file
from provider_core.validation.upstream.nmr.v1.hello import AnalysisOffering

if __package__:
    from .application import open_application, DISPLAY_NAME, CONSUMER_ID
else:
    from application import open_application, DISPLAY_NAME, CONSUMER_ID


def new_hello_retry_policy(api, *, retry_seconds):
    """Pace only SDK-authorized fresh announcements after settled failures."""

    def retry(failure):
        if api.can_refresh_hello(failure):
            return retry_seconds

        raise failure

    return retry


async def serve(*, config: pathlib.Path, check_config: bool = False) -> None:
    """Check the deployment and prepare to read fresh settings for later work."""
    config = config.absolute()
    configuration = read_startup_file(config, maximum_bytes=65536)
    deployment = tomllib.loads(configuration.decode())

    # Set up logging once for this provider process. All Attempts share this
    # logger: changing its level or handlers for a new Attempt would also change
    # logging for Attempts that are still running.
    startup_reporting = ReportingSettings.from_config(deployment)

    configure_logging(
        startup_reporting.logging_level_name,
        namespaces=startup_reporting.logging_namespaces,
    )

    load_reporting = partial(ReportingSettings.load, config)
    about = pathlib.Path(__file__).with_name("about")
    provider_description = (about / "provider.md").read_text(encoding="utf-8").strip()
    offering_description = (about / "hello.md").read_text(encoding="utf-8").strip().format_map(deployment["offering"])

    generation = sha256(
        configuration + b"\0" + provider_description.encode() + b"\0" + offering_description.encode()
    ).hexdigest()

    clients = ProviderClients.from_config(deployment["api"], grants=SharedGrants(**deployment["shared"]))
    interpreter_configuration = deployment["interpreter"]

    interpreter_settings = InterpreterSettings.from_config(
        {
            "endpoints": read_interpreter_endpoints(interpreter_configuration["directory"]),
            "policy": interpreter_configuration["policy"],
            "transport": interpreter_configuration["transport"],
        }
    )

    policy = JobServicePolicy(**deployment["service"]["policy"])

    observation_recovery = ObservationRecovery(
        **deployment["service"]["observation_recovery"],
        on_retry=JobService.retry_notice,
        on_recovered=JobService.recovery_notice,
    )

    condition_recovery = ConditionRecovery(
        **deployment["service"]["condition_recovery"],
        on_retry=JobService.retry_notice,
        on_recovered=JobService.recovery_notice,
    )

    limits = LiveAttemptLimits(**deployment["service"]["limits"])
    allowed_job_states = frozenset(deployment["service"]["allowed_job_states"])
    delivery_retry = deployment["service"]["delivery_retry"]
    maximum_preparations = deployment["service"]["maximum_preparations"]

    require_execution_settings(
        allowed_job_states=allowed_job_states,
        poll_seconds=policy.observation_seconds,
        task_settle_seconds=policy.settle_seconds,
    )

    require_delivery_retry_settings(delivery_retry["initial_seconds"], delivery_retry["max_seconds"])
    require_type(maximum_preparations, int)
    require_positive_number(maximum_preparations)

    offering = AnalysisOffering(deployment["offering"]["analysis_kind"], offering_description)

    # Validate the exact announcement before model entry, using the same SDK
    # serializer as publication; discard bytes rather than retain another body.
    hello_body(display_name=DISPLAY_NAME, description=provider_description, analysis_offerings=(offering,))

    lifetime = ProviderLifetime(pathlib.Path(deployment["service"]["lifetime_directory"]))

    application = open_application(
        deployment,
        clients=clients,
        interpreter_settings=interpreter_settings,
        load_reporting=load_reporting
    )

    def new_service(resources, *, stopping):
        (provider, new_session, pre_start_delay_seconds) = resources

        return JobService(
            provider_ref=clients.provider_ref,
            offerings=(
                JobOffering(
                    announcement=offering,
                    host=provider.inference.host,
                    consumer_id=CONSUMER_ID,
                    generation=generation,
                    new_session=new_session,
                ),
            ),
            host_failure_policy=HostFailurePolicy.STOP,
            limits=limits,
            maximum_preparations=maximum_preparations,
            display_name=DISPLAY_NAME,
            description=provider_description,
            policy=policy,
            new_api=clients.new_api,
            new_delivery=clients.new_delivery,
            stopping=stopping,
            execution_stopping=stopping,
            allowed_job_states=allowed_job_states,
            delivery_retry_initial_seconds=delivery_retry["initial_seconds"],
            delivery_retry_max_seconds=delivery_retry["max_seconds"],
            observation_recovery=observation_recovery,
            condition_recovery=condition_recovery,
            new_hello_retry_policy=partial(
                new_hello_retry_policy,
                retry_seconds=observation_recovery.backoff_max_seconds,
            ),
            on_hello_accepted=None,
            pre_start_delay_seconds=pre_start_delay_seconds,
            diagnostic_secrets=interpreter_settings.diagnostic_secrets,
            load_reporting=load_reporting,
        )

    if check_config:
        # All direct inputs and static SDK policy above are admitted; application
        # resource entry, model initialization and network access have not begun.
        return

    await serve_provider(
        lifetime=lifetime,
        resources=application,
        new_service=new_service,
        diagnostic_secrets=interpreter_settings.diagnostic_secrets,
        load_reporting=load_reporting,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", required=True, type=pathlib.Path)
    parser.add_argument("--check-config", action="store_true")
    args = vars(parser.parse_args())

    asyncio.run(serve(**args))
