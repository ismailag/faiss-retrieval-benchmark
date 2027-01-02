"""HTTP routes that change the data folder: look at a source, import, measure, check, remove.
Also the routes that take the user's keys.

They start programs, open connections to the hosts a request names, and write files, while the API
has no login. So they work only when the server listens on this computer, and only for the page
that the server itself serves: another website that the user visits must not reach them.

An API key comes with a request and goes to the source or to the job's process. It is never
written, logged or sent back. The keys of the user's own question model and of the database behind
a copy, and the account for the relevance of chunks, also stay in the memory of the server, because
every later question and live search needs them.
"""

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, model_validator

from vecbench import relevance
from vecbench.advice import advice_path
from vecbench.databases import (
    check_qdrant_url,
    describe_qdrant_collection,
    describe_s3vectors_index,
    list_qdrant_collections,
    list_s3vectors_buckets,
    list_s3vectors_indexes,
)
from vecbench.jobs import Job, JobKind, JobRunner, JobRunningError, JobStatus
from vecbench.live import source_url
from vecbench.question_model import (
    KEY_VARIABLE,
    find_question_model,
    model_url,
    question_model_path,
)
from vecbench.retrieval import close_dataset
from vecbench.sources import SourceError
from vecbench.store import (
    NAME_PATTERN,
    SourceHnsw,
    check_new_dataset,
    read_manifest,
    remove_dataset,
)


def only_own_page(request: Request) -> None:
    """Refuse a request unless this server's own page, or a program on this computer, sent it.

    A browser names the page that sent a request in ``Origin`` and ``Sec-Fetch-Site``, and a page
    cannot change them. A program such as curl sends neither. ``vecbench serve`` checks the host
    name as well, so a page cannot pretend by pointing its own name at this computer.
    """
    if not request.app.state.local:
        raise HTTPException(
            403,
            "connecting, importing, measuring, removing, questions to your own model and "
            "relevance work only when the server listens on this computer (`vecbench serve` "
            "without --host)",
        )
    origin = request.headers.get("origin")
    own = f"{request.url.scheme}://{request.headers.get('host')}"
    site = request.headers.get("sec-fetch-site", "same-origin")
    if origin not in (None, own) or site not in ("same-origin", "none"):
        raise HTTPException(403, "only this server's own page may use this")


class DataErrorResponse(BaseModel):
    detail: str


Responses = dict[int | str, dict[str, Any]]


router = APIRouter(
    dependencies=[Depends(only_own_page)],
    responses={
        403: {
            "model": DataErrorResponse,
            "description": "The server listens on a network, or another website sent the request.",
        }
    },
)


def _data_dir(request: Request) -> Path:
    path: Path = request.app.state.data_dir
    return path


def _jobs(request: Request) -> JobRunner:
    jobs: JobRunner = request.app.state.jobs
    return jobs


def _model_keys(request: Request) -> dict[str, str]:
    keys: dict[str, str] = request.app.state.model_keys
    return keys


def _source_keys(request: Request) -> dict[str, str]:
    keys: dict[str, str] = request.app.state.source_keys
    return keys


DataDir = Annotated[Path, Depends(_data_dir)]
ModelKeys = Annotated[dict[str, str], Depends(_model_keys)]
SourceKeys = Annotated[dict[str, str], Depends(_source_keys)]
Jobs = Annotated[JobRunner, Depends(_jobs)]


def _qdrant_url(url: str) -> str:
    check_qdrant_url(url)
    return url


Text = Annotated[str, Field(min_length=1, max_length=1_024)]
QdrantUrl = Annotated[Text, AfterValidator(_qdrant_url)]
ModelUrl = Annotated[Text, AfterValidator(model_url)]
DatasetName = Annotated[str, Field(pattern=f"^{NAME_PATTERN.pattern}$")]


class QdrantSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: QdrantUrl
    api_key: SecretStr | None = Field(
        default=None, description="Default: the server's QDRANT_API_KEY environment variable."
    )
    collection: Text | None = Field(
        default=None, description="Describe this collection; without it, list the collections."
    )

    def key(self) -> str | None:
        return None if self.api_key is None else self.api_key.get_secret_value()


class QdrantVectorOut(BaseModel):
    name: str | None = Field(description="Null for the collection's unnamed vector.")
    dim: int
    distance: str
    hnsw: SourceHnsw | None


class QdrantCollectionOut(BaseModel):
    name: str
    n_points: int | None = Field(description="The server's count, which can be approximate.")
    vectors: list[QdrantVectorOut] = Field(description="The vectors that can be imported.")
    text_fields: list[str] = Field(
        description="Payload fields that hold text in the first points, the longest text first."
    )


class QdrantSourceResponse(BaseModel):
    """``collections`` for a request without a collection, else ``collection``."""

    collections: list[str] | None
    collection: QdrantCollectionOut | None


class S3VectorsSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: Text | None = Field(default=None, description="Default: from the AWS configuration.")
    profile: Text | None = Field(default=None, description="Default: from the AWS configuration.")
    bucket: Text | None = Field(
        default=None, description="List the indexes of this bucket; without it, list the buckets."
    )
    index: Text | None = Field(default=None, description="Describe this index of the bucket.")

    @model_validator(mode="after")
    def _index_has_a_bucket(self) -> Self:
        if self.index is not None and self.bucket is None:
            raise ValueError("an index needs its bucket")
        return self


class S3VectorsIndexOut(BaseModel):
    name: str
    dim: int
    distance: str
    text_keys: list[str] = Field(
        description="Metadata keys that hold text in the first vectors, the longest text first."
    )


class S3VectorsSourceResponse(BaseModel):
    """One of the three: what the request asked for."""

    buckets: list[str] | None = None
    indexes: list[str] | None = None
    index: S3VectorsIndexOut | None = None


class QdrantImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["import_qdrant"]
    name: DatasetName = Field(description="Name of the new stored dataset.")
    url: QdrantUrl
    api_key: SecretStr | None = None
    collection: Text
    vector_name: Text | None = None
    text_field: Text | None = Field(
        default=None, description="Keep the text in this payload field with the vectors."
    )

    def options(self) -> dict[str, str | None]:
        return {
            "--url": self.url,
            "--collection": self.collection,
            "--vector-name": self.vector_name,
            "--text-field": self.text_field,
        }


class S3VectorsImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["import_s3vectors"]
    name: DatasetName = Field(description="Name of the new stored dataset.")
    bucket: Text
    index: Text
    region: Text | None = None
    profile: Text | None = None
    text_key: Text | None = Field(
        default=None, description="Keep the text in this metadata key with the vectors."
    )

    def options(self) -> dict[str, str | None]:
        return {
            "--bucket": self.bucket,
            "--index": self.index,
            "--region": self.region,
            "--profile": self.profile,
            "--text-key": self.text_key,
        }


class AdviseJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["advise"]
    dataset: DatasetName = Field(description="The stored dataset to measure.")


class CheckModelJob(BaseModel):
    """Check a question model against the stored vectors, and use it if it passes."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["check_model"]
    dataset: DatasetName = Field(description="A stored dataset with text.")
    url: ModelUrl | None = Field(
        default=None,
        description="Address of an OpenAI-style API. Some stored texts, and later every "
        "question, are sent there. Without it, the model is BGE-M3 on the server's computer.",
    )
    model: Text | None = Field(default=None, description="Name of the model at that address.")
    api_key: SecretStr | None = Field(
        default=None,
        description="Default: the key given before for this address, then the server's "
        "QUESTION_MODEL_API_KEY environment variable.",
    )
    text_prefix: Text | None = Field(
        default=None, description="What stood in front of each text when its vector was made."
    )
    question_prefix: Text | None = Field(
        default=None, description="What the model wants in front of each question."
    )

    @model_validator(mode="after")
    def _address_and_name_together(self) -> Self:
        if (self.url is None) != (self.model is None):
            raise ValueError("url and model belong together")
        if self.api_key is not None and self.url is None:
            raise ValueError("a key needs the address of its model")
        return self


class EmbedJob(BaseModel):
    """Make BGE-M3 vectors from the text of a stored dataset."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["embed"]
    source: DatasetName = Field(description="A stored dataset with text. It does not change.")
    name: DatasetName = Field(description="Name of the new stored dataset.")


NewJob = Annotated[
    QdrantImport | S3VectorsImport | AdviseJob | CheckModelJob | EmbedJob,
    Body(discriminator="kind"),
]


class JobResponse(BaseModel):
    id: str
    kind: JobKind
    dataset: str = Field(description="The stored dataset that the job writes or measures.")
    status: JobStatus
    message: str = Field(
        description="The last progress while the job runs; then its summary, or why it failed."
    )
    started_at: datetime
    finished_at: datetime | None

    @classmethod
    def of(cls, job: Job) -> Self:
        return cls(
            id=job.id,
            kind=job.kind,
            dataset=job.dataset,
            status=job.status,
            message=job.message,
            started_at=job.started_at,
            finished_at=job.finished_at,
        )


UNREADABLE: Responses = {
    502: {"model": DataErrorResponse, "description": "The source cannot be read, and why."}
}
NO_JOB: Responses = {404: {"model": DataErrorResponse, "description": "No job has this id."}}


@router.post("/api/sources/qdrant/inspect", responses=UNREADABLE)
def inspect_qdrant(source: QdrantSource) -> QdrantSourceResponse:
    """The collections of a Qdrant server, or what one collection holds. Never a text."""
    try:
        if source.collection is None:
            names = list_qdrant_collections(url=source.url, api_key=source.key())
            return QdrantSourceResponse(collections=names, collection=None)
        found = describe_qdrant_collection(
            url=source.url, collection=source.collection, api_key=source.key()
        )
    except SourceError as error:
        raise HTTPException(502, str(error)) from error
    return QdrantSourceResponse(
        collections=None,
        collection=QdrantCollectionOut(
            name=found.name,
            n_points=found.n_points,
            vectors=[
                QdrantVectorOut(name=v.name, dim=v.dim, distance=v.distance, hnsw=v.hnsw)
                for v in found.vectors
            ],
            text_fields=found.text_fields,
        ),
    )


@router.post("/api/sources/s3vectors/inspect", responses=UNREADABLE)
def inspect_s3vectors(source: S3VectorsSource) -> S3VectorsSourceResponse:
    """The vector buckets, the indexes of one bucket, or what one index holds. Never a text."""
    region, profile = source.region, source.profile
    try:
        if source.bucket is None:
            return S3VectorsSourceResponse(
                buckets=list_s3vectors_buckets(region=region, profile=profile)
            )
        if source.index is None:
            return S3VectorsSourceResponse(
                indexes=list_s3vectors_indexes(region=region, profile=profile, bucket=source.bucket)
            )
        found = describe_s3vectors_index(
            region=region, profile=profile, bucket=source.bucket, index=source.index
        )
    except SourceError as error:
        raise HTTPException(502, str(error)) from error
    return S3VectorsSourceResponse(
        index=S3VectorsIndexOut(
            name=found.name, dim=found.dim, distance=found.distance, text_keys=found.text_keys
        )
    )


@router.post(
    "/api/jobs",
    status_code=202,
    responses={
        404: {"model": DataErrorResponse, "description": "No stored dataset has this name."},
        409: {
            "model": DataErrorResponse,
            "description": "Another job runs, or the name of the new dataset is taken.",
        },
    },
)
def start_job(
    new: NewJob, data_dir: DataDir, jobs: Jobs, model_keys: ModelKeys, source_keys: SourceKeys
) -> JobResponse:
    """Start an import, the index advice, the check of a question model, or new vectors.

    It runs on; ask for the job to follow it.
    """
    root = str(data_dir)
    kind: JobKind
    options: dict[str, str | None]
    secrets: dict[str, str] = {}
    try:
        match new:
            case AdviseJob():
                read_manifest(data_dir, new.dataset)
                kind, dataset, command = "advice", new.dataset, ["advise"]
                options = {"--dataset": dataset, "--data-dir": root}
            case CheckModelJob():
                read_manifest(data_dir, new.dataset)
                kind, dataset, command = "model_check", new.dataset, ["model", "check"]
                options = {
                    "--dataset": dataset,
                    "--data-dir": root,
                    "--url": new.url,
                    "--model": new.model,
                    "--text-prefix": new.text_prefix,
                    "--question-prefix": new.question_prefix,
                }
                if new.url is not None:
                    if new.api_key is not None:
                        model_keys[new.url] = new.api_key.get_secret_value()
                    if key := model_keys.get(new.url):
                        secrets = {KEY_VARIABLE: key}
            case EmbedJob():
                read_manifest(data_dir, new.source)
                check_new_dataset(data_dir, new.name)
                kind, dataset, command = "embedding", new.name, ["data", "embed"]
                options = {"--from": new.source, "--name": dataset, "--data-dir": root}
            case QdrantImport() | S3VectorsImport():
                check_new_dataset(data_dir, new.name)
                source = "qdrant" if isinstance(new, QdrantImport) else "s3vectors"
                kind, dataset, command = "import", new.name, ["data", "import", source]
                options = {"--name": dataset, "--data-dir": root, **new.options()}
                if isinstance(new, QdrantImport) and new.api_key is not None:
                    source_keys[new.url] = new.api_key.get_secret_value()
                    secrets = {"QDRANT_API_KEY": source_keys[new.url]}
        # An option and its value are one argument, so a value can never be read as an option.
        given = [f"{option}={value}" for option, value in options.items() if value]
        job = jobs.start(
            kind=kind,
            dataset=dataset,
            args=[*command, *given],
            secrets=secrets,
        )
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (JobRunningError, FileExistsError) as error:
        raise HTTPException(409, str(error)) from error
    return JobResponse.of(job)


@router.get("/api/jobs")
def list_jobs(jobs: Jobs) -> list[JobResponse]:
    """The last jobs, oldest first, so that a page that was reloaded finds the running one."""
    return [JobResponse.of(job) for job in jobs.jobs()]


@router.get("/api/jobs/{job_id}", responses=NO_JOB)
def job(job_id: str, jobs: Jobs) -> JobResponse:
    try:
        return JobResponse.of(jobs.get(job_id))
    except KeyError as error:
        raise HTTPException(404, "no job has this id") from error


@router.delete("/api/jobs/{job_id}", responses=NO_JOB)
def stop_job(job_id: str, jobs: Jobs) -> JobResponse:
    """Stop a job. The answer comes when its process has ended; an import leaves nothing behind."""
    try:
        return JobResponse.of(jobs.cancel(job_id))
    except KeyError as error:
        raise HTTPException(404, "no job has this id") from error


class GivenKey(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr = Field(min_length=1)


@router.put(
    "/api/datasets/{name}/model-key",
    status_code=204,
    responses={
        404: {
            "model": DataErrorResponse,
            "description": "No dataset has this name, or its questions go to no web address.",
        }
    },
)
def give_model_key(
    name: DatasetName, given: GivenKey, data_dir: DataDir, model_keys: ModelKeys
) -> None:
    """Give the key of a checked question model again. A restarted server has forgotten it."""
    try:
        model = find_question_model(data_dir, read_manifest(data_dir, name))
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    if model is None or model.url is None:
        raise HTTPException(404, f"the questions to {name!r} go to no web address")
    model_keys[model.url] = given.api_key.get_secret_value()


@router.put(
    "/api/datasets/{name}/source-key",
    status_code=204,
    responses={
        404: {
            "model": DataErrorResponse,
            "description": "No dataset has this name, or it is no copy of a database with a key.",
        }
    },
)
def give_source_key(
    name: DatasetName, given: GivenKey, data_dir: DataDir, source_keys: SourceKeys
) -> None:
    """Give the key of the database behind a copy again. A restarted server has forgotten it."""
    try:
        url = source_url(read_manifest(data_dir, name))
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    if url is None:
        raise HTTPException(404, f"{name!r} is no copy of a database that takes a key")
    source_keys[url] = given.api_key.get_secret_value()


class RelevanceStatusResponse(BaseModel):
    """The model that can rate chunks against a question."""

    provider: str
    model: str
    host: str = Field(description="Where the question and the texts of the chunks go.")
    ready: bool = Field(
        description="An account at the provider is known: a typed one, or the one in the server's "
        "environment. The first request shows whether it works."
    )


@router.get("/api/relevance")
def relevance_status(request: Request) -> RelevanceStatusResponse:
    """Sends nothing to the provider."""
    model = relevance.BGE_RERANKER
    return RelevanceStatusResponse(
        provider=model.provider,
        model=model.name,
        host=model.host,
        ready=relevance.open_reranker(request.app.state.reranker_account) is not None,
    )


class GivenAccount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_id: SecretStr = Field(max_length=1_024)
    api_token: SecretStr = Field(max_length=1_024)


@router.put("/api/relevance/account", status_code=204)
def give_relevance_account(given: GivenAccount, request: Request) -> None:
    """Keep the user's account at the provider until the server stops. Sends nothing to it."""
    try:
        request.app.state.reranker_account = relevance.CloudflareAccount.pasted(
            given.account_id.get_secret_value(), given.api_token.get_secret_value()
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.delete(
    "/api/datasets/{name}",
    status_code=204,
    responses={
        404: {"model": DataErrorResponse, "description": "No stored dataset has this name."},
        409: {"model": DataErrorResponse, "description": "A job works on this dataset."},
    },
)
def remove(name: DatasetName, data_dir: DataDir, jobs: Jobs) -> None:
    """Delete a stored dataset, its advice and its question model. The source does not change."""
    busy = jobs.running()
    if busy is not None and busy.dataset == name:
        raise HTTPException(409, f"a job on {name!r} is running: wait for its end or stop it")
    try:
        remove_dataset(data_dir, name)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    close_dataset(data_dir, name)
    advice_path(data_dir, name).unlink(missing_ok=True)
    question_model_path(data_dir, name).unlink(missing_ok=True)
