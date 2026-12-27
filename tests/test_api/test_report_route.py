"""Tests for ``POST /jobs/{id}/artifacts/report.pdf`` and ``POST /jobs/batch/reports.zip``.

The routes are exercised up to the HTML the PDF is made from: the paginating step
is replaced by one that hands the document back, so what a request puts into
the report can be read without WeasyPrint's native libraries. The document
itself is covered by ``test_report.py``.
"""

from __future__ import annotations

import html
import io
import zipfile
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from loguru import logger

from nextext.api import report
from nextext.api.identity import EDGE_SECRET_HEADER
from nextext.api.jobs import JobState, PushEvent
from nextext.api.schemas import JobStatus
from nextext.core.pdf import PdfEngineUnavailableError
from nextext.utils.audit_runtime import encode_purpose
from tests.audit_helpers import AuditCapture, assert_no_content

from .conftest import ALICE_OWNER_ID, BOB_OWNER_ID, OWNER_HEADER, stub_pipeline_runner
from .test_audit_requests import _manager, _submit, _wait_done, app_factory, client

__all__ = ["app_factory", "client"]

EDGE_SECRET = "edge-secret-for-tests-only-0123456789abcdef"


@pytest.fixture(autouse=True)
def _document_as_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hand back the document instead of paginating it.

    Args:
        monkeypatch: Pytest patcher.
    """
    monkeypatch.setattr(report, "html_to_pdf", lambda document: document.encode())
    monkeypatch.setenv("RESPONSE_LANGUAGE", "en")


@pytest.fixture
def job_id(client: TestClient) -> str:
    """Return a finished job of Alice's with a transcript and a summary.

    Args:
        client: Alice's client.

    Returns:
        str: The job id.
    """
    created = _submit(client, summarization=True)
    _wait_done(client, created)
    return created


def _url(job_id: str) -> str:
    """Return a job's report URL.

    Args:
        job_id: The job.

    Returns:
        str: The path.
    """
    return f"/api/v1/jobs/{job_id}/artifacts/report.pdf"


def _has_section(document: str, heading: str) -> bool:
    """Report whether the document prints a section.

    Args:
        document: The report's HTML.
        heading: The section's heading.

    Returns:
        bool: Whether an ``h2`` carries it.
    """
    return any(heading in part.split("</h2>")[0] for part in document.split("<h2")[1:])


def test_the_report_is_a_pdf_download_named_after_the_upload(client: TestClient, job_id: str) -> None:
    """The response downloads as a PDF and is never cached."""
    response = client.post(_url(job_id), json={})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/pdf"
    assert 'filename="Alice_Example_interview_report.pdf"' in response.headers["content-disposition"]
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("title", [None, "", "   "])
def test_without_a_title_the_report_has_the_default_one(client: TestClient, job_id: str, title: str | None) -> None:
    """No title and a blank one both mean the default.

    Args:
        client: Alice's client.
        job_id: The job.
        title: The title sent.
    """
    document = client.post(_url(job_id), json={"title": title}).text
    assert "Analysis report</h1>" in document


def test_the_title_is_printed_as_text(client: TestClient, job_id: str) -> None:
    """A title of the user's own is trimmed and escaped."""
    document = client.post(_url(job_id), json={"title": "  Forum <b>North</b> "}).text
    assert f"{html.escape('Forum <b>North</b>')}</h1>" in document


def test_without_sections_everything_available_is_printed(client: TestClient, job_id: str) -> None:
    """The default is every section the job can fill."""
    document = client.post(_url(job_id), json={}).text
    assert _has_section(document, "Summary")
    assert _has_section(document, "Transcript")


def test_only_the_chosen_sections_are_printed(client: TestClient, job_id: str) -> None:
    """A section left out stays out."""
    document = client.post(_url(job_id), json={"sections": ["summary"]}).text
    assert _has_section(document, "Summary")
    assert not _has_section(document, "Transcript")


@pytest.mark.parametrize(
    "body",
    [
        {"sections": ["wordcloud"]},
        {"sections": []},
        {"title": "x" * 201},
        {"titel": "misspelled field"},
    ],
)
def test_an_invalid_request_is_refused(client: TestClient, job_id: str, body: dict[str, Any]) -> None:
    """Unknown or no sections, a title that is too long and unknown fields are a 422.

    Args:
        client: Alice's client.
        job_id: The job.
        body: The request body.
    """
    assert client.post(_url(job_id), json=body).status_code == 422


def test_a_refused_title_is_not_logged(client: TestClient, job_id: str) -> None:
    """The title is the user's own text, so the log of a refused request leaves it out."""
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG")
    try:
        client.post(_url(job_id), json={"title": "Synthetic subject " * 20})
    finally:
        logger.remove(sink)
    refusals = [line for line in lines if "Validation error" in line]
    assert len(refusals) == 1
    assert "title" in refusals[0]
    assert "Synthetic subject" not in refusals[0]


def test_sections_the_job_cannot_fill_are_not_found(client: TestClient, job_id: str) -> None:
    """A report of nothing but missing sections was not produced."""
    assert client.post(_url(job_id), json={"sections": ["faces"]}).status_code == 404


def test_a_job_without_any_output_has_no_report(app_factory: Any) -> None:
    """A job that produced nothing answers 404 like its other artifacts.

    Args:
        app_factory: The app builder.
    """

    def empty(state: JobState, push: PushEvent) -> dict[str, Any]:
        """Return a result with an empty transcript.

        Args:
            state: The job.
            push: Event sink.

        Returns:
            dict[str, Any]: The result.
        """
        result = stub_pipeline_runner(state, push)
        return {**result, "transcript": result["transcript"].iloc[0:0]}

    with TestClient(app_factory(empty)) as test_client:
        test_client.headers[OWNER_HEADER] = ALICE_OWNER_ID
        job = _submit(test_client)
        _wait_done(test_client, job)
        assert test_client.post(_url(job), json={}).status_code == 404


def test_an_unfinished_job_has_no_report_yet(client: TestClient, job_id: str) -> None:
    """Until the job has completed there is nothing to report: 409."""
    _manager(client)._jobs[job_id].status = JobStatus.RUNNING
    assert client.post(_url(job_id), json={}).status_code == 409


def test_missing_pdf_libraries_are_a_503(
    client: TestClient, job_id: str, monkeypatch: pytest.MonkeyPatch, audit_capture: AuditCapture
) -> None:
    """Without WeasyPrint's native libraries only the report is unavailable, and the attempt is recorded."""

    def unavailable(document: str) -> bytes:
        """Fail like a host without Pango.

        Args:
            document: The report's HTML.

        Raises:
            PdfEngineUnavailableError: Always.
        """
        raise PdfEngineUnavailableError("no pango")

    monkeypatch.setattr(report, "html_to_pdf", unavailable)
    assert client.post(_url(job_id), json={}).status_code == 503
    assert audit_capture.one("disclose", "artifact.download")["outcome"] == "error"


def test_the_download_is_recorded_without_title_or_content(
    client: TestClient, job_id: str, audit_capture: AuditCapture
) -> None:
    """One disclosure names the job and the sections printed, and no text."""
    body = {"title": "Synthetic subject", "sections": ["transcript", "faces", "summary", "summary"]}
    assert client.post(_url(job_id), json=body).status_code == 200
    event = audit_capture.one("disclose", "artifact.download")
    assert event["recipient"] == "download:pdf"
    assert event["criteria"] == {"artifact": "report.pdf", "sections": ["summary", "transcript"]}
    assert event["target"]["ids"] == [job_id]
    assert_no_content(event, "Synthetic subject", "Hello world.", "A short summary.")
    audit_capture.assert_chain_ok()


def test_another_owners_job_is_not_found_and_the_attempt_recorded(
    client: TestClient, job_id: str, audit_capture: AuditCapture
) -> None:
    """Bob gets a 404 for Alice's report, and the log says he asked."""
    assert client.post(_url(job_id), json={}, headers={OWNER_HEADER: BOB_OWNER_ID}).status_code == 404
    event = audit_capture.one("disclose", "artifact.download")
    assert event["outcome"] == "denied"
    assert event["criteria"] == {"artifact": "report.pdf"}


def test_the_report_needs_a_purpose_where_disclosing_does(
    monkeypatch: pytest.MonkeyPatch, app_factory: Any, audit_capture: AuditCapture
) -> None:
    """Without a purpose: 428 and one denied event. With one, its case reference is on every page."""
    monkeypatch.setenv("AUDIT_REQUIRE_PURPOSE", "disclose")
    with TestClient(app_factory()) as test_client:
        test_client.headers[OWNER_HEADER] = ALICE_OWNER_ID
        job = _submit(test_client)
        _wait_done(test_client, job)
        refused = test_client.post(_url(job), json={})
        purpose = encode_purpose("case-0001", "Synthetic reason")
        allowed = test_client.post(_url(job), json={}, headers={"X-Audit-Purpose": purpose})
    assert refused.status_code == 428
    assert allowed.status_code == 200
    assert "case-0001" in allowed.text
    assert "Synthetic reason" not in allowed.text
    denied, ok = audit_capture.of("disclose", "artifact.download")
    assert (denied["outcome"], denied["criteria"]) == ("denied", {"artifact": "report.pdf"})
    assert ok["outcome"] == "ok"


@pytest.fixture
def edge_client(monkeypatch: pytest.MonkeyPatch, app_factory: Any) -> Iterator[TestClient]:
    """Yield a client on an app that trusts only the edge gateway's headers.

    Args:
        monkeypatch: Pytest patcher.
        app_factory: The app builder.

    Yields:
        TestClient: Alice's client, edge-verified.
    """
    monkeypatch.setenv("NEXTEXT_EDGE_SECRET", EDGE_SECRET)
    with TestClient(app_factory()) as test_client:
        test_client.headers.update({OWNER_HEADER: "m.muster", EDGE_SECRET_HEADER: EDGE_SECRET})
        yield test_client


def test_the_operator_is_named_as_the_gateway_names_them(edge_client: TestClient) -> None:
    """The display name arrives as UTF-8 bytes and is printed with the account name."""
    job = _submit(edge_client)
    _wait_done(edge_client, job)
    named = edge_client.post(_url(job), json={}, headers={b"X-Auth-Name": "Märta Muster".encode()})
    assert "Märta Muster (m.muster)" in named.text
    unnamed = edge_client.post(_url(job), json={})
    assert "m.muster" in unnamed.text
    assert "(m.muster)" not in unnamed.text


def test_a_display_name_nobody_vouches_for_is_not_printed(monkeypatch: pytest.MonkeyPatch, app_factory: Any) -> None:
    """A service caller's own ``X-Auth-Name`` does not make it a person."""
    token = "svc-token-docint-for-tests-only-0123456789"
    monkeypatch.setenv("NEXTEXT_SERVICE_TOKENS", f"docint={token}")
    with TestClient(app_factory()) as test_client:
        test_client.headers["Authorization"] = f"Bearer {token}"
        job = _submit(test_client)
        _wait_done(test_client, job)
        document = test_client.post(_url(job), json={}, headers={"X-Auth-Name": "Forged Name"}).text
    assert "service:docint" in document
    assert "Forged Name" not in document


def test_the_report_is_not_in_the_archive(client: TestClient, job_id: str) -> None:
    """The GET artifacts stay as they are: the report depends on the request that makes it."""
    assert client.get(_url(job_id)).status_code == 404


# --- Every completed job's report at once ---------------------------------------------

BATCH_URL = "/api/v1/jobs/batch/reports.zip"


def _documents(response: Any) -> dict[str, str]:
    """Unpack a batch of reports.

    Args:
        response: The batch route's response.

    Returns:
        dict[str, str]: Each member's name and its document.
    """
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        return {name: archive.read(name).decode() for name in names}


def _add_job(client: TestClient, file_name: str | None = None, **options: Any) -> str:
    """Run a job to its end, under a file name of its own if one is given.

    Args:
        client: The client.
        file_name: The upload's name.
        **options: Job options.

    Returns:
        str: The job id.
    """
    created = _submit(client, **options)
    _wait_done(client, created)
    if file_name:
        _manager(client)._jobs[created].file_name = file_name
    return created


def test_the_batch_is_a_zip_of_one_report_per_completed_job(client: TestClient) -> None:
    """Each completed job of the caller has its own PDF; unfinished, failed and other owners' jobs have none."""
    _add_job(client, "first.wav")
    _add_job(client, "second.wav")
    _manager(client)._jobs[_add_job(client, "running.wav")].status = JobStatus.RUNNING
    _manager(client)._jobs[_add_job(client, "failed.wav")].status = JobStatus.FAILED
    _manager(client)._jobs[_add_job(client, "foreign.wav")].owner_id = BOB_OWNER_ID

    response = client.post(BATCH_URL, json={})
    documents = _documents(response)
    assert set(documents) == {"first_report.pdf", "second_report.pdf"}
    assert "first.wav" in documents["first_report.pdf"]
    assert "second.wav" in documents["second_report.pdf"]
    assert response.headers["content-type"] == "application/zip"
    assert 'filename="nextext_reports.zip"' in response.headers["content-disposition"]
    assert response.headers["cache-control"] == "no-store"


def test_uploads_of_the_same_name_keep_their_own_report(client: TestClient) -> None:
    """No report overwrites another, not even when a file is named like a numbered one."""
    for name in ("clip_2.wav", "clip.wav", "clip.wav"):
        _add_job(client, name)
    assert set(_documents(client.post(BATCH_URL, json={}))) == {
        "clip_report.pdf",
        "clip_2_report.pdf",
        "clip_2_2_report.pdf",
    }


def test_the_title_and_sections_apply_to_every_report(client: TestClient) -> None:
    """The one request decides all documents."""
    _add_job(client, "first.wav", summarization=True)
    _add_job(client, "second.wav", summarization=True)
    documents = _documents(client.post(BATCH_URL, json={"title": "Synthetic subject", "sections": ["summary"]}))
    assert len(documents) == 2
    for document in documents.values():
        assert "Synthetic subject</h1>" in document
        assert _has_section(document, "Summary")
        assert not _has_section(document, "Transcript")


def test_a_job_with_none_of_the_sections_still_has_a_report(client: TestClient) -> None:
    """Its key data and the status of its analyses say why, instead of a file missing without a word."""
    _add_job(client, "with.wav", summarization=True)
    _add_job(client, "without.wav")
    documents = _documents(client.post(BATCH_URL, json={"sections": ["summary"]}))
    assert _has_section(documents["with_report.pdf"], "Summary")
    assert "without.wav" in documents["without_report.pdf"]
    assert not _has_section(documents["without_report.pdf"], "Summary")
    assert "Not requested" in documents["without_report.pdf"]


def test_a_batch_without_a_completed_job_is_not_found(client: TestClient) -> None:
    """There is nothing to report."""
    assert client.post(BATCH_URL, json={}).status_code == 404


def test_an_invalid_batch_request_is_refused(client: TestClient, job_id: str) -> None:
    """The batch takes the same request as a single report."""
    assert client.post(BATCH_URL, json={"sections": []}).status_code == 422


def test_the_batch_is_recorded_once_without_the_title(
    client: TestClient, job_id: str, audit_capture: AuditCapture
) -> None:
    """One disclosure names every job and the sections printed in any of them."""
    second = _add_job(client)
    body = {"title": "Synthetic subject", "sections": ["transcript", "faces", "summary"]}
    assert client.post(BATCH_URL, json=body).status_code == 200
    event = audit_capture.one("disclose", "artifact.download_batch")
    assert event["recipient"] == "download:zip"
    assert event["criteria"] == {"artifact": "reports.zip", "sections": ["summary", "transcript"]}
    assert sorted(event["target"]["ids"]) == sorted([job_id, second])
    assert_no_content(event, "Synthetic subject", "Hello world.", "A short summary.")
    audit_capture.assert_chain_ok()


def test_the_batch_needs_a_purpose_where_disclosing_does(
    monkeypatch: pytest.MonkeyPatch, app_factory: Any, audit_capture: AuditCapture
) -> None:
    """Without a purpose: 428 and one denied event. With one, every report carries its case reference."""
    monkeypatch.setenv("AUDIT_REQUIRE_PURPOSE", "disclose")
    with TestClient(app_factory()) as test_client:
        test_client.headers[OWNER_HEADER] = ALICE_OWNER_ID
        _add_job(test_client, "first.wav")
        _add_job(test_client, "second.wav")
        refused = test_client.post(BATCH_URL, json={})
        purpose = encode_purpose("case-0001", "Synthetic reason")
        documents = _documents(test_client.post(BATCH_URL, json={}, headers={"X-Audit-Purpose": purpose}))
    assert refused.status_code == 428
    assert len(documents) == 2
    assert all("case-0001" in document for document in documents.values())
    denied, ok = audit_capture.of("disclose", "artifact.download_batch")
    assert (denied["outcome"], denied["criteria"]) == ("denied", {"artifact": "reports.zip"})
    assert ok["outcome"] == "ok"


def test_a_batch_without_pdf_libraries_is_a_503(
    client: TestClient, job_id: str, monkeypatch: pytest.MonkeyPatch, audit_capture: AuditCapture
) -> None:
    """The attempt is recorded, as for a single report."""

    def unavailable(document: str) -> bytes:
        """Fail like a host without Pango.

        Args:
            document: The report's HTML.

        Raises:
            PdfEngineUnavailableError: Always.
        """
        raise PdfEngineUnavailableError("no pango")

    monkeypatch.setattr(report, "html_to_pdf", unavailable)
    assert client.post(BATCH_URL, json={}).status_code == 503
    assert audit_capture.one("disclose", "artifact.download_batch")["outcome"] == "error"


def test_a_batch_nobody_waits_for_any_more_stops(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, audit_capture: AuditCapture
) -> None:
    """Once the client has gone, no further report is made, and the attempt is recorded as undelivered."""
    rendered: list[str] = []

    def render(document: str) -> bytes:
        """Note the render.

        Args:
            document: The report's HTML.

        Returns:
            bytes: The document.
        """
        rendered.append(document)
        return document.encode()

    async def gone_after_the_first(self: Request) -> bool:
        """Report the client gone once one report is made.

        Args:
            self: The request.

        Returns:
            bool: Whether the client has gone.
        """
        return bool(rendered)

    for name in ("first.wav", "second.wav", "third.wav"):
        _add_job(client, name)
    monkeypatch.setattr(report, "html_to_pdf", render)
    monkeypatch.setattr(Request, "is_disconnected", gone_after_the_first)
    assert client.post(BATCH_URL, json={}).status_code == 499
    assert len(rendered) == 1
    assert audit_capture.one("disclose", "artifact.download_batch")["outcome"] == "error"
