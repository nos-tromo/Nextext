"""HTML to PDF: a self-contained document paginated by WeasyPrint.

WeasyPrint needs native libraries (Pango, HarfBuzz, Fontconfig) that the
backend image installs and a development machine may lack, so it is imported on
use: without them only the PDF fails, with :class:`PdfEngineUnavailableError`,
and importing this module stays cheap.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = ["PdfEngineUnavailableError", "html_to_pdf", "load_document_factory"]


class PdfEngineUnavailableError(RuntimeError):
    """WeasyPrint or one of its native libraries cannot be loaded."""


def load_document_factory() -> Callable[[str], Any]:
    """Import WeasyPrint and return a factory for its documents.

    A document may fetch nothing but ``data:`` URIs: everything a report shows
    is embedded, so any other URL that reached it (through text a model wrote,
    say) is refused instead of being read off the disk or the network. Each
    document gets a fetcher of its own, since renders run on several threads
    and a fetcher keeps state.

    Returns:
        Callable[[str], Any]: Takes the HTML and returns a ``weasyprint.HTML``.

    Raises:
        PdfEngineUnavailableError: When WeasyPrint or its native libraries are
            not installed.
    """
    try:
        from weasyprint import HTML
        from weasyprint.urls import URLFetcher
    except (ImportError, OSError) as exc:  # OSError: a native library is missing.
        raise PdfEngineUnavailableError("WeasyPrint or its native libraries are not installed.") from exc

    def document(html: str) -> Any:
        """Wrap one HTML document, allowed to load ``data:`` URIs only.

        Args:
            html (str): The complete document.

        Returns:
            Any: The ``weasyprint.HTML`` object.
        """
        return HTML(string=html, url_fetcher=URLFetcher(allowed_protocols={"data"}))

    return document


def html_to_pdf(html: str) -> bytes:
    """Paginate a self-contained HTML document.

    Args:
        html (str): The complete document, its styles and images inlined.

    Returns:
        bytes: The PDF.

    Raises:
        PdfEngineUnavailableError: See :func:`load_document_factory`.
    """
    return bytes(load_document_factory()(html).write_pdf())
