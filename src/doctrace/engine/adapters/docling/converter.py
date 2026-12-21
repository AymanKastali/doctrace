"""Converts PDF bytes with Docling's layout and table models, on CPU, without OCR."""

from io import BytesIO
from typing import TYPE_CHECKING

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, FailureCategory, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import ConversionError
from docling_core.types.io import DocumentStream

from doctrace.engine.adapters.docling.model_files import require_downloaded
from doctrace.engine.documents import PdfConversionError
from doctrace.engine.ports.pdf_converter import PdfConversion

if TYPE_CHECKING:
    from docling.datamodel.base_models import ErrorItem
    from docling.datamodel.document import ConversionResult

    from doctrace.engine.settings import EngineSettings

USABLE_STATUSES = frozenset({ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS})


class DoclingPdfConverter:
    """Implements `PdfConverter`; build it once, since loading the models is the slow part."""

    def __init__(self, settings: EngineSettings) -> None:
        require_downloaded(settings.docling_models_dir)
        pipeline_options = PdfPipelineOptions(
            artifacts_path=settings.docling_models_dir,
            do_ocr=False,
            do_table_structure=True,
            generate_page_images=False,
            generate_picture_images=False,
            document_timeout=settings.parse_timeout_seconds,
            accelerator_options=AcceleratorOptions(
                device=AcceleratorDevice.CPU, num_threads=settings.parse_threads
            ),
        )
        self._converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)},
        )
        self._converter.initialize_pipeline(InputFormat.PDF)

    def convert(self, pdf: bytes, filename: str) -> PdfConversion:
        source = DocumentStream(name=filename, stream=BytesIO(pdf))
        try:
            result = self._converter.convert(source, raises_on_error=False)
        except ConversionError as error:
            msg = f"Docling could not convert the PDF ({type(error).__name__})"
            raise PdfConversionError(msg) from error
        return _require_usable_conversion(result)


def _require_usable_conversion(result: ConversionResult) -> PdfConversion:
    """The conversion, unless it failed, timed out, or lost pages it cannot name."""
    if result.status not in USABLE_STATUSES:
        msg = f"Docling conversion ended with status {result.status.value}"
        raise PdfConversionError(msg)
    if any(_spoils_document(error) for error in result.errors):
        msg = "Docling conversion timed out or failed outside any page"
        raise PdfConversionError(msg)
    failed_pages = sorted({error.page_no for error in result.errors if error.page_no is not None})
    return PdfConversion(
        document=result.document, page_count=result.input.page_count, failed_pages=failed_pages
    )


def _spoils_document(error: ErrorItem) -> bool:
    """A timeout leaves the document empty; an error without a page cannot be reported."""
    timed_out = error.category is FailureCategory.TIMEOUT
    is_outside_any_page = error.page_no is None
    return timed_out or is_outside_any_page
