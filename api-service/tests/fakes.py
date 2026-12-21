"""Shared fake VisionClient/CommunicationClient implementations, reused across
test_submission_service.py (calls handle_incoming_image directly) and test_webhook.py (drives
the same fakes through the real /webhook route via FastAPI dependency_overrides). No real
HTTP/Exotel calls happen in either case.
"""

from app.domain.errors import VisionClientError
from shared.contracts import IdentifyResult, ProcessingResult


class NoIdentifyMixin:
    """For fakes that predate /identify: it fails, which the scan flow treats as "no template hint"."""

    def identify(self, image_path, correlation_id, skip_corner_tags=False):
        raise VisionClientError("identify not available in this fake")


class FakeVisionClient:
    """identify() reports the worksheet its canned result carries; process() records every call so
    tests can assert on the template_hint the scan flow resolved."""

    def __init__(self, result: ProcessingResult):
        self._result = result
        self.process_calls = []

    def identify(self, image_path, correlation_id, skip_corner_tags=False):
        r = self._result
        return IdentifyResult(
            worksheet_id=r.worksheet_id, page_no=r.page_no, first_question_index=r.first_question_index,
            template_name=r.template_name,
        )

    def process(self, image_path, correlation_id, template_hint=None, skip_corner_tags=False, roll_number=None, question_paper_code=None):
        self.process_calls.append({"template_hint": template_hint, "roll_number": roll_number})
        return self._result


class FailingFakeVisionClient(NoIdentifyMixin):
    def process(self, image_path, correlation_id, template_hint=None, skip_corner_tags=False, roll_number=None, question_paper_code=None):
        raise VisionClientError("connection refused")


class FakeCommunicationClient:
    def __init__(self):
        self.sent_messages = []
        self.sent_images = []

    def send_message(self, to_number, message):
        self.sent_messages.append((to_number, message))

    def send_image(self, to_number, image_url, caption=""):
        self.sent_images.append((to_number, image_url, caption))
