"""Keep unidentified saved request formats from passing the exposure audit."""

import unittest
from unittest.mock import patch

from scripts import whole_program_exposure as exposure


class ExposureRequestInventoryTests(unittest.TestCase):
    def test_zero_request_files_require_the_reviewed_file_names_and_bytes(self):
        approved = {'archive/inputs.json': 'a' * 64}
        pin = exposure.acquisition.verification.digest(approved)
        matched = dict(sha256='b' * 64, requests=3)
        approved_row = dict(sha256=approved['archive/inputs.json'], requests=0)
        with patch.object(exposure, 'REVIEWED_NON_REQUESTS_SHA256', pin):
            sources = {'archive/inputs.json': dict(approved_row), 'archive/requests.json': dict(matched)}
            exposure._review_empty_sources(sources)
            self.assertEqual(sources['archive/inputs.json']['status'], 'reviewed_non_request')
            self.assertEqual(sources['archive/requests.json'], matched)

            changed = dict(approved_row, sha256='c' * 64)
            for unknown in ({'archive/inputs.json': changed},
                            {'archive/new.json': approved_row},
                            {'archive/inputs.json': approved_row, 'archive/new.json': approved_row}):
                with self.subTest(paths=tuple(unknown)), self.assertRaisesRegex(ValueError, 'Unrecognized request artifacts'):
                    exposure._review_empty_sources(unknown)

    def test_rejects_partially_unrecognized_request_lists(self):
        rows = [dict(messages=[dict(content='known text')]), dict(conversation=['unknown format'])]
        for value in (rows, dict(requests=rows, records=[{}, {}])):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Unrecognized entries'):
                list(exposure._request_views(value, None))

    def test_rejects_messages_with_an_unrecognized_body(self):
        with self.assertRaisesRegex(ValueError, 'no supported text fields'):
            list(exposure._request_views(dict(messages=[dict(body='unknown message format')]), None))
