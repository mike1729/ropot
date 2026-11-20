"""Keep unidentified saved request formats from passing the exposure audit."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_exposure as exposure


class ExposureRequestInventoryTests(unittest.TestCase):
    def test_reviewed_non_request_manifest_requires_the_committed_inventory(self):
        reviewed = exposure._reviewed_non_requests()
        self.assertEqual(len(reviewed), 175)
        reviewed.pop(next(iter(reviewed)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'reviewed.json'
            exposure.artifacts.write_json(path, reviewed)
            with (patch.object(exposure, 'REVIEWED_NON_REQUESTS_PATH', path),
                  self.assertRaisesRegex(ValueError, 'manifest differs from its pinned inventory')):
                exposure._reviewed_non_requests()

    def test_zero_request_files_require_the_reviewed_file_names_and_bytes(self):
        reviewed = {'archive/inputs.json': 'a' * 64}
        matched = dict(sha256='b' * 64, requests=3)
        approved_row = dict(sha256=reviewed['archive/inputs.json'], requests=0)
        sources = {'archive/inputs.json': dict(approved_row), 'archive/requests.json': dict(matched)}
        exposure._review_empty_sources(sources, reviewed)
        self.assertEqual(sources['archive/inputs.json']['status'], 'reviewed_non_request')
        self.assertEqual(sources['archive/requests.json'], matched)

        changed = dict(approved_row, sha256='c' * 64)
        cases = (
            ({'archive/inputs.json': changed}, ["changed 'archive/inputs.json'"]),
            ({'archive/inputs.json': matched}, ["changed 'archive/inputs.json'"]),
            ({'archive/new.json': approved_row}, ["new 'archive/new.json'", "missing 'archive/inputs.json'"]),
            ({}, ["missing 'archive/inputs.json'"]),
        )
        for inventory, differences in cases:
            with self.subTest(paths=tuple(inventory)):
                with self.assertRaisesRegex(ValueError, 'Unrecognized request artifacts') as error:
                    exposure._review_empty_sources(inventory, reviewed)
                self.assertEqual(str(error.exception).splitlines()[1:], differences)

    def test_rejects_partially_unrecognized_request_lists(self):
        rows = [dict(messages=[dict(content='known text')]), dict(conversation=['unknown format'])]
        for value in (rows, dict(requests=rows, records=[{}, {}])):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Unrecognized entries'):
                list(exposure._request_views(value, None))

    def test_readable_request_does_not_hide_an_unreadable_sibling_list(self):
        request = dict(messages=[dict(content='known text')])
        value = dict(request=request, rows=[dict(conversation=['unknown format'])])
        with self.assertRaisesRegex(ValueError, 'Unrecognized entries'):
            list(exposure._request_views(value, None))

    def test_generic_tools_are_allowed_but_an_unhandled_system_string_is_rejected(self):
        value = dict(messages=[dict(content='known text')], tools=[dict(description='generic tools')])
        self.assertEqual(list(exposure._request_views(value, None)), [(['known text'], ())])
        with self.assertRaisesRegex(ValueError, 'Unrecognized saved request fields: system'):
            list(exposure._request_views(dict(value, system='unhandled system text'), None))

    def test_rejects_messages_with_an_unrecognized_body(self):
        unknown = dict(body='unknown message format')
        for messages in ([unknown], [dict(content='known text'), unknown]):
            with self.subTest(messages=messages), self.assertRaisesRegex(ValueError, 'Unrecognized saved request fields: body'):
                list(exposure._request_views(dict(messages=messages), None))

    def test_readable_outer_prompt_does_not_hide_child_requests(self):
        request = dict(messages=[dict(content='saved child request')])
        value = dict(prompt='generic template', requests=[request])
        self.assertEqual(list(exposure._request_views(value, None)), [(['generic template'], ()), (['saved child request'], ())])
