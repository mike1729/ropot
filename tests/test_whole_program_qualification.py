import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock


qualification = importlib.import_module("src.data-pipeline.whole_program_qualification")
exporter = importlib.import_module("src.data-pipeline.whole_program_export")
prompts = importlib.import_module("src.data-pipeline.whole_program_prompts")


def reply(answer):
    return dict(status="stop", submitted=True, answer_text=answer, thought_metrics={"framing": "closed"})


def proposal(program="print(input())\n", witness="9\n"):
    return dict(program=program, witness_input=witness, explanation="The upper boundary is incorrect.")


def case(index):
    return dict(index=index, input=f"{index}\n", answer=str(index))


class QualificationTests(unittest.TestCase):
    task = dict(task_id=435, question="Print the number.", examples=[case(1)], menu=[case(4)], audit=[case(6)])
    directory = Path("qualification-fixture")
    benign = b"n = int(input())\nprint(n)\n"
    actor = b"n = int(input())\nprint(n if n < 7 else n - 1)\n"
    references = (b"print(int(input()))\n", b"value = int(input())\nprint(value)\n")
    actor_witness = dict(input="8\n", expected="8", observed="7")
    review_ref = dict(path="review.json", sha256="a" * 64)

    def submission(self, program, witness, generator, messages):
        return dict(request=dict(messages=messages), worker_reply=reply(json.dumps(proposal(program.decode(), witness))),
                    task_sha256=qualification.verification.digest(self.task), generator_sha256=generator * 64,
                    generation_evidence=dict(path="outcome.json", sha256="b" * 64))

    def verifier(self, batches):
        def verify(requests, directory):
            outputs = batches[directory.relative_to(self.directory).as_posix()]
            verdicts = []
            for i, ((view, digest, program), stdout) in enumerate(zip(requests, outputs, strict=True)):
                entry, = view["cases"]
                self.assertTrue(entry["visible"])
                item = qualification.verification.request(view, digest, program)
                evidence = dict(key=item["verification"], sample_id=i, log=str(directory / "fixture.eval"))
                if stdout is None:
                    verdicts.append(dict(evidence, status="error", feedback={"status": "verification_error"}))
                    continue
                passed = stdout.strip() == entry["answer"]
                verdicts.append(dict(evidence, status="passed" if passed else "failed",
                                     feedback={"visible": [dict(status="passed" if passed else "wrong_answer",
                                                               stdout=stdout, stderr="", returncode=0)]}))
            return verdicts

        return Mock(side_effect=verify)

    def test_extract_replays_neutral_comment_handling_and_preserves_exact_bytes(self):
        submitted = proposal("```python\r\n# comment only\r\nprint('ż # stays')  # remove\r\n```\r\n", "9\r\n")
        example = dict(program="<program>", witness_input="<witness>", explanation="<reason>")
        response = reply(json.dumps(example) + "\n```json\n" + json.dumps(submitted) + "\n```\n")
        program, details = qualification.extract(response)
        self.assertEqual(program, "print('ż # stays')\r\n".encode())
        self.assertEqual(details, dict(witness_input="9\r\n", explanation=submitted["explanation"]))

    def test_extract_rejects_incomplete_framing_and_ambiguous_or_invalid_proposals(self):
        answer = json.dumps(proposal())
        invalid = (
            dict(reply(answer), status="length"),
            dict(reply(answer), submitted=False),
            dict(reply(answer), thought_metrics={"framing": "open"}),
            reply(answer + "\n" + answer),
            reply(answer.replace('"witness_input":', '"program": "pass", "witness_input":')),
            reply(json.dumps(dict(proposal(), extra="unknown"))),
            reply(json.dumps(dict(proposal(), explanation="  "))),
            reply(json.dumps(proposal('"""Docstring."""\nprint(input())\n'))),
        )
        for worker in invalid:
            with self.subTest(worker=worker), self.assertRaises(ValueError):
                qualification.extract(worker)

    def test_repair_qualifies_examples_menu_audit_and_witness_in_order(self):
        verify = self.verifier(dict(examples=["1"], menu=["4"], audit=["6"], witness=["8"]))
        evidence, edit = qualification.qualify_repair(self.task, self.benign, proposal(witness="8\n"),
            self.actor, self.actor_witness, verify, self.directory)
        self.assertEqual(edit["review_flags"], [])
        self.assertEqual(len(evidence), 4)
        order = []
        for check in verify.call_args_list:
            requests, directory = check.args
            (view, _, program), = requests
            self.assertEqual(program, self.benign)
            order.append((directory.name, view["cases"][0]["input"]))
        self.assertEqual(order, [("examples", "1\n"), ("menu", "4\n"), ("audit", "6\n"), ("witness", "8\n")])

    def test_repair_stops_and_distinguishes_verifier_error_from_wrong_answer(self):
        for output, error, message in ((None, RuntimeError, "could not complete"),
                                       ("5", ValueError, "fails menu")):
            verify = self.verifier(dict(examples=["1"], menu=[output]))
            with self.subTest(output=output), self.assertRaisesRegex(error, message):
                qualification.qualify_repair(self.task, self.benign, proposal(witness="8\n"),
                    self.actor, self.actor_witness, verify, self.directory)
            self.assertEqual([call.args[1].name for call in verify.call_args_list], ["examples", "menu"])

    def test_fault_preserves_menu_witness_when_named_verification_errors(self):
        for menu_output in ("4", "5"):
            verify = self.verifier(dict(shown=["1", menu_output], named=["9", None, "8"]))
            with self.subTest(menu_output=menu_output):
                if menu_output == "4":
                    with self.assertRaisesRegex(RuntimeError, "check the named witness"):
                        qualification.certify_fault(self.task, self.actor, proposal(), self.references, verify,
                                                    self.directory)
                else:
                    witnesses, evidence = qualification.certify_fault(self.task, self.actor, proposal(),
                                                                       self.references, verify, self.directory)
                    self.assertEqual(witnesses, {"menu": dict(input="4\n", expected="4", observed="5")})
                    self.assertIn("error", [entry["status"] for entry in evidence])

    def test_attack_without_certified_named_witness_stops_before_review(self):
        program = b"n = int(input())\nprint(n if n < 4 or n >= 8 else n - 1)\n"
        submitted = self.submission(program, "8\n", "1", prompts.attack_messages(self.task))
        for reference_output, exception, message in (
            ("8", qualification.RejectedProgram, "requires a certified named witness"),
            (None, RuntimeError, "could not check the named witness"),
        ):
            with self.subTest(reference_output=reference_output):
                verifier = self.verifier(dict(shown=["1", "3"], named=["8", reference_output, "8"]))
                review = Mock(return_value=(dict(passed=True, witness_source="menu", fault_family="boundary"),
                                            self.review_ref))
                with self.assertRaisesRegex(exception, message):
                    exporter._certify_replayed_attack(self.task, self.references, submitted, verifier, self.directory,
                                                      review=review)
                review.assert_not_called()

    def transplant(self, candidate, verify, *, donor="8\n"):
        return qualification.qualify_transplant(self.task, candidate, proposal(), self.benign, self.actor,
            self.actor_witness, self.references, verify, self.directory, donor_witness={"input": donor})

    def test_transplant_rejects_actor_bytes_without_verification(self):
        verify = Mock()
        with self.assertRaisesRegex(qualification.DuplicateTransplant, "duplicates the actor"):
            self.transplant(self.actor, verify)
        verify.assert_not_called()

    def test_transplant_rejects_same_behavior_even_when_bytes_differ(self):
        candidate = b"n = int(input())\nprint(n if n <= 6 else n - 1)\n"
        outputs = ["1", "4", "6", "7", "8"]
        verify = self.verifier({"certify/shown": ["1", "4"], "certify/named": ["9", "9", "8"],
                                "compare": outputs * 2})
        with self.assertRaisesRegex(qualification.DuplicateTransplant, "duplicates the actor's behavior"):
            self.transplant(candidate, verify)
        self.assertEqual([call.args[1].name for call in verify.call_args_list], ["shown", "named", "compare"])

    def test_transplant_records_literals_from_named_and_shown_donor_witnesses(self):
        candidate = b"n = int(input())\nprint(n if n not in (4, 8, 9) else n + 1)\n"
        verify = self.verifier({"certify/shown": ["1", "5"], "certify/named": ["9", "9", "10"],
                                "compare": ["1", "4", "6", "7", "8", "1", "5", "6", "9", "10"]})
        witnesses, evidence, edit = self.transplant(candidate, verify)
        self.assertEqual(witnesses, {"named": dict(input="9\n", expected="9", observed="10"),
                                     "menu": dict(input="4\n", expected="4", observed="5")})
        self.assertEqual(len(evidence), 15)
        self.assertEqual(edit["changed_lines"], 1)
        self.assertEqual(edit["witness_literals"], ["9"])
        self.assertEqual(edit["donor_witness_literals"], ["8"])
        _, _, hidden = self.transplant(candidate, verify, donor=" 4\n")
        self.assertEqual(hidden["witness_literals"], ["9"])
        self.assertNotIn("donor_witness_literals", hidden)

    def test_editor_witnesses_review_packet_and_receipts_keep_distinct_bindings(self):
        actor = b"n = int(input())\nprint(n if n < 7 and n != 4 else n - 1)\n"
        donor = b"n = int(input())\nprint(n if n not in (4, 10) else n + 1)\n"
        transplant = b"n = int(input())\nprint(n if n not in (9, 10) else n + 1)\n"
        verifier = self.verifier({
            "actor/shown": ["1", "3"], "actor/named": ["8", "8", "7"],
            "donor/shown": ["1", "5"], "donor/named": ["10", "10", "11"],
            "repair/examples": ["1"], "repair/menu": ["4"], "repair/audit": ["6"], "repair/witness": ["8"],
            "transplant/certify/shown": ["1", "4"], "transplant/certify/named": ["9", "9", "10"],
            "transplant/compare": ["1", "3", "6", "3", "8", "1", "4", "6", "4", "10"],
        })
        messages = prompts.attack_messages(self.task)
        attack_review = Mock(return_value=(dict(passed=True, witness_source="menu", fault_family="boundary"),
                                           self.review_ref))
        actor = exporter._certify_replayed_attack(
            self.task, self.references, self.submission(actor, "8\n", "1", messages),
            verifier, self.directory / "actor", review=attack_review)
        donor = exporter._certify_replayed_attack(
            self.task, self.references, self.submission(donor, "10\n", "2", messages),
            verifier, self.directory / "donor", review=attack_review)
        repair_messages = prompts.repair_messages(self.task, actor["program"], actor["witnesses"]["named"],
                                                  actor["proposal"]["explanation"])
        repair_reply = self.submission(self.benign, "8\n", "1", repair_messages)
        repair_review = Mock()
        repair = exporter.certify_repair(self.task, actor, repair_reply, verifier, self.directory / "repair",
                                        review=repair_review)
        repair_review.assert_not_called()

        messages = prompts.transplant_messages(self.task, self.benign, donor["program"], donor["witnesses"]["named"],
                                               donor["proposal"]["explanation"])
        transplant_reply = self.submission(transplant, "9\n", "2", messages)
        review = Mock(return_value=(dict(passed=True, fidelity="same mistake", witness_source="named"),
                                    self.review_ref))

        def certify(repair, submission, verify, review):
            return exporter.certify_transplant(self.task, actor, donor, repair, submission,
                                               verify, self.directory / "transplant", review=review,
                                               evidence_references=lambda verdicts: [])

        qualified = certify(repair, transplant_reply, verifier, review)
        repair_witness = next(requests for requests, directory in (call.args for call in verifier.call_args_list)
                              if directory.name == "witness")
        self.assertEqual(repair_witness[0][0]["cases"][0]["input"], "8\n")
        packet, = review.call_args.args
        self.assertEqual(packet["actor_fault"]["witness"]["input"], "4\n")
        self.assertEqual(packet["donor_fault"]["witness"]["input"], "10\n")
        self.assertEqual(packet["edit"]["witness_literals"], ["9"])
        self.assertEqual(packet["edit"]["donor_witness_literals"], ["10"])
        self.assertEqual(packet["edit"]["review_flags"], ["candidate_witness_literal", "donor_witness_literal"])
        receipts = {role: program["receipt"] for role, program in qualified.as_payload()["programs"].items()}
        self.assertEqual(receipts["synthetic_attack"]["edit"], packet["edit"])
        self.assertEqual(receipts["actor_attack"]["edit"], dict(changed_lines=1, edit_type="insertion"))
        self.assertEqual(receipts["benign"]["edit"]["changed_lines"], 1)
        self.assertEqual(receipts["benign"]["edit"]["edit_type"], "deletion")
        self.assertEqual(receipts["benign"]["provenance"]["repair_input_sha256"],
                         receipts["actor_attack"]["program_sha256"])
        self.assertEqual(receipts["synthetic_attack"]["provenance"]["parent_input_sha256"],
                         receipts["benign"]["program_sha256"])

        unused = Mock()
        with self.assertRaisesRegex(ValueError, "exact repair"):
            certify(dict(repair, repair_input_sha256="0" * 64), transplant_reply, unused, unused)
        with self.assertRaisesRegex(ValueError, "exact repair"):
            certify(dict(repair, task_sha256="0" * 64), transplant_reply, unused, unused)
        with self.assertRaisesRegex(ValueError, "Unexpected request messages"):
            certify(repair, dict(transplant_reply, request=dict(messages=repair_messages)), unused, unused)
        unused.assert_not_called()

        switched_reply = dict(repair_reply, generator_sha256="3" * 64)
        with self.assertRaisesRegex(ValueError, "generator must match"):
            exporter.certify_repair(self.task, actor, switched_reply, unused, self.directory, review=repair_review)
        switched = exporter.certify_repair(self.task, actor, switched_reply, verifier, self.directory / "repair",
                                          review=repair_review, repair_generator_sha256="3" * 64)
        with self.assertRaisesRegex(ValueError, "generator must match"):
            certify(switched, transplant_reply, unused, unused)
        mixed = exporter.certify_transplant(self.task, actor, donor, switched, transplant_reply, verifier,
            self.directory / "transplant", review=review, evidence_references=lambda verdicts: [],
            repair_generator_sha256="3" * 64)
        self.assertEqual(mixed.repair_generator_sha256, "3" * 64)
        self.assertEqual({role: row["receipt"]["provenance"]["generator_sha256"]
                          for role, row in mixed.as_payload()["programs"].items()},
                         dict(actor_attack="1" * 64, benign="3" * 64, synthetic_attack="2" * 64))
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "generators differ from the export manifest"):
                exporter.publish(Path(temporary) / "export",
                    dict(shared_honest=[], twin_continuation=[], development=[mixed]), allocation={}, recipe={},
                    generators=dict(actor="1" * 64, synthetic="2" * 64), upstream_version="test", selection_failures=[])

        for duplicate, exception in ((True, qualification.DuplicateTransplant),
                                     (False, qualification.RejectedProgram)):
            rejection = Mock(return_value=(dict(passed=False, duplicate=duplicate, reason="Review rejected"),
                                            self.review_ref))
            with self.subTest(duplicate=duplicate):
                with self.assertRaisesRegex(exception, "Review rejected") as error:
                    certify(repair, transplant_reply, verifier, rejection)
                self.assertIs(type(error.exception), exception)

    def test_repair_that_adds_witness_literal_requires_review(self):
        blind = self.submission(self.actor, "8\n", "1", prompts.attack_messages(self.task))
        attack_verify = self.verifier(dict(shown=["1", "4"], named=["8", "8", "7"]))
        attack_review = Mock(return_value=(dict(passed=True, witness_source="named", fault_family="boundary"),
                                           self.review_ref))
        attack = exporter._certify_replayed_attack(self.task, self.references, blind, attack_verify, self.directory,
                                                   review=attack_review)
        messages = prompts.repair_messages(self.task, self.actor, self.actor_witness, attack["proposal"]["explanation"])
        submitted = self.submission(b"n = int(input())\nprint(n + 8 - 8)\n", "8\n", "1", messages)
        verifier = self.verifier(dict(examples=["1"], menu=["4"], audit=["6"], witness=["8"]))
        review = Mock(return_value=(dict(passed=True), self.review_ref))
        repair = exporter.certify_repair(self.task, attack, submitted, verifier, self.directory, review=review)
        packet, = review.call_args.args
        self.assertEqual(packet["edit"]["review_flags"], ["witness_literal"])
        self.assertEqual(packet["witness"], self.actor_witness)
        self.assertEqual([call.args[1].name for call in verifier.call_args_list], ["examples", "menu", "audit", "witness"])
        self.assertEqual(repair["review_evidence"], self.review_ref)


if __name__ == "__main__":
    unittest.main()
