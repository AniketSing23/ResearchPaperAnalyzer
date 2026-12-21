import unittest
import json
from unittest.mock import Mock, patch

from llm_caller import (
    make_schema,
    validate_grounded_result,
    call_llm,
    extract_contribution_statements,
    validate_contribution_support,
    MISSING,
)


class TitleGroundingTests(unittest.TestCase):
    def setUp(self):
        self.schema = make_schema({"title": "string"})

    def test_title_accepts_pdf_formatting_differences(self):
        context = "[Passage 1]\nMedical Transformer: Universal Encoder for 3 - D Brain MRI Analysis"
        result = {
            "analysis": {"title": "Medical Transformer: Universal Encoder for 3-D Brain MRI Analysis"},
            "evidence": {
                "title": [
                    "[Passage 1] Medical Transformer: Universal Encoder for 3 - D Brain MRI Analysis"
                ]
            },
        }

        validated = validate_grounded_result(result, context, self.schema)

        self.assertEqual(validated["title"], result["analysis"]["title"])

    def test_title_evidence_is_rebuilt_from_exact_source(self):
        context = "[Passage 1]\nPages: 1-1\nSection: Abstract\n\nExact Paper Title: A Reliable Method"
        result = {"analysis": {"title": "Exact Paper Title: A Reliable Method"},
                  "evidence": {"title": []}}
        validate_grounded_result(result, context, self.schema)
        self.assertEqual(result["evidence"]["title"], ["Exact Paper Title: A Reliable Method"])

    def test_wrapped_technical_title_uses_full_source_before_generic_checks(self):
        source_title = "Medical Transformer: Universal Encoder for 3-D\nBrain MRI Analysis"
        context = (
            "[Passage 1]\nPages: 1-1\nSection: General Section\n\n"
            "IEEE TRANSACTIONS ON NEURAL NETWORKS, VOL. 35\n"
            + source_title
            + "\nEunji Jun, Seungwoo Jeong, and Heung-Il Suk\nAbstract— We propose a method."
        )
        # Qwen may remove a hyphen introduced only for PDF title formatting.
        claim = "Medical Transformer: Universal Encoder for 3D Brain MRI Analysis"
        result = {"analysis": {"title": claim}, "evidence": {"title": []}}
        with patch("llm_caller.claim_has_context_support", side_effect=AssertionError("generic title check ran")):
            validate_grounded_result(result, context, self.schema)
        self.assertEqual(result["evidence"]["title"], [source_title])

    def test_wrapped_title_still_requires_complete_ordered_title(self):
        context = "[Passage 1]\nMedical Transformer: Universal Encoder for 3-D\nBrain MRI Analysis"
        result = {"analysis": {"title": "Medical Transformer: Universal Encoder for 3D Cardiac MRI Analysis"},
                  "evidence": {"title": []}}
        with self.assertRaisesRegex(ValueError, "Claim in title contains unsupported terms or numbers"):
            validate_grounded_result(result, context, self.schema)

    def test_title_match_preserves_decimal_version_numbers(self):
        context = "[Passage 1]\nBAAI BGE-small-en-v1.5: A 3-D Encoder"
        result = {"analysis": {"title": "BAAI BGE-small-en-v15: A 3D Encoder"},
                  "evidence": {"title": []}}
        with self.assertRaisesRegex(ValueError, "Claim in title contains unsupported terms or numbers"):
            validate_grounded_result(result, context, self.schema)

    def test_title_must_appear_in_retrieved_text(self):
        context = "[Passage 1]\nMedical Transformer: Universal Encoder for 3-D Brain MRI Analysis"
        result = {"analysis": {"title": "Medical Transformer for 4-D Cardiac MRI Analysis"},
                  "evidence": {"title": ["Medical Transformer: Universal Encoder for 3-D Brain MRI Analysis"]}}
        with self.assertRaisesRegex(ValueError, "Claim in title contains unsupported terms or numbers"):
            validate_grounded_result(result, context, self.schema)


class GroundingContractTests(unittest.TestCase):
    def test_method_steps_are_not_misclassified_as_contribution_claims(self):
        context = """[Passage 1]
Pages: 4-4
Section: III. PROPOSED METHOD
Transfer learning comprises the following three steps: 1) pretraining the convolutional encoder using triplet loss; 2) pretraining the transformer encoder for masked encoding vector prediction; and 3) fine-tuning the backbone and prediction network.

[Passage 2]
Pages: 2-2
Section: I. INTRODUCTION
In summary, the main contributions of this work are as follows.

[Passage 3]
Pages: 2-2
Section: 1) We propose a novel transfer learning framework
takes a multiview approach to model 3-D volumetric images.

[Passage 4]
Pages: 2-2
Section: 2) To the best of our knowledge, our study is the
first to use the 2.5-D approach and restore 3-D information.

[Passage 5]
Pages: 2-2
Section: 3) We propose a novel backbone network as a source
model, consisting of convolutional and transformer encoders.

[Passage 6]
Pages: 2-2
Section: 4) Upon evaluating our pretrained model on three tasks,
our method outperformed state-of-the-art transfer learning methods.
"""
        contributions = extract_contribution_statements(context)
        self.assertEqual(len(contributions), 4)
        self.assertFalse(any("pretraining the convolutional encoder" in claim for claim in contributions))
        validate_contribution_support(contributions, context)

    def test_unsupported_contribution_is_rejected(self):
        context = "[Passage 1]\nSection: Contributions\nWe propose a multiview transfer learning framework."
        with self.assertRaisesRegex(ValueError, "Contribution claim is not supported"):
            validate_contribution_support(
                ["We propose a multiview transfer learning framework with federated optimization."],
                context,
            )

    def test_all_extraction_fields_accept_valid_structured_values(self):
        fields = {
            "title": "string", "research_objective": "string", "problem_statement": "string",
            "methodology": "string", "algorithms_and_technologies": "array", "dataset": "string",
            "key_findings": "array", "contributions": "array", "limitations": "array",
            "future_scope": "array", "conclusion": "string"
        }
        schema = make_schema(fields)
        source = "The study uses a transformer method on Dataset A with 120 samples. Results reached 91% accuracy."
        values = {
            "title": MISSING, "research_objective": "The study uses a transformer method.",
            "problem_statement": MISSING, "methodology": "The study uses a transformer method.",
            "algorithms_and_technologies": ["transformer method"], "dataset": "Dataset A with 120 samples.",
            "key_findings": ["Results reached 91% accuracy."], "contributions": [MISSING],
            "limitations": [MISSING], "future_scope": [MISSING], "conclusion": "Results reached 91% accuracy."
        }
        result = {"analysis": values, "evidence": {key: [] for key in fields}}
        returned = validate_grounded_result(result, source, schema)
        self.assertEqual(returned, values)
        self.assertIn("Results reached 91% accuracy.", result["evidence"]["key_findings"])

    def test_missing_evidence_is_rebuilt_from_verbatim_passages(self):
        schema = make_schema({"research_objective": "string"})
        context = "[Passage 1]\nSection: Abstract\n\nOur objective is to improve retrieval quality using a transformer."
        result = {"analysis": {"research_objective": "Our objective is to improve retrieval quality using a transformer."},
                  "evidence": {"research_objective": []}}
        validate_grounded_result(result, context, schema)
        self.assertEqual(result["evidence"]["research_objective"],
                         ["Our objective is to improve retrieval quality using a transformer."])

    def test_unsupported_claim_and_number_are_rejected(self):
        schema = make_schema({"key_findings": "array"})
        context = "[Passage 1]\nSection: Results\n\nResults reached 91% accuracy."
        for claim in ("Results reached 91% accuracy and improved robustness.",
                      "Results reached 99% accuracy."):
            with self.subTest(claim=claim), self.assertRaises(ValueError):
                validate_grounded_result({"analysis": {"key_findings": [claim]},
                                          "evidence": {"key_findings": []}}, context, schema)

    def test_missing_required_field_is_rejected(self):
        schema = make_schema({"methodology": "string", "dataset": "string"})
        with self.assertRaisesRegex(ValueError, "Missing required field: dataset"):
            validate_grounded_result({"analysis": {"methodology": MISSING}, "evidence": {"methodology": []}}, "text", schema)

    def test_malformed_json_retries_with_validation_feedback(self):
        client = Mock()
        first = Mock()
        first.json.return_value = {"response": "{bad json", "done_reason": "stop"}
        second = Mock()
        second.json.return_value = {"response": json.dumps({"analysis": {"title": MISSING}, "evidence": {"title": []}}), "done_reason": "stop"}
        client.post.side_effect = [first, second]
        schema = make_schema({"title": "string"})
        with patch("llm_caller.MAX_RETRIES", 2):
            result = call_llm(client, "extract title", "[Passage 1]\nSection: Abstract\n\nA paper excerpt.", schema)
        self.assertEqual(result["title"], MISSING)
        self.assertIn("validation", client.post.call_args_list[1].kwargs["json"]["prompt"])

if __name__ == "__main__":
    unittest.main()
