"""
Test runner using standard library unittest to avoid third-party runner version discrepancies.
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import unittest
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from preprocessor import (
    clean_text, extract_skills_from_text, extract_experience_years,
    extract_education_level
)
from inference import predict


class TestSuitabilityPipeline(unittest.TestCase):

    def test_text_cleaning(self):
        raw = "Senior Software Engineer\n\t skilled in C++, C#, and Node.js!!!"
        cleaned = clean_text(raw)
        self.assertIn("c++", cleaned.lower())
        self.assertIn("node.js", cleaned.lower())
        self.assertNotIn("\n", cleaned)

    def test_synonym_skill_extraction(self):
        text = "Proficient in K8s, Py, ReactJS, and TF / Keras."
        skills = extract_skills_from_text(text)
        self.assertIn("kubernetes", skills)
        self.assertIn("python", skills)
        self.assertIn("react", skills)
        self.assertIn("tensorflow", skills)

    def test_experience_extraction_explicit(self):
        text = "Results-oriented engineer with 4.5+ years of industry experience."
        exp = extract_experience_years(text)
        self.assertEqual(exp, 4.5)

    def test_experience_extraction_dates(self):
        text = "Work Experience: Software Specialist | TechCorp | 2021 - Present"
        exp = extract_experience_years(text)
        self.assertGreaterEqual(exp, 4.0)

    def test_education_extraction(self):
        text = "Education: Master of Science (M.S.) in Computer Science."
        deg_name, deg_lvl = extract_education_level(text)
        self.assertEqual(deg_name, "master")
        self.assertEqual(deg_lvl, 3)

    def test_predict_schema_and_json_serializable(self):
        resume = "Candidate with 3 years experience in Python, SQL, Docker, and Git. B.Tech graduate."
        jd = "Seeking Python Developer with 2+ years exp. Mandatory: Python, SQL. Education: Bachelor."
        
        result = predict(resume, jd)
        required_keys = [
            "matching_score", "suitability", "matched_skills",
            "missing_mandatory_requirements", "experience_assessment",
            "qualification_assessment", "prediction_explanation"
        ]
        for k in required_keys:
            self.assertIn(k, result)

        self.assertIsInstance(result["matching_score"], (int, float))
        self.assertGreaterEqual(result["matching_score"], 0.0)
        self.assertLessEqual(result["matching_score"], 100.0)
        self.assertIn(result["suitability"], ["Suitable", "Partially Suitable", "Unsuitable"])
        self.assertIsInstance(result["matched_skills"], list)
        self.assertIsInstance(result["missing_mandatory_requirements"], list)
        self.assertIsInstance(result["prediction_explanation"], str)

        # JSON serializability check
        serialized = json.dumps(result)
        self.assertGreater(len(serialized), 0)

    def test_predict_empty_input(self):
        result = predict("", "")
        self.assertEqual(result["matching_score"], 0.0)
        self.assertEqual(result["suitability"], "Unsuitable")

    def test_predict_mismatched_candidate(self):
        resume = "Cashier and store sales assistant with 2 years in retail customer service and cash register operation."
        jd = "Senior Machine Learning Architect requiring 8+ years experience in PyTorch, Distributed Training, and MLOps."
        
        result = predict(resume, jd)
        self.assertEqual(result["suitability"], "Unsuitable")
        self.assertLess(result["matching_score"], 45.0)


if __name__ == "__main__":
    unittest.main()
