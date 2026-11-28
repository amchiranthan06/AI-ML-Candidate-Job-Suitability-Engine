"""
Unit and Integration Tests for CampusPe Candidate-Job Evaluation Engine.
Tests taxonomy normalization, NLP extraction, model inference, and output schema.
"""

import os
import sys
import json
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from preprocessor import (
    clean_text, extract_skills_from_text, extract_experience_years,
    extract_education_level, extract_job_mandatory_skills
)
from inference import predict


def test_text_cleaning():
    raw = "Senior Software Engineer\n\t skilled in C++, C#, and Node.js!!!"
    cleaned = clean_text(raw)
    assert "c++" in cleaned.lower()
    assert "node.js" in cleaned.lower()
    assert "\n" not in cleaned


def test_synonym_skill_extraction():
    text = "Proficient in K8s, Py, ReactJS, and TF / Keras."
    skills = extract_skills_from_text(text)
    assert "kubernetes" in skills
    assert "python" in skills
    assert "react" in skills
    assert "tensorflow" in skills


def test_experience_extraction_explicit():
    text = "Results-oriented engineer with 4.5+ years of industry experience."
    exp = extract_experience_years(text)
    assert exp == 4.5


def test_experience_extraction_dates():
    text = "Work Experience: Software Specialist | TechCorp | 2021 - Present"
    exp = extract_experience_years(text)
    assert exp >= 4.0


def test_education_extraction():
    text = "Education: Master of Science (M.S.) in Computer Science."
    deg_name, deg_lvl = extract_education_level(text)
    assert deg_name == "master"
    assert deg_lvl == 3


def test_predict_schema_and_json_serializable():
    resume = "Candidate with 3 years experience in Python, SQL, Docker, and Git. B.Tech graduate."
    jd = "Seeking Python Developer with 2+ years exp. Mandatory: Python, SQL. Education: Bachelor."
    
    result = predict(resume, jd)
    
    # Check top-level keys
    required_keys = [
        "matching_score", "suitability", "matched_skills",
        "missing_mandatory_requirements", "experience_assessment",
        "qualification_assessment", "prediction_explanation"
    ]
    for k in required_keys:
        assert k in result, f"Missing required key: {k}"

    assert isinstance(result["matching_score"], (int, float))
    assert 0.0 <= result["matching_score"] <= 100.0
    assert result["suitability"] in ["Suitable", "Partially Suitable", "Unsuitable"]
    assert isinstance(result["matched_skills"], list)
    assert isinstance(result["missing_mandatory_requirements"], list)
    assert isinstance(result["prediction_explanation"], str)

    # JSON serializability check
    serialized = json.dumps(result)
    assert len(serialized) > 0


def test_predict_empty_input():
    result = predict("", "")
    assert result["matching_score"] == 0.0
    assert result["suitability"] == "Unsuitable"


def test_predict_mismatched_candidate():
    resume = "Cashier and store sales assistant with 2 years in retail customer service and cash register operation."
    jd = "Senior Machine Learning Architect requiring 8+ years experience in PyTorch, Distributed Training, and MLOps."
    
    result = predict(resume, jd)
    assert result["suitability"] == "Unsuitable"
    assert result["matching_score"] < 45.0
